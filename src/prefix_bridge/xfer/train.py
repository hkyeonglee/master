"""단계 1 트레이너 (DESIGN v1 5절). rec_tiger_orig.run()의 학습 절차를 그대로 따르고, 다음만 다르다.
  - 모델: Xfer 래퍼(경로 설정 = --cond). 경로 끔은 기존과 비트 동일(tests/equiv.py).
  - 학습 사용자 부분표본(--frac), 검증 질의를 V-sel/V-judge로 사용자 단위 분할. 조기 종료·체크포인트는 V-sel만.
  - T1-tie의 δ는 별도 Adafactor 매개변수 그룹(scale_parameter = False).
  - 종료 후 최고 체크포인트로 V-judge 평가(eval_judge). 시험 질의는 읽지 않는다.
재개: <out>/ckpt_latest.pt (원자적 저장). 완료 마커: <out>/_DONE.json.
"""
import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from xfer import Xfer, beam_search, ndcg_hit, teacher_ls, teacher_q_mass, teacher_q_null  # noqa: E402
sys.path.insert(0, "/home/hklee/ETC/genrec_repro")
from genrec.backends import tiger_orig_lib as T  # noqa: E402
from genrec.backends.rec_tiger_orig import CONFIG_JSON, Stream, is_val_step, tensorize  # noqa: E402

ROOT = os.path.dirname(HERE)
GEN_SPEC = {"s42": "tiger_orig-f111e1139e3a", "s0": "tiger_orig-ac5beda877ec", "s1": "tiger_orig-7cd33769880e"}
WORK = "/home/hklee/ETC/genrec_repro/work/BeautyRaw2014/5_recommender"
PERM_SEED = 12345
POOL_LAM, POOL_K, POOL_SEED = 1.0, 32, 0


def kmeans_cos(X, K, seed=0, it=100):
    """코사인 k-means (k-means++ 초기화). diag/diag3.py와 같은 절차."""
    U = X / np.linalg.norm(X, axis=1, keepdims=True)
    rng = np.random.default_rng(seed)
    cen = [U[rng.integers(len(U))]]
    for _ in range(K - 1):
        d = np.clip(1 - np.max(U @ np.array(cen).T, 1), 0, None)
        cen.append(U[rng.choice(len(U), p=d / d.sum())])
    cen = np.array(cen)
    for _ in range(it):
        a = np.argmax(U @ cen.T, 1)
        new = np.array([(U[a == k].sum(0) / np.linalg.norm(U[a == k].sum(0))) if (a == k).any() else cen[k] for k in range(K)])
        if np.allclose(new, cen):
            break
        cen = new
    return a


def pool_setup(pool, C1, freq):
    """군집 할당과 코드별 벌점 가중치를 채운다. w_c = n0 / (n0 + f_c), n0 = 빈도 중앙값; 고정형은 그 평균."""
    pool = dict(pool)
    w = np.median(freq) / (np.median(freq) + freq)
    pool["w"] = (w if pool["adapt"] else np.full_like(w, w.mean())).tolist()
    if pool["mode"] == "group":
        g = kmeans_cos(C1 - C1.mean(0), POOL_K, POOL_SEED)
        if pool["grp"] == "rand":                                   # 빈도 보존 무작위: 빈도순 8개 구간 안에서 순열
            order = np.argsort(freq, kind="stable").reshape(-1, 8)
            rng = np.random.default_rng(POOL_SEED + 1)
            pi = np.arange(len(g))
            for row in order:
                pi[row] = rng.permutation(row)
            g = g[pi]
        pool["groups"] = g.tolist()
    return pool

# 조건 이름 → Xfer 설정. perm 접미사는 코드북 순열 / T3 비정답 질량 순열.
CONDS = {
    "E0": {},
    "T1init": {"t1": "init"},
    "T1tie_l01": {"t1": "tie", "t1_delta_l2": 0.01},
    "T1tie_l1": {"t1": "tie", "t1_delta_l2": 0.1},
    "T3L1": {"t3_lambda": 1.0, "t3_levels": [0], "teacher": "q"},
    "LSL1": {"t3_lambda": 1.0, "t3_levels": [0], "teacher": "ls"},
    # 레벨 1 코드 임베딩 부분 공유 (POOL_PREREG.md). lam은 사전등록 값.
    "P1semfreq": {"t1": "init", "pool": {"mode": "group", "grp": "sem", "adapt": True, "lam": POOL_LAM}},
    "P2randfreq": {"t1": "init", "pool": {"mode": "group", "grp": "rand", "adapt": True, "lam": POOL_LAM}},
    "P3semfix": {"t1": "init", "pool": {"mode": "group", "grp": "sem", "adapt": False, "lam": POOL_LAM}},
    "P4shrinkfreq": {"t1": "init", "pool": {"mode": "shrink", "adapt": True, "lam": POOL_LAM}},
}


def is_judge(uid):
    """V-judge 여부: 사용자 id의 sha1 첫 바이트 짝홀 (고정)."""
    return hashlib.sha1(str(uid).encode()).digest()[0] % 2 == 1


def build_cfg(cond):
    base = cond.replace("_normperm", "").replace("_perm", "")
    cfg = json.loads(json.dumps(CONDS[base]))
    cfg["perm"] = cond.endswith("_perm")
    cfg["normperm"] = cond.endswith("_normperm")    # ADVISOR_3: 행 노름은 제자리, 방향만 순열 (노름·빈도 경로 통제)
    return cfg


def perm_seed(gen_seed):
    """단계 1(시드 42)과 같은 순열을 유지하고, 추가 생성기 시드는 시드마다 다른 순열 (ADVISOR_3)."""
    return PERM_SEED if gen_seed == 42 else PERM_SEED + gen_seed


def teacher(cfg, S):
    """T3/LS 교사 분포 [N_items, 3, 256] (레벨 1만 채움) 또는 None."""
    if cfg.get("t3_lambda", 0) <= 0:
        return None, None
    q1, tau, mass = teacher_q_mass(S["r"], S["C"], 0, 0.9)
    codes = S["codes"]
    if cfg["teacher"] == "ls":
        q1 = teacher_ls(q1, codes[:, 0])
    elif cfg["perm"]:
        full = np.zeros((len(q1), 3, T.CB), np.float32)
        full[:, 0] = q1
        q1 = teacher_q_null(full, codes, PERM_SEED)[:, 0]
    q = np.zeros((len(q1), 3, T.CB), np.float32)
    q[:, 0] = q1
    return q, {"tau": tau, "mean_true_mass": mass}


@torch.no_grad()
def rank_eval(model, ex, codes_of, dev, bs=256, K=20):
    """item 지표(비제약 빔 20) + 이력 제외 변형. 충돌 토큰 덕분에 SID = 아이템."""
    model.eval()
    sid_of = {i: T.sid_str(c) for i, c in codes_of.items()}
    rows = []
    for i in range(0, len(ex), bs):
        b = ex[i:i + bs]
        x, lens = T.pad_inputs(b, dev)
        toks, _ = beam_search(model, x, lens, K=K)
        for r, row in enumerate(toks.tolist()):
            ranked = [T.tokens_to_sid_str(t) for t in row]
            tgt = sid_of[b[r][2]]
            hist = {sid_of[h] for h in b[r][3]}
            m = ndcg_hit(ranked, tgt)
            mx = ndcg_hit([s for s in ranked if s not in hist], tgt)
            m.update({f"{k}_hx": v for k, v in mx.items()})
            rows.append(m)
    return rows


@torch.no_grad()
def level1_mech(model, ex, codes_of, S, dev, bs=1024):
    """레벨 1 교사강제 NLL, 근접 오답률(오답 중 1순위 = 정답 아이템 레벨 1 2등 코드)."""
    model.eval()
    r1, C1 = S["r"][:, 0], S["C"][0]
    d2 = (r1 ** 2).sum(1)[:, None] + (C1 ** 2).sum(1)[None] - 2 * r1 @ C1.T
    second = np.argsort(d2, 1)[:, 1]
    nll, wrong, near = [], 0, 0
    for i in range(0, len(ex), bs):
        b = ex[i:i + bs]
        x, lens = T.pad_inputs(b, dev)
        L = x.shape[1]
        attn = (torch.arange(L, device=dev)[None, :] < lens[:, None]).long()
        dec = torch.zeros((len(b), 1), dtype=torch.long, device=dev)
        lg = model.decode_logits(model.encode(x, attn), attn, dec)[:, 0, T.OFF:T.OFF + T.CB].float()
        lp = torch.log_softmax(lg, -1).cpu().numpy()
        y = np.array([codes_of[e[2]][0] for e in b])
        nll.append(-lp[np.arange(len(b)), y])
        pred = lp.argmax(1)
        w = pred != y
        wrong += int(w.sum())
        near += int((pred[w] == second[[e[2] for e in b]][w]).sum())
    return {"l1_nll": float(np.concatenate(nll).mean()), "l1_wrong_rate": wrong / len(ex),
            "l1_near_miss_rate": near / max(wrong, 1)}


def mean_rows(rows, mask=None):
    if mask is not None:
        rows = [r for r, m in zip(rows, mask) if m]
    if not rows:
        return {"n": 0}
    out = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
    out["n"] = len(rows)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cond", required=True)
    ap.add_argument("--tok", default="s42")
    ap.add_argument("--gen-seed", type=int, default=42)
    ap.add_argument("--frac", type=float, default=0.25)
    ap.add_argument("--out", required=True)
    ap.add_argument("--stop-after", type=int, default=None)    # 시험용
    ap.add_argument("--log-every", type=int, default=1000)
    ap.add_argument("--max-steps", type=int, default=None)    # 시험용: step 상한 대체
    ap.add_argument("--vsub", type=int, default=None)         # 시험용: 검증 질의 부분표본
    ap.add_argument("--patience", type=int, default=None)     # 조기 종료 인내 평가 횟수 대체(학습 길이 교란 대조)
    a = ap.parse_args()
    out = a.out
    os.makedirs(out, exist_ok=True)
    if os.path.exists(f"{out}/_DONE.json"):
        print("done already")
        return
    dev = torch.device("cuda:0")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    spec = json.load(open(f"{WORK}/{GEN_SPEC[a.tok]}/spec.json"))
    scfg = spec["cfg"]
    hp = scfg["hparams"]
    assert hp.get("user_tokens") is False
    inter = json.load(open(spec["inputs"]["inter"]))
    codes_of = T.parse_index(json.load(open(spec["inputs"]["index"])))
    utok = {u: None for u in inter}
    S = dict(np.load(f"{ROOT}/out/{a.tok}/states.npz"))
    assert all(tuple(codes_of[i][:3]) == tuple(S["codes"][i]) for i in range(len(S["codes"])))

    users = sorted(inter, key=int)
    keep = set(np.array(users)[np.random.default_rng(0).permutation(len(users))[:int(round(a.frac * len(users)))]]) \
        if a.frac < 1 else set(users)
    tr = T.build_split({u: inter[u] for u in users if u in keep}, codes_of, utok, "train", 20)
    va = T.build_split(inter, codes_of, utok, "valid", 20)
    v_sel = [e for e in va if not is_judge(e[0])]
    v_judge = [e for e in va if is_judge(e[0])]
    train_targets = {e[2] for e in tr}

    x, lens, y = tensorize(tr, codes_of, dev)
    tgt_items = torch.tensor([e[2] for e in tr], device=dev)
    cfg = build_cfg(a.cond)
    C = S["C"].copy()
    if (cfg["perm"] or cfg["normperm"]) and cfg.get("t1"):
        rng = np.random.default_rng(perm_seed(a.gen_seed))
        P = [C[k][rng.permutation(T.CB)] for k in range(3)]
        if cfg["normperm"]:
            P = [P[k] / np.linalg.norm(P[k], axis=1, keepdims=True) * np.linalg.norm(C[k], axis=1, keepdims=True)
                 for k in range(3)]
        C = np.stack(P)
    if cfg.get("pool"):
        f1 = np.bincount([codes_of[e[2]][0] for e in tr], minlength=T.CB).astype(float)
        cfg["pool"] = pool_setup(cfg["pool"], S["C"][0], f1)
    q, tinfo = teacher(cfg, S)
    qt = torch.tensor(q, device=dev) if q is not None else None

    base = T.make_model(CONFIG_JSON, seed=a.gen_seed)
    model = Xfer(base, C, {k: v for k, v in cfg.items() if k not in ("perm", "normperm", "teacher")}, seed=a.gen_seed).to(dev)
    delta = [p for n, p in model.named_parameters() if n == "delta"]
    rest = [p for n, p in model.named_parameters() if n != "delta"]
    groups = [{"params": rest}] + ([{"params": delta, "scale_parameter": False}] if delta else [])
    opt = T.make_adafactor(groups, lr=T.rsqrt_lr(0, hp["lr"], hp["warmup_steps"]), nosync=True)
    total, bs = int(a.max_steps or hp["steps"]), int(hp["batch_size"])
    if a.vsub:
        v_sel, v_judge = v_sel[:a.vsub], v_judge[:a.vsub]
    stream = Stream(x.shape[0], a.gen_seed)
    ck = f"{out}/ckpt_latest.pt"
    step, logs, best, bad, stopped = 0, [], {"ndcg@10": -1.0, "step": None}, 0, None
    patience = int((scfg.get("early_stop") or {}).get("patience", 0)) if a.patience is None else a.patience
    torch.manual_seed(a.gen_seed)
    if os.path.exists(ck):
        st = torch.load(ck, map_location="cpu", weights_only=False)
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        stream.load(st["stream"])
        torch.set_rng_state(st["rng_cpu"])
        torch.cuda.set_rng_state(st["rng_cuda"])
        step, logs, best, bad = st["step"], st["logs"], st["best"], st["bad"]
        print(f"resumed at {step}", flush=True)
    meta = {"cond": a.cond, "cfg": cfg, "tok": a.tok, "gen_seed": a.gen_seed, "frac": a.frac,
            "train_samples": int(x.shape[0]), "train_users": len(keep), "v_sel": len(v_sel), "v_judge": len(v_judge),
            "teacher": tinfo, "n_params": sum(p.numel() for p in model.parameters())}
    json.dump(meta, open(f"{out}/meta.json", "w"), indent=1)
    print(json.dumps(meta), flush=True)
    vs_x = v_sel
    model.train()
    acc, nacc, t0 = 0.0, 0, time.time()
    while step < total:
        idx = stream.next(bs).to(dev)
        lb = lens[idx]
        L = int(lb.max())
        attn = (torch.arange(L, device=dev)[None, :] < lb[:, None]).long()
        lr = T.rsqrt_lr(step, hp["lr"], hp["warmup_steps"])
        for g in opt.param_groups:
            g["lr"] = lr
        loss, parts = model.loss(x[idx, :L], attn, y[idx], qt[tgt_items[idx]] if qt is not None else None)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        acc += float(parts["ce"])
        nacc += 1
        step += 1
        if step % a.log_every == 0:
            rec = {"step": step, "lr": lr, "train_ce": acc / nacc, "s_per_step": (time.time() - t0) / nacc,
                   **{k: float(v) for k, v in parts.items() if k != "ce"}}
            if delta:
                rec["delta_rms"] = float(delta[0].detach().pow(2).mean().sqrt())
            acc, nacc, t0 = 0.0, 0, time.time()
            if is_val_step(step, int(scfg.get("val_every", 10000)), scfg.get("val_schedule")) or step == total:
                nd = mean_rows(rank_eval(model, vs_x, codes_of, dev))["ndcg@10"]
                rec["vsel_ndcg@10"] = nd
                if nd > best["ndcg@10"]:
                    best = {"ndcg@10": nd, "step": step}
                    torch.save(model.state_dict(), f"{out}/best.pt.tmp")
                    os.replace(f"{out}/best.pt.tmp", f"{out}/best.pt")
                    bad = 0
                else:
                    bad += 1
                if patience and bad >= patience:
                    stopped = step
                model.train()
            logs.append(rec)
            print(json.dumps(rec), flush=True)
        if stopped or step % 5000 == 0 or step == a.stop_after:
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "stream": stream.state(),
                        "rng_cpu": torch.get_rng_state(), "rng_cuda": torch.cuda.get_rng_state(), "step": step,
                        "logs": logs, "best": best, "bad": bad}, ck + ".tmp")
            os.replace(ck + ".tmp", ck)
            if step == a.stop_after:
                return
        if stopped:
            break
    # V-judge 평가 (최고 체크포인트)
    model.load_state_dict(torch.load(f"{out}/best.pt", map_location=dev))
    rows = rank_eval(model, v_judge, codes_of, dev)
    unseen = [e[2] not in train_targets for e in v_judge]
    res = {"best": best, "stopped": stopped, "steps_done": step,
           "judge_all": mean_rows(rows), "judge_target_seen": mean_rows(rows, [not u for u in unseen]),
           "judge_target_unseen": mean_rows(rows, unseen),
           "mech": level1_mech(model, v_judge, codes_of, S, dev),
           "early_curve_area_vsel": float(np.mean([r["vsel_ndcg@10"] for r in logs
                                                   if "vsel_ndcg@10" in r and r["step"] <= 20000]))}
    json.dump({"rows": rows}, open(f"{out}/judge_rows.json", "w"))
    json.dump({"meta": meta, "result": res, "logs": logs}, open(f"{out}/_DONE.json.tmp", "w"), indent=1)
    os.replace(f"{out}/_DONE.json.tmp", f"{out}/_DONE.json")
    print("DONE", json.dumps(res["judge_all"]), flush=True)


if __name__ == "__main__":
    main()
