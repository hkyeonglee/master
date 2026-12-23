"""q24 외부 기준선 ETEGRec 공용 모듈(etg_lib.py). 공식 코드(q24/ext/third_party/ETEGRec, 커밋 945d000a)는 수정하지 않고 경로로 불러온다.
(1) 공식 파일 sha256 대조(official_sha256.json) (2) 없는 패키지(accelerate·colorama·faiss)의 단일 프로세스 대역(shim)
(3) 공식 설정 읽기(config/scientific.yaml + run.sh) → 고정값 대조 → 우리 편차만 덮어쓰기 (4) fw/common 분할 → 공식 Dataset 입력(상품 번호 +1, 0 = 채움)
(5) 누수·일관성 assert (6) 모형 무관 트라이 제약 빔(eval24의 beam9·lists9 규약) (7) eval24 형식 사례 파일 기록.
외부 코드는 신뢰하지 않는 자료로 취급한다: 실행 전 전체를 읽었고(SPEC 1절), sha256이 달라지면 중단한다."""
import os, sys, json, hashlib, types, importlib, contextlib, random, time
import numpy as np, torch

HERE = os.path.dirname(os.path.abspath(__file__)); Q24 = os.path.dirname(os.path.dirname(HERE))
TP = os.path.join(os.path.dirname(HERE), "third_party", "ETEGRec"); TP_COMMIT = "945d000af19e47254e1310937ac32ea8222e2739"
NI = float("-inf"); CB = 256; LV = 4


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()


def check_official():
    """내려받은 공식 파일이 읽고 검토한 판본 그대로인지 확인한다."""
    ref = json.load(open(f"{HERE}/official_sha256.json")); assert ref["commit"] == TP_COMMIT
    for rel, s in ref["files"].items(): assert sha256_file(f"{TP}/{rel}") == s, ("공식 파일이 검토 판본과 다름", rel)
    return ref


# ---------------------------------------------------------------- (2) 대역(shim)
class _Accelerator:
    """accelerate.Accelerator의 단일 프로세스 동작만 옮긴 대역. 공식 trainer.py가 쓰는 메서드만 둔다.
    (실제 accelerate의 단일 프로세스 경로: prepare = 모형을 장치로 옮김, backward = loss.backward(), 누적 1이면 optimizer·scheduler는 매 step 그대로)"""
    is_main_process = True
    def __init__(self, *a, **k): self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    def prepare(self, *objs):
        out = tuple(o.to(self.device) if isinstance(o, torch.nn.Module) else o for o in objs); return out if len(out) > 1 else out[0]
    def accumulate(self, *models): return contextlib.nullcontext()
    def backward(self, loss): loss.backward()
    def clip_grad_norm_(self, params, max_norm): return torch.nn.utils.clip_grad_norm_(params, max_norm)
    def gather(self, x): return x
    def gather_for_metrics(self, x): return x
    def wait_for_everyone(self): pass
    def unwrap_model(self, m): return m
    def save(self, obj, f): torch.save(obj, f)


class _PartialState:
    num_processes = 1
    def __init__(self): self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _set_seed(seed):   # accelerate.utils.set_seed와 같은 호출
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def install_shims():
    acc = types.ModuleType("accelerate"); acc.Accelerator = _Accelerator; acc.PartialState = _PartialState
    accu = types.ModuleType("accelerate.utils"); accu.set_seed = _set_seed; acc.utils = accu
    col = types.ModuleType("colorama"); col.init = lambda *a, **k: None
    fa = types.ModuleType("faiss")   # 공식 utils.kmeans(미사용 함수)에서만 참조
    for n, m in (("accelerate", acc), ("accelerate.utils", accu), ("colorama", col), ("faiss", fa)):
        assert n not in sys.modules or getattr(sys.modules[n], "__file__", None) is None, ("실제 패키지가 이미 import됨", n); sys.modules[n] = m


def load_official():
    """공식 모듈(utils, layers, vq, model, metrics, data, trainer)을 수정 없이 import한다. 이름 충돌이 있으면 중단."""
    check_official(); names = ["utils", "layers", "vq", "model", "metrics", "data", "trainer"]
    for n in names: assert n not in sys.modules, ("모듈 이름 충돌", n, sys.modules[n])
    # transformers는 accelerate 설치 여부를 find_spec으로 검사하므로, 공식 모듈이 쓰는 transformers 이름을 대역 설치 전에 모두 불러 둔다
    from transformers import GenerationMixin, T5Config, T5ForConditionalGeneration, get_linear_schedule_with_warmup, get_constant_schedule_with_warmup   # noqa: F401
    from transformers.optimization import get_scheduler   # noqa: F401
    from transformers.modeling_outputs import ModelOutput, BaseModelOutput   # noqa: F401
    install_shims()
    if not hasattr(np, "asfarray"): np.asfarray = lambda a, dtype=np.float64: np.asarray(a, dtype=dtype)   # numpy 2에서 없어진 별칭(공식 metrics.py가 사용). 값은 같다
    sys.path.insert(0, TP)
    try: mods = {n: importlib.import_module(n) for n in names}
    finally:
        sys.path.remove(TP)
        for n in ("accelerate", "accelerate.utils", "colorama", "faiss"): sys.modules.pop(n, None)   # 공식 모듈은 import 시점에 이름을 묶어 두므로 대역은 이후 필요 없다(transformers의 설치 검사와 충돌 방지)
    for n, m in mods.items(): assert os.path.realpath(m.__file__) == os.path.realpath(f"{TP}/{n}.py"), (n, m.__file__)
    return types.SimpleNamespace(**mods)


# ---------------------------------------------------------------- (3) 설정
OFFICIAL_CFG = {   # config/scientific.yaml(공개된 유일한 설정) 값. 실행 때 파일에서 다시 읽어 이 표와 대조한다
    "dataset": "scientific", "seed": 2020, "reproducibility": True, "log_dir": "./logs", "map_path": ".emb_map.json", "semantic_emb_path": "scientific_emb_256.npy",
    "semantic_hidden_size": 256, "code_num": 256, "code_length": 4, "epochs": 400, "lr_rec": 0.005, "lr_id": 0.0001, "weight_decay": 0.05,
    "id_vq_loss": 1, "id_code_loss": 0, "id_kl_loss": 0.0001, "id_dec_cl_loss": 0.0003, "rec_vq_loss": 0, "rec_code_loss": 1, "rec_kl_loss": 0.0001, "rec_dec_cl_loss": 0.0003,
    "cycle": 2, "sim": "cos", "warmup_steps": 8000, "batch_size": 512, "eval_batch_size": 32, "num_workers": 8, "eval_step": 2, "learner": "AdamW", "data_path": "./dataset",
    "lr_scheduler_type": "cosine", "gradient_accumulation_steps": 1, "max_his_len": 50, "early_stop": 15, "metrics": "recall@1,recall@5,ndcg@5,recall@10,ndcg@10", "valid_metric": "ndcg@10",
    "max_length": 210, "encoder_layers": 6, "decoder_layers": 6, "d_model": 128, "d_ff": 512, "num_heads": 4, "d_kv": 64, "dropout_rate": 0.1, "activation_function": "relu",
    "feed_forward_proj": "relu", "num_beams": 20, "alpha": 1, "warm_epoch": 10, "rqvae_path": "./dataset/scientific/256-512-256-128.rqvae.pth",
    "num_emb_list": [256, 256, 256], "beta": 0.25, "e_dim": 128, "layers": [512, 256], "vq_type": "vq", "dist": "l2", "tau": 0.07, "kmeans_init": False, "kmeans_iters": 100,
    "dropout_prob": 0.0, "bn": False, "loss_type": "mse"}
OFFICIAL_RUNSH = {"lr_rec": 0.005, "lr_id": 0.0001, "cycle": 2, "eval_step": 2, "rec_kl_loss": 0.0001, "rec_dec_cl_loss": 0.0003, "id_kl_loss": 0.0001, "id_dec_cl_loss": 0.0003}
OFFICIAL_PRETRAIN = ["--lr", "1e-3", "--epochs", "10000", "--batch_size", "1024", "--weight_decay", "1e-4", "--lr_scheduler_type", "linear", "--e_dim", "128", "--quant_loss_weight", "1.0",
                     "--beta", "0.25", "--num_emb_list", "256", "256", "256", "--sk_epsilons", "0.0", "0.0", "0.0", "--layers", "512", "256", "--vq_type", "vq", "--loss_type", "mse",
                     "--dist", "l2", "--kmeans_init", "True"]   # RQVAE/run_pretrain.sh 인자(장치·경로 제외)


def official_config():
    import yaml
    cfg = yaml.safe_load(open(f"{TP}/config/scientific.yaml")); assert cfg == OFFICIAL_CFG, {k: (cfg.get(k), OFFICIAL_CFG.get(k)) for k in set(cfg) | set(OFFICIAL_CFG) if cfg.get(k) != OFFICIAL_CFG.get(k)}
    sh = {}
    for ln in open(f"{TP}/run.sh"):
        ln = ln.strip().rstrip("\\").strip()
        if ln.startswith("--") and "=" in ln and not ln.startswith("--config"): k, v = ln[2:].split("="); sh[k] = float(v) if "." in v else int(v)
    assert sh == OFFICIAL_RUNSH, sh
    pre = open(f"{TP}/RQVAE/run_pretrain.sh").read().replace("\\\n", " ").split("main.py")[1].split()
    pre = [a for i, a in enumerate(pre) if not (a in ("--device", "--data_path", "--ckpt_dir") or (i > 0 and pre[i - 1] in ("--device", "--data_path", "--ckpt_dir")))]
    assert pre == OFFICIAL_PRETRAIN, pre
    cfg.update(sh); return cfg


def our_config(ds, seed, sem_dim, rqvae_path, save_path, overrides=None):
    """공식 설정에서 우리 편차(SPEC 4절)만 덮어쓴 실행 설정. overrides는 smoke 전용."""
    cfg = official_config()
    ours = {"dataset": ds, "seed": seed, "semantic_hidden_size": sem_dim, "max_his_len": 20, "rqvae_path": rqvae_path, "save_path": save_path, "log_dir": save_path,
            "num_workers": 0,   # 결과와 무관한 실행 설정(배치 순서·값 불변)
            "data_path": None, "map_path": None, "semantic_emb_path": None}   # 공식 파일 형식은 쓰지 않는다(fw/common에서 직접 구성)
    cfg.update(ours); cfg.update(overrides or {}); return cfg, {"ours": ours, "overrides": overrides or {}}


# ---------------------------------------------------------------- (4)(5) 데이터와 누수 assert
def load_data(C):
    """fw/common(tune7 경유, 동률 셔플 끔) 분할. 반환 inter, tr, vsel, vj, te, N. 예시 = (사용자, 입력 토큰, 정답 상품, 이력 상품 최근 20)."""
    raw = json.load(open(C.SPEC["inputs"]["inter"])); inter, codes, _ = C.load()
    assert inter == raw, "동률 셔플이 켜져 있음(obsgap/tune7.py 경유 필요)"
    eh = {r["ds"]: r for r in map(json.loads, open(f"{Q24}/expected_hashes.jsonl"))}[C.DS]
    assert sha256_file(C.SPEC["inputs"]["inter"]) == eh["inter_sha256"], "상호작용 파일 sha256 불일치"
    N = len(codes); assert sorted(codes) == list(range(N)), "상품 번호가 0..N-1이 아님"
    assert {i for s in inter.values() for i in s} <= set(range(N))
    tr, vsel, vj, te = C.splits(inter, codes); return inter, tr, vsel, vj, te, N, eh["inter_sha256"]


def assert_train_only(inter, tr):
    """학습 예시가 사용자별 s[:-2]의 연속 접두사(이력 최근 20)와 완전히 같은지: 원 상호작용에서 독립적으로 다시 만들어 비교한다."""
    exp = [(u, p[t], p[max(0, t - 20):t]) for u, s in inter.items() for p in [s[:-2]] for t in range(1, len(p))]
    assert len(exp) == len(tr) == sum(max(len(s) - 3, 0) for s in inter.values()), (len(exp), len(tr))
    for a, e in zip(exp, tr): assert a[0] == e[0] and a[1] == e[2] and list(a[2]) == list(e[3]), ("학습 예시가 s[:-2] 구간과 다름", e[0])
    return len(exp)


def assert_eval_cases(inter, ex, cut):
    """평가 사례: 정답 = s[-cut], 이력 = s[:-cut]의 최근 20(cut 2 = 검증, 1 = 시험)."""
    for e in ex: assert e[2] == inter[e[0]][-cut] and list(e[3]) == inter[e[0]][:-cut][-20:], ("평가 사례 구성 오류", e[0])


def to_seqs(ex):
    """공식 SequentialSplitDataset 입력: [이력 상품..., 정답 상품], 상품 번호 +1(0 = 채움)."""
    return [[i + 1 for i in e[3]] + [e[2] + 1] for e in ex]


def code_sha(code):
    """SID 색인(공식 get_code 출력: 길이 N+1, 0행 = [-1,-1,-1,-1]) 내용 해시. 파일 형식(json 공백)과 무관하게 같은 값."""
    a = np.asarray(code, np.int64); assert a.ndim == 2 and a.shape[1] == LV; return hashlib.sha256(a.tobytes()).hexdigest()


def check_codes(code, N):
    a = np.asarray(code, np.int64); assert a.shape == (N + 1, LV) and (a[0] == -1).all() and a[1:].min() >= 0 and a[1:].max() < CB, "SID 색인 형식 오류"
    assert len({tuple(r) for r in a[1:].tolist()}) == N, "SID 중복(넷째 코드로 구분되지 않음)"
    return a[1:]


# ---------------------------------------------------------------- (6) 트라이 제약 빔(모형 무관)
def build_trie(I, dev):
    """I [N,4] 코드 → 단계별 자식 표 TT[t][부모 번호, 코드] = 자식 번호(-1 = 없음; 단계 4의 자식 번호 = 상품 번호), 정답 접두사 번호 GID[t][상품].
    joint.py 머리의 T1~T4·P1~P3와 같은 구성(1:1 색인 전제, 중복이면 중단)."""
    N = len(I); k2, k3 = {}, {}; p1 = I[:, 0].copy(); p2 = np.zeros(N, np.int64); p3 = np.zeros(N, np.int64)
    for v in range(N): p2[v] = k2.setdefault((int(I[v, 0]), int(I[v, 1])), len(k2)); p3[v] = k3.setdefault((int(p2[v]), int(I[v, 2])), len(k3))
    T2 = -np.ones((CB, CB), np.int64); T3 = -np.ones((len(k2), CB), np.int64); T4 = -np.ones((len(k3), CB), np.int64)
    for (c1, c2), j in k2.items(): T2[c1, c2] = j
    for (j2, c3), j in k3.items(): T3[j2, c3] = j
    for v in range(N): assert T4[p3[v], I[v, 3]] == -1, "SID 중복"; T4[p3[v], I[v, 3]] = v
    T1 = np.arange(CB, dtype=np.int64)[None, :].copy(); T1[0, [c for c in range(CB) if c not in set(p1.tolist())]] = -1
    TT = [torch.tensor(t, device=dev) for t in (T1, T2, T3, T4)]
    GID = [torch.tensor(p, device=dev) for p in (p1, p2, p3)] + [torch.arange(N, device=dev)]
    return TT, GID


@torch.no_grad()
def trie_beam(stepper, Bn, B, TT, GID, dev, gold=None):
    """유효 SID 트라이 제약 빔 B(q9/lib9.py beam9의 기본 경로와 같은 절차). stepper.logp(t) → [Bn·B, 256] = 단계 t 코드의 log 확률(모형 자신의 softmax 정규화, 재정규화 없음),
    stepper.advance(srow, ck, t) = 빔 재배열 + 코드 추가. 반환 상품 [Bn,B], 점수(log 확률 합), 유효 표지, 정답 접두사 생존 [Bn,4]."""
    nr = Bn * B; scores = torch.full((Bn, B), NI, device=dev); scores[:, 0] = 0.0; par = torch.zeros(nr, dtype=torch.long, device=dev); surv = torch.zeros((Bn, LV), dtype=torch.bool, device=dev)
    for t in range(LV):
        ch = torch.where(torch.isfinite(scores.reshape(nr, 1)), TT[t][par], torch.full((nr, CB), -1, dtype=torch.long, device=dev)); ok = ch >= 0
        lp = stepper.logp(t).float(); assert lp.shape == (nr, CB); lp = lp.masked_fill(~ok, NI)
        base = torch.where(torch.isfinite(scores), scores, torch.zeros_like(scores)).reshape(nr, 1); cv = (base + lp).view(Bn, B * CB)
        top, ix = cv.topk(min(B, cv.shape[1]), 1); bm, ck = ix // CB, ix % CB
        srow = ((torch.arange(Bn, device=dev) * B)[:, None] + bm).view(-1); newpar = ch[srow, ck.view(-1)]
        stepper.advance(srow, ck.view(-1), t); scores = top; par = newpar.clamp(min=0)
        if gold is not None: surv[:, t] = ((newpar.view(Bn, B) == GID[t][gold][:, None]) & torch.isfinite(top)).any(1)
    itm = newpar.view(Bn, B); return itm, scores, (itm >= 0) & torch.isfinite(scores), surv


def beam_lists(itm, sc, val, HS):
    """점수 내림차순 정렬 → 이력 상품 제외(q9/lib9.py lists9와 같음). 반환 사례별 [(상품, 점수), ...]."""
    od = torch.where(val, sc, torch.full_like(sc, NI)).argsort(1, descending=True).cpu().numpy(); it_ = itm.cpu().numpy(); v_ = val.cpu().numpy(); s_ = sc.cpu().numpy()
    return [[(int(it_[r][j]), float(s_[r][j])) for j in od[r] if v_[r][j] and int(it_[r][j]) not in HS[r]] for r in range(len(HS))]


class EtgStepper:
    """공식 Model(model.py)의 forward만 써서 단계별 log 확률을 낸다. 점수 정규화 = 수준별 256 코드 softmax(공식 학습 손실 F.cross_entropy(logits.view(-1, 256))와 같은 정규화)."""
    def __init__(self, model, input_ids, attention_mask, B):
        from transformers.modeling_outputs import BaseModelOutput
        self.m = model; emb = model.get_input_embeddings(input_ids.clone(), attention_mask)   # 공식 함수가 input_ids의 -1을 제자리에서 0으로 바꾸므로 사본을 넘긴다
        enc = model.get_encoder()(inputs_embeds=emb, attention_mask=attention_mask, return_dict=True).last_hidden_state
        self.enc = BaseModelOutput(last_hidden_state=enc.repeat_interleave(B, 0)); self.attn = attention_mask.repeat_interleave(B, 0)
        self.dec = torch.full((input_ids.shape[0] * B, 1), model.config.decoder_start_token_id, dtype=torch.long, device=input_ids.device)
    def logp(self, t):
        out = self.m.forward(encoder_outputs=self.enc, attention_mask=self.attn, decoder_input_ids=self.dec); return torch.log_softmax(out.logits[:, -1, :], -1)
    def advance(self, srow, ck, t): self.dec = torch.cat([self.dec[srow], ck[:, None]], 1)


def etg_inputs(code_t, hists, dev):
    """이력 상품(0 기준 번호) 목록들 → 공식 trainer와 같은 입력: 상품 번호 +1 열을 뒤쪽 0 채움 → 코드 표 조회(채움 = -1) → attention_mask = (코드 != -1)."""
    L = max(len(h) for h in hists); ids = torch.zeros((len(hists), L), dtype=torch.long, device=dev)
    for r, h in enumerate(hists): ids[r, :len(h)] = torch.tensor([i + 1 for i in h], device=dev)
    x = code_t[ids].contiguous().clone().view(len(hists), -1); return x, (x != -1).bool()


# ---------------------------------------------------------------- (7) 평가 규약 E20과 사례 파일
@torch.no_grad()
def eval_cases(make_stepper, I, inter, ex, cut, dev, K=20, bs=64):
    """ex의 각 사례를 트라이 제약 빔 K로 평가. make_stepper(b) → stepper(행 수 len(b)·K). 이력 제외 = inter[u][:-cut] 전체. eval24와 같은 열을 돌려준다."""
    TT, GID = build_trie(I, dev); n = len(ex); HS = lambda e: set(inter[e[0]][:-cut])
    REC = -np.ones((n, K), np.int32); SCO = np.full((n, K), np.nan, np.float32); RK = np.zeros(n, np.int32); SV = np.zeros((n, LV), bool); NV = np.zeros(n, np.int16)
    for i in range(0, n, bs):
        b = ex[i:i + bs]; g = torch.tensor([e[2] for e in b], device=dev)
        itm, sc, val, sv = trie_beam(make_stepper(b), len(b), K, TT, GID, dev, gold=g); SV[i:i + len(b)] = sv.cpu().numpy(); NV[i:i + len(b)] = val.sum(1).cpu().numpy()
        for r, (e, l_) in enumerate(zip(b, beam_lists(itm, sc, val, [HS(e) for e in b]))):
            ids = [a_ for a_, _ in l_][:K]; REC[i + r, :len(ids)] = ids; SCO[i + r, :len(ids)] = [s_ for _, s_ in l_][:K]; RK[i + r] = ids.index(e[2]) + 1 if e[2] in ids else 0
    el = np.array([e[2] not in HS(e) for e in ex]); hit = lambda k: ((RK >= 1) & (RK <= k)).astype(np.float32)
    N10 = np.where((RK >= 1) & (RK <= 10), 1 / np.log2(RK.clip(min=1) + 1), 0).astype(np.float32)
    return dict(recommended_item_ids=REC, recommended_scores=SCO, target_rank_within_saved_list=RK, R10=hit(10), N10=N10, R20=hit(20), survive=SV, target_eligible=el,
                exclusion_reason=np.where(el, "", "target_in_history"), list_len_after_exclusion=(REC >= 0).sum(1).astype(np.int16), n_valid_beam=NV,
                n_excluded_from_beam=(NV - (REC >= 0).sum(1)).astype(np.int16))


def case_columns(C, inter, ex, cut, split, I):
    """eval24와 같은 사례 식별·부가 열(사용자, example_id, 이력 길이, 학습 전이 횟수, timestamp, 정답 SID)."""
    from collections import Counter
    cnt = Counter(C.train_pairs(inter)); TS = json.load(open(f"{C.GR}/data/{C.DS}/{C.DS}.inter_ts.json"))
    users = np.array([str(e[0]) for e in ex]); eid = np.array([f"{split}:{u}" for u in users]); tsl, tst = [], []
    for e in ex:
        s_ = inter[e[0]]; ts_ = TS.get(e[0]) if isinstance(TS, dict) else None; j = len(s_) - cut; okts = ts_ is not None and len(ts_) == len(s_)
        tst.append(ts_[j] if okts else -1); tsl.append(ts_[j - 1] if okts else -1)
    tsl, tst = np.array(tsl, np.int64), np.array(tst, np.int64)
    return dict(user_id=users, example_id=eid, target_item_id=np.array([e[2] for e in ex], np.int32), last_history_item_id=np.array([e[3][-1] for e in ex], np.int32),
                history_length_items=np.array([len(e[3]) for e in ex], np.int32), history_length_items_full=np.array([len(inter[e[0]]) - cut for e in ex], np.int32),
                train_pair_count=np.array([cnt[(e[3][-1], e[2])] for e in ex], np.int32), target_sid=np.array([list(I[e[2]]) for e in ex], np.int16),
                last_history_timestamp=tsl, target_timestamp=tst, same_day_flag=np.where((tsl >= 0) & (tst >= 0), (tsl // 86400) == (tst // 86400), False))


# ---------------------------------------------------------------- 공식 main.py train()의 모형 구성(값 그대로)
def build_models(O, cfg, n_items_plus1, sem_emb=None):
    """공식 main.py train()의 T5Config·Model·RQVAE 구성 줄을 옮긴 것. sem_emb [N, d]를 주면 semantic_embedding[1:]에 넣는다(0행 = 채움)."""
    from transformers import T5Config, T5ForConditionalGeneration
    mc = T5Config(num_layers=cfg['encoder_layers'], num_decoder_layers=cfg['decoder_layers'], d_model=cfg['d_model'], d_ff=cfg['d_ff'], num_heads=cfg['num_heads'], d_kv=cfg['d_kv'],
                  dropout_rate=cfg['dropout_rate'], activation_function=cfg['activation_function'], vocab_size=1, pad_token_id=0, eos_token_id=300, decoder_start_token_id=0,
                  feed_forward_proj=cfg['feed_forward_proj'], n_positions=cfg['max_length'])
    t5 = T5ForConditionalGeneration(config=mc)
    if not hasattr(t5, "_supports_cache_class"): t5._supports_cache_class = False   # transformers 5에서 없어진 속성. 공식 Model.__init__이 복사만 하고, HF generate 경로(prefix_allowed_tokens_fn)에서만 쓰인다(우리는 쓰지 않음)
    model_rec = O.model.Model(config=cfg, model=t5, n_items=n_items_plus1, code_length=cfg['code_length'], code_number=cfg['code_num'])
    if sem_emb is not None:
        assert sem_emb.shape == (n_items_plus1 - 1, cfg['semantic_hidden_size']), sem_emb.shape
        model_rec.semantic_embedding.weight.data[1:] = torch.tensor(sem_emb).to(model_rec.semantic_embedding.weight.device)
    model_id = O.vq.RQVAE(config=cfg, in_dim=model_rec.semantic_hidden_size)
    return model_rec, model_id


def strict_keys(model, state_dict, what):
    """공식 safe_load는 strict=False라 키가 어긋나도 조용히 넘어간다. 불러오기 전에 키·크기가 완전히 같은지 확인한다."""
    ms = model.state_dict(); assert set(ms) == set(state_dict), (what, sorted(set(ms) ^ set(state_dict)))
    for k in ms: assert ms[k].shape == state_dict[k].shape, (what, k, ms[k].shape, state_dict[k].shape)


@torch.no_grad()
def codes_from_tokenizer(model_id, sem, dev):
    """공식 Trainer.get_code와 같은 절차(RQ-VAE 3코드 + 같은 접두사 안 등장 순번을 넷째 코드로)를 독립적으로 다시 계산한다. sem [N, d] = 원 입력 임베딩. 반환 길이 N+1 목록(0행 = -1)."""
    from collections import defaultdict
    model_id.eval(); pre = model_id.get_indices(torch.tensor(np.asarray(sem), device=dev)).cpu().numpy().tolist(); seen = defaultdict(int); out = [[-1] * LV]
    for p in pre: k = tuple(p); out.append(list(p) + [seen[k]]); seen[k] += 1
    return out


class TigerStepper:
    """양성 대조용: 표준 TIGER(fw/common.make_model의 Xfer)를 같은 트라이 빔에 물린다. 점수 = 전체 어휘 log softmax에서 수준 t 코드 구간(eval24·beam9 기본 경로와 같음)."""
    def __init__(self, m, x, attn, B, OFF, PAD):
        import torch.nn.functional as F
        self.F = F; self.m = m; self.W = m.emb_matrix(); self.OFF = OFF; self.enc = m.encode(x, attn, self.W).repeat_interleave(B, 0); self.attn = attn.repeat_interleave(B, 0)
        self.seq = torch.full((x.shape[0] * B, 1), PAD, dtype=torch.long, device=x.device)
    def logp(self, t):
        h = self.m.base.decoder(inputs_embeds=self.F.embedding(self.seq, self.W), encoder_hidden_states=self.enc, encoder_attention_mask=self.attn).last_hidden_state[:, -1]
        return torch.log_softmax(self.F.linear(h * (self.m.d ** -0.5), self.W).float(), -1)[:, self.OFF + CB * t:self.OFF + CB * (t + 1)]
    def advance(self, srow, ck, t): self.seq = torch.cat([self.seq[srow], ck[:, None] + self.OFF + CB * t], 1)


# 12-12 수정: fw/common.emb_path()는 SPEC의 토크나이저 입력을 돌려주는데, Toys·Sports의 표준 TIGER는 tune7.py의 V7 색인(v9_v7tok)을 쓰고
# 그 토크나이저(tiger_orig-3ae486e77756 / d3d189061d8e)의 입력은 sentence-T5 base다(SPEC 쪽은 XXL). 표준 TIGER와 같은 입력을 쓰도록 여기서 고정한다.
_V7_EMB = {"ToysRaw2014": "/data2/home/hklee/ETC/genrec_repro/work/ToysRaw2014/1_text_emb/sentence_t5-f4300e6f0deb/emb.npy",
           "SportsRaw2014": "/data2/home/hklee/ETC/genrec_repro/work/SportsRaw2014/1_text_emb/sentence_t5-59efcdfa0b56/emb.npy"}
def tiger_emb_path(C):
    return _V7_EMB.get(C.DS) or C.emb_path()
