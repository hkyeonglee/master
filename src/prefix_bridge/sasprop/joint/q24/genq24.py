"""q24 대기열 생성(genq24.py). 사용: python genq24.py <그룹,...>  — 지정한 그룹의 작업을 q24/queue.json에 추가(이미 있는 이름은 건너뜀).
그룹: sports_main(Sports HP·B·HE·HD·HPb) | sasrec | abl_tb(Toys·Beauty Aw·HPm·HPx·HPn) | abl_sp(Sports 같은 4종) | vj_existing(기존 체크포인트 V-judge 원자료)
학습 작업은 학습 → V-judge 원자료(eval24, beam 20; A/B/HP/HPb는 TF=1)까지. test 평가는 사전 검토 통과 뒤 별도 그룹으로 추가한다."""
import json, os, sys
ROOT = "/data2/home/hklee/ETC/prefix_bridge"; Q = "sasprop/joint/q24"; PY = "/home/hklee/miniconda3/envs/mvsid/bin/python"
DSS = {"Toys": ("ToysRaw2014", "_noshuf7"), "Beauty": ("BeautyRaw2014", "_noshuf"), "Sports": ("SportsRaw2014", "_noshuf7")}
NAME = {"HPl": "HP-last-only", "Ap": "Ap", "X_itsa": "TIGER+ITSA", "X_ica": "TIGER+ICA", "HPxp": "HP-no-inter-pos", "A": "A", "B": "B", "HE": "HE", "HD": "HD", "HP": "HP", "HPb": "HPb", "HPm": "HP-no-intra", "HPx": "HP-no-inter", "HPn": "HP-flat-code", "Aw": "A-param"}
TFM = {"A", "B", "HP", "HPb"}; MS = "10000,20000,30000,50000,85000,120000"
def env(d): ds, sfx = DSS[d]; return f"DS={ds} RUNS_SFX={sfx}"
def evalcmd(d, arch, s, split="vjudge", beam=20, run=None, proto="L", ckpt=None):
    run = run or ("std" if arch == "A" else f"ds{arch}"); tf = "1" if (arch in TFM and beam == 20 and proto == "L") else "0"
    ckpt = ckpt or ("best_p0.pt" if proto == "P0" else "best.pt")
    return (f"{env(d)} SEED={s} ARCH={arch} RUN={run} MODEL={NAME[arch]} PROTO={proto} CKPT={ckpt} SPLIT={split} BEAM24={beam} TF={tf} {PY} obsgap/tune7.py {Q}/eval24.py "
            f"> {Q}/logs/eval_{split}_b{beam}_{proto}_{run}_{d}_g{s}.log 2>&1")
def train(d, arch, s, tier, w=7.0, fast=True):
    """q24 신규 run: L 규약(P0 검증 일정 + PATIENCE=0 WINDOW=20000 MAXSTEPS=200000)으로 학습하며 P0 그림자(patience 4, 상한 P0CAP)의 최고 체크포인트를 best_p0.pt로 저장.
    학습 뒤 V-judge 원자료 두 개: L(best.pt; A/B/HP/HPb는 TF=1)와 P0(best_p0.pt)."""
    ds, sfx = DSS[d]; tag = f"ds{arch}"; cap = 100000 if d == "Toys" else 200000
    tr = (f"{'FAST=1 ' if fast else ''}PATIENCE=0 WINDOW=20000 MAXSTEPS=200000 P0SHADOW=1 P0CAP={cap} MILESTONES={MS} {env(d)} {PY} obsgap/tune7.py sasprop/joint/q20/t20.py {tag} {s} --arch {arch} > {Q}/logs/train_{tag}_{d}_g{s}.log 2>&1")
    return {"name": f"{tag}_{d}_g{s}", "w": w, "tier": tier, "cmd": f"{tr} && [ -f runs/fw/{ds}{sfx}/{tag}_g{s}/_DONE.json ] && {evalcmd(d, arch, s)} ; {evalcmd(d, arch, s, proto='P0')}"}
def jobs(g):
    J = []
    if g == "sports_main":   # 우선순위 1
        for s in (42, 43, 44): J.append(train("Sports", "HP", s, 2))
        J.append(train("Sports", "B", 43, 2, fast=False))   # 12-05 FAST=0 P0 run(ckpt 75k)을 같은 옵티마이저 구현으로 재개 — P0 그림자는 원 run의 best·bad에서 이어감
        J.append(train("Sports", "B", 44, 2))
        for a in ("HE", "HD", "HPb"):
            for s in (42, 43, 44): J.append(train("Sports", a, s, 2))
    if g == "sasrec":   # 우선순위 2
        for d in DSS:
            for s in (42, 43, 44):
                ds = DSS[d][0]
                J.append({"name": f"sasrec_{d}_g{s}", "w": 2.5, "tier": 3, "cmd": f"DS={ds} RUNS_SFX=_noshuf HX=2 {PY} obsgap/noshuf.py {Q}/sas24.py --seed {s} --maxlen 20 --bs 256 --epochs 200 --patience 10 --s3rec --tag _q24 > {Q}/logs/sasrec_{d}_g{s}.log 2>&1"})
    if g == "aw":   # 우선순위 2
        for s in (42, 43, 44):
            for d in DSS: J.append(train(d, "Aw", s, 3))
    if g == "abl":   # 우선순위 3: HPx·HPm·HPn × 3 데이터셋
        for s in (42, 43, 44):
            for a in ("HPx", "HPm", "HPn"):
                for d in DSS: J.append(train(d, a, s, 4))
    if g == "hpxp":   # 우선순위 6
        for s in (42, 43, 44):
            for d in DSS: J.append(train(d, "HPxp", s, 7))
    if g == "ext_mod":   # 외부 기준선 모듈 대조(사용자 지시: 가장 마지막) — ITSA → ICA (SUP_01 9번)
        for a, t in (("X_itsa", 11), ("X_ica", 12)):
            for s in (42, 43, 44):
                for d in DSS: J.append(train(d, a, s, t))
    if g == "hpl":   # 24쪽 "마지막 표현만"(사용자 요청 12-07): 코드 memory를 아이템별 h4만, 그 밖은 HP와 같음
        for s in (42, 43, 44):
            for d in DSS: J.append(train(d, "HPl", s, 4))
    if g == "ap_sports":   # 9페이지 미실험 셀(사용자 요청 12-07): Sports Ap(q21 정의 그대로: 코드별 MLP d→1277→d, B와 매개변수 맞춤) 3시드, P0 그림자로 P0·L 모두
        for s in (42, 43, 44): J.append(train("Sports", "Ap", s, 1))
    if g == "vj_existing":   # 이미 끝난 P0 run의 V-judge 원자료(PROTO=P0, 원 best.pt). L이 공유인 셀은 manifest에서 같은 파일을 L로도 가리킨다
        have = {"Toys": {"A": (42, 43, 44), "B": (42, 43, 44), "HP": (42, 43, 44), "HE": (42, 43), "HD": (42, 43), "HPb": (42, 43)},
                "Beauty": {"A": (42, 43, 44), "B": (42, 43, 44), "HP": (42, 43), "HE": (42, 43), "HD": (42, 43), "HPb": (42, 43)},
                "Sports": {"A": (42, 43, 44), "B": (42,)}}
        for d, mm in have.items():
            for a, ss in mm.items():
                for s in ss:
                    c = evalcmd(d, a, s, proto="P0", ckpt="best.pt").replace("TF=0", "TF=1") if a in TFM else evalcmd(d, a, s, proto="P0", ckpt="best.pt")
                    J.append({"name": f"vjP0_{a}_{d}_g{s}", "w": 2.5, "tier": 2, "cmd": c})
    return J
if __name__ == "__main__":
    os.chdir(ROOT); qp = f"{Q}/queue.json"; q = json.load(open(qp)); have = {j["name"] for j in q["jobs"]}; add = []
    for g in sys.argv[1].split(","): add += [j for j in jobs(g) if j["name"] not in have]
    q["jobs"] += add; __import__("shutil").copy2(f"{ROOT}/{Q}/queue.json", f"{ROOT}/{Q}/queue_snapshots/queue_" + __import__("time").strftime("%m%d_%H%M%S") + "_genq24.py.json"); json.dump(q, open(qp + ".tmp", "w"), indent=1, ensure_ascii=False); os.replace(qp + ".tmp", qp); print("added", len(add), [j["name"] for j in add])
