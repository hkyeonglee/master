"""프레임워크 공통 모듈 (데이터셋 무관). 환경변수 DS = BeautyRaw2014 | SportsRaw2014 | ToysRaw2014.
모든 실험은 강건성 규약: 같은 날 아이템 순서를 사용자별로 무작위화(rng(1))한 데이터로 학습·평가한다.
분할: 학습 = 사용자별 s[:-2] 연속 예시, V-sel/V-judge = s[-2] (사용자 sha1 짝홀), 시험 = s[-1] (이력 s[:-1]).
genrec_repro는 읽기만 한다."""
import glob, json, os, sys
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
for p in ("xfer", "dual"): sys.path.insert(0, f"{ROOT}/{p}")
import train as TR  # noqa: E402
from train import T, CONFIG_JSON, Stream, is_val_step, tensorize  # noqa: E402
from train import Xfer  # noqa: E402  # 표준 TIGER(입력·출력 embedding 표 공유). 2026-12-04: 표를 따로 둔 DualXfer는 잘못 구현된 TIGER로 판정되어 기준 코드에서 제외함(NOTICE_WRONG_TIGER.md)

DS = os.environ.get("DS", "BeautyRaw2014")
SPEC_ID = {"BeautyRaw2014": "tiger_orig-f111e1139e3a", "SportsRaw2014": "tiger_orig-c2a24b2d588f", "ToysRaw2014": "tiger_orig-7a6e215e0c3f"}
GR = "/data2/home/hklee/ETC/genrec_repro"
SPEC = json.load(open(f"{GR}/work/{DS}/5_recommender/{SPEC_ID[DS]}/spec.json"))
HP = dict(SPEC["cfg"]["hparams"]); SCFG = SPEC["cfg"]
if os.environ.get("LR"): HP["lr"] = float(os.environ["LR"])          # 데이터셋별 학습률 재설정(모든 조건에 동일 적용)
RUNS_SFX = os.environ.get("RUNS_SFX", "")
OUT = f"{ROOT}/out/fw/{DS}" + os.environ.get("RUNS_SFX", ""); RUNS = f"{ROOT}/runs/fw/{DS}" + os.environ.get("RUNS_SFX", "")
os.makedirs(OUT, exist_ok=True); os.makedirs(RUNS, exist_ok=True)
OFF, CB, PAD = T.OFF, T.CB, T.PAD


def shuffle_ties(inter, TS, seed=1):
    rr = np.random.default_rng(seed)
    for u, s in inter.items():
        t = TS[u]; o = list(s); i = 0
        while i < len(o):
            j = i
            while j + 1 < len(o) and t[j + 1] == t[i]: j += 1
            if j > i: seg = o[i:j + 1]; o[i:j + 1] = [seg[k] for k in rr.permutation(len(seg))]
            i = j + 1
        inter[u] = o
    return inter


def load(shuf=True):
    inter = json.load(open(SPEC["inputs"]["inter"]))
    TS = json.load(open(f"{GR}/data/{DS}/{DS}.inter_ts.json"))
    if shuf: inter = shuffle_ties(inter, TS, int(os.environ.get("SHUF_SEED", "1")))   # 순서 시드(강건성 재현 검사용)
    codes = T.parse_index(json.load(open(os.environ.get("INDEX") or SPEC["inputs"]["index"])))   # INDEX: 다른 SID(예: LETTER) 인덱스로 교체
    return inter, codes, TS


def splits(inter, codes):
    utok = {u: None for u in inter}
    tr = T.build_split(inter, codes, utok, "train", 20)
    va = T.build_split(inter, codes, utok, "valid", 20)
    te = T.build_split(inter, codes, utok, "test", 20)
    vsel = [e for e in va if not TR.is_judge(e[0])]; vj = [e for e in va if TR.is_judge(e[0])]
    return tr, vsel, vj, te


def emb_path(N=None):
    """SID 토크나이저가 쓴 sentence-T5 임베딩 (tokenizer spec의 inputs.emb)"""
    rep = SPEC["inputs"]["tokenizer_report"]; tspec = json.load(open(os.path.join(os.path.dirname(rep), "spec.json")))
    def find(d):
        if isinstance(d, dict):
            for k, v in d.items():
                if k == "emb" and isinstance(v, str) and v.endswith("emb.npy"): return v
                r = find(v)
                if r: return r
        return None
    f = find(tspec); assert f and (N is None or np.load(f, mmap_mode="r").shape[0] == N), f
    return f


def make_model(seed, dev):
    cfg = TR.build_cfg("E0")
    m = Xfer(T.make_model(CONFIG_JSON, seed=seed), np.zeros((3, 256, 32), np.float32),
                 {k: v for k, v in cfg.items() if k not in ("perm", "normperm", "teacher")}, seed=seed).to(dev)
    return m


def load_model(run_dir, dev):
    meta = json.load(open(f"{run_dir}/meta.json"))
    m = make_model(meta["gen_seed"], dev)
    m.load_state_dict(torch.load(f"{run_dir}/best.pt", map_location=dev)); m.eval()
    return m


def train_pairs(inter):
    """학습 구간 연속 전이 목록 (사용자 s[:-2])"""
    return [(p[k], p[k + 1]) for s in inter.values() for p in [s[:-2]] for k in range(len(p) - 1)]


def hist_of(inter, e, split):
    """질의 e의 이력(최근 20). valid: s[:-2], test: s[:-1]"""
    s = inter[e[0]]
    return (s[:-2] if split == "valid" else s[:-1])[-20:]
