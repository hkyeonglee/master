"""원 순서 규약 TIGER 조정 래퍼(재현 보강 2차). noshuf7.py와 같되 환경변수로 드롭아웃·patience·입력 길이를 바꾼다. fw/*.py는 수정하지 않는다.
DROPOUT(T5 dropout_rate), PATIENCE(조기 종료), LR(common이 처리). Beauty는 RUNS_SFX=_noshuf를 직접 지정.
사용법: DS=ToysRaw2014 DROPOUT=0.2 python obsgap/tune7.py fw/train.py do2 42"""
import os, sys, runpy
GR = "/data2/home/hklee/ETC/genrec_repro"
V7 = {"ToysRaw2014": f"{GR}/work/ToysRaw2014/4_index/from_tokenizer-5cc16b418eaf/ToysRaw2014.index.v9_v7tok.json",
      "SportsRaw2014": f"{GR}/work/SportsRaw2014/4_index/from_tokenizer-722495537a8b/SportsRaw2014.index.v9_v7tok.json"}
ds = os.environ["DS"]
if os.environ.get("TOKIDX"): os.environ["INDEX"] = os.environ["TOKIDX"]   # 토크나이저 후보 인덱스(개정 3)
elif ds in V7: os.environ["INDEX"] = V7[ds]
os.environ.setdefault("RUNS_SFX", "_noshuf7")
sys.path.insert(0, "/data2/home/hklee/ETC/prefix_bridge/fw")
import common as C
C.shuffle_ties = lambda inter, TS, seed=1: inter
if os.environ.get("DROPOUT"):
    _mk = C.T.make_model; _d = float(os.environ["DROPOUT"])
    C.T.make_model = lambda cj, seed=None, overrides=None: _mk(cj, seed=seed, overrides={**(overrides or {}), "dropout_rate": _d})
if os.environ.get("PATIENCE"): C.SCFG["early_stop"] = {"patience": int(os.environ["PATIENCE"])}
if os.environ.get("MAXSTEPS"): C.HP["steps"] = int(os.environ["MAXSTEPS"])   # q24: 학습 상한 변경(장기 학습 통제 전용)
if os.environ.get("VALEVERY"): C.SCFG["val_schedule"] = [[None, int(os.environ["VALEVERY"])]]   # q22: 검증 간격을 학습 내내 일정하게(종료 창 비대칭 제거)
print("tune7", {k: os.environ.get(k) for k in ("DS", "RUNS_SFX", "LR", "DROPOUT", "PATIENCE", "VALEVERY", "INDEX", "MAXSTEPS", "WINDOW", "MILESTONES")}, flush=True)
script = sys.argv[1]; sys.argv = sys.argv[1:]
runpy.run_path(script, run_name="__main__")
