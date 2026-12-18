"""원 논문 규약 실행 래퍼: 같은 날 순서 무작위화(common.shuffle_ties)를 항등으로 바꾼 뒤 fw 스크립트를 그대로 실행한다.
fw/*.py는 수정하지 않는다. RUNS_SFX=_noshuf로 출력 디렉터리를 분리할 것.
사용법: DS=ToysRaw2014 RUNS_SFX=_noshuf python obsgap/noshuf.py fw/train.py base 42"""
import sys, runpy
sys.path.insert(0, "/data2/home/hklee/ETC/prefix_bridge/fw")
import common as C
C.shuffle_ties = lambda inter, TS, seed=1: inter  # 원 순서 유지(표준 전처리본과 동일)
script = sys.argv[1]; sys.argv = sys.argv[1:]
runpy.run_path(script, run_name="__main__")
