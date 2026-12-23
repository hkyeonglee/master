"""q24/ext/etegrec/bb4.py (12-14, 사용자 지시): ETEGRec 추천기 골격을 기준 TIGER와 같게(encoder 4층 + decoder 4층, d_ff 1024, 6헤드; d_model 128·d_kv 64·dropout 0.1은 원래 같음) 바꿔 실행하는 래퍼.
etg_lib.our_config만 감싸고(공식 코드·etg_lib·run/eval 스크립트 미수정) 대상 스크립트를 그대로 실행한다. 토크나이저(RQ-VAE 사전 학습본·구조)·학습 절차·종료 규칙은 공식 그대로.
사용: python -I obsgap/tune7.py ext/etegrec/bb4.py run_etegrec.py --run etegrec_bb4   /   RUN=etegrec_bb4 ... bb4.py eval_etegrec.py"""
import os, sys, runpy
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import etg_lib as L
BB = {"encoder_layers": 4, "decoder_layers": 4, "d_ff": 1024, "num_heads": 6}
_oc = L.our_config
def our_config(ds, seed, sem_dim, rqvae_path, save_path, overrides=None):
    cfg, note = _oc(ds, seed, sem_dim, rqvae_path, save_path, overrides); assert cfg["d_model"] == 128 and cfg["d_kv"] == 64 and cfg["dropout_rate"] == 0.1
    cfg.update(BB); note = dict(note); note["backbone_tiger"] = BB; return cfg, note
L.our_config = our_config
tgt = sys.argv[1]; sys.argv = [f"{HERE}/{tgt}"] + sys.argv[2:]
if tgt == "run_etegrec.py": assert "--run" in sys.argv and sys.argv[sys.argv.index("--run") + 1].startswith("etegrec_bb4"), "골격 변경 실행은 run 이름을 etegrec_bb4로"
else: assert os.environ.get("RUN", "").startswith("etegrec_bb4"), "RUN=etegrec_bb4 필요"
print("bb4: backbone", BB, flush=True); runpy.run_path(f"{HERE}/{tgt}", run_name="__main__")
