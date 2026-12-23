"""q24/ext/etghgr/hgrj.py (12-22, 사용자 지시): "HGR + 토크나이저 공동 학습" 실행 래퍼(ext/etegrec/bb4.py와 같은 방식).
ETEGRec 공식 학습 절차(run_etegrec.py: 공식 Trainer.train() 교대 학습 → finetune(), 공식 설정·종료 규칙·사전 학습 RQ-VAE)와 평가기(eval_etegrec.py)를 그대로 실행하되
etg_lib.our_config(골격 값)와 etg_lib.build_models(추천기 = hgr_model.HGRModel)만 감싼다. 공식 코드·etg_lib·run/eval 스크립트는 수정하지 않는다.
사용: python -I obsgap/tune7.py sasprop/joint/q24/ext/etghgr/hgrj.py run_etegrec.py --run hgrj --out sasprop/joint/q24/ext/etghgr/runs
      RUN=hgrj MODEL=HGR+JointTok ... python -I obsgap/tune7.py sasprop/joint/q24/ext/etghgr/hgrj.py eval_etegrec.py --out sasprop/joint/q24/ext/etghgr/runs"""
import os, sys, json, time, runpy
HERE = os.path.dirname(os.path.abspath(__file__)); ETG = os.path.join(os.path.dirname(HERE), "etegrec"); sys.path.insert(0, ETG); sys.path.insert(0, HERE)
import etg_lib as L
import hgr_model as HM
_oc = L.our_config
def our_config(ds, seed, sem_dim, rqvae_path, save_path, overrides=None):
    cfg, note = _oc(ds, seed, sem_dim, rqvae_path, save_path, overrides); assert cfg["d_model"] == 128 and cfg["d_kv"] == 64 and cfg["dropout_rate"] == 0.1
    cfg.update(HM.BB); cfg["hgr"] = True; note = dict(note); note["hgr_backbone"] = HM.BB; note["recommender"] = "HGRModel(ext/etghgr/hgr_model.py)"; return cfg, note
L.our_config = our_config; L.build_models = HM.build_models
tgt = sys.argv[1]; assert tgt in ("run_etegrec.py", "eval_etegrec.py"), tgt; sys.argv = [f"{ETG}/{tgt}"] + sys.argv[2:]
assert "--out" in sys.argv and os.path.realpath(sys.argv[sys.argv.index("--out") + 1]) != os.path.realpath(f"{ETG}/runs"), "출력 폴더를 ETEGRec 기준선 폴더와 분리할 것(--out)"
if tgt == "run_etegrec.py": assert "--run" in sys.argv and sys.argv[sys.argv.index("--run") + 1].startswith("hgrj"), "run 이름은 hgrj로"
else: assert os.environ.get("RUN", "").startswith("hgrj") and os.environ.get("MODEL", "").startswith("HGR+JointTok"), "RUN=hgrj MODEL=HGR+JointTok 필요"
print("hgrj: recommender = HGRModel, backbone", HM.BB, flush=True); t0 = time.time()
runpy.run_path(f"{ETG}/{tgt}", run_name="__main__")
if tgt == "eval_etegrec.py":   # 평가기가 방금 쓴 메타 파일의 arch 문자열(평가기 안에 "ETEGRec(official ..)"로 고정)을 실제 추천기로 바로잡는다. 수치·다른 항목은 건드리지 않는다
    E = os.environ.get; od = E("OUTDIR", f"{L.Q24}/cases/{E('DS')}/{E('SPLIT', 'vjudge')}"); f = f"{od}/{E('MODEL')}__{E('PROTO', 'official')}__{E('RUN')}_g{E('SEED')}__b{E('BEAM24', '20')}.json"
    assert os.path.getmtime(f) >= t0, f; m = json.load(open(f)); m["arch_written_by_evaluator"] = m["arch"]; m["arch"] = "HGR(IPE 2 + ICE 2 + HCA decoder 4) in ETEGRec joint training(official 945d000a trainer)"; m["wrapper"] = "ext/etghgr/hgrj.py"
    json.dump(m, open(f, "w"), indent=1, ensure_ascii=False)
