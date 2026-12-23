"""HGR_final 구성 스크립트: 원본 작업 트리에서 최종 논문에 쓰인 코드·설정·집계 결과를 원래 상대 경로 그대로 복사하고 MANIFEST.tsv(sha256)를 만든다.
원본은 읽기만 한다. 다시 실행하면 사본을 원본의 현재 내용으로 갱신한다."""
import hashlib, os, shutil, glob
PB = "/data2/home/hklee/ETC/prefix_bridge"; GR = "/data2/home/hklee/ETC/genrec_repro"; OUT = "/data2/home/hklee/ETC/HGR_final"; J = "sasprop/joint"; Q = f"{J}/q24"
G = {  # 역할 → prefix_bridge 기준 상대 경로
 "공통(데이터·모델 생성·학습 루프·래퍼)": ["fw/common.py", "fw/train.py", "xfer/xfer.py", "xfer/train.py", "obsgap/tune7.py", "obsgap/noshuf.py", f"{J}/q22/fastopt.py"],
 "HGR·TIGER 모델과 학습(lib20: HP=HGR, HPb·HPl·HPn=ablation ①②③, Aw=파라미터 일치 TIGER)": [f"{J}/q20/lib20.py", f"{J}/q20/t20.py"],
 "평가(트라이 제약 beam 20)": [f"{J}/joint.py", f"{J}/q8/lib8.py", f"{J}/q9/lib9.py", f"{J}/q10/lib10.py", f"{J}/q11/lib11.py", f"{Q}/eval24.py", f"{Q}/expected_hashes.jsonl"],
 "부록 변형(전체 이력 IPE, 층 배분)": [f"{Q}/ext/mod_hpg.py", f"{Q}/ext/hplayers_impl.py", f"{Q}/ext/mod_hp13.py", f"{Q}/ext/mod_hp31.py"],
 "기준선 SASRec": [f"{Q}/sas24.py"],
 "기준선 SST": [f"{Q}/ext/sst/build_sst.py", f"{Q}/ext/sst/sstlib.py", f"{Q}/ext/sst/train_sst.py", f"{Q}/ext/sst/eval_sst.py"],
 "기준선 HCTM(재구현)": [f"{Q}/ext/mod_hctm.py"],
 "기준선 LETTER": [f"{Q}/ext/letter/lib_letter.py", f"{Q}/ext/letter/eval_letter.py", f"{Q}/ext/letter/register_letter.py", f"{Q}/ext/letter/mkq_letter.py", f"{Q}/ext/letter/letter_index_registry.jsonl",
                 f"{Q}/letter/beautyraw2014_letter4.yaml", f"{Q}/letter/toysraw2014_letter4.yaml", f"{Q}/letter/sportsraw2014_letter4.yaml", f"{Q}/letter/tick_letter.sh"],
 "실행 규약(200k 고정 F2, test 관문, 대기열)": [f"{Q}/mkF200.py", f"{Q}/mktestF2.py", f"{Q}/genq24.py", f"{Q}/sched24.py", f"{Q}/tick24.sh", f"{Q}/paper/p_queue_tests_extra.py", f"{Q}/paper/p_queue_hpg.py",
                 f"{Q}/paper/p_queue_hplayers.py", f"{Q}/paper/p_queue_letterF2.py", f"{Q}/F2_map.json", f"{Q}/F2_map_letter.json", f"{Q}/testF2_manifest.jsonl", f"{Q}/testF2_extra_manifest.jsonl"],
 "분석(관계 구간, 빈도, attention, 부록 표)": [f"{Q}/motiv/data_split_perf.py", f"{Q}/paper/f2_sparse_target.py", f"{Q}/paper/f2_layers.py", f"{Q}/paper/f2_hpg.py", f"{Q}/paper/p_f2_report.py", f"{Q}/params24.py",
                 f"{Q}/attn/attn24.py", f"{Q}/attn/attn24_f2.py", f"{Q}/attn/agg_attn_f2.py", f"{Q}/attn/run_f2.sh", f"{Q}/attn/cells_f2.txt"],
 "분석 산출(집계 json)": [f"{Q}/motiv/data_split_perf_{d}.json" for d in ("Beauty", "Toys", "Sports")] + [f"{Q}/paper/f2_sparse_target_{d}.json" for d in ("Beauty", "Toys", "Sports")] + [f"{Q}/paper/f2_layers.json", f"{Q}/paper/f2_hpg.json", f"{Q}/attn/SUMMARY_F2.json"],
 "기준선 ETEGRec(공식 코드 945d000a 래퍼; bb4.py = encoder 4 + decoder 4 골격 일치 판)": [f"{Q}/ext/etegrec/{f}" for f in ("etg_lib.py", "run_etegrec.py", "eval_etegrec.py", "pretrain_rqvae.py", "bb4.py", "chk_data.py", "chk_eval.py", "mkq_etegrec.py", "official_sha256.json", "SPEC.md")],
 "HGR + 토크나이저 공동 학습(ETEGRec 학습 틀에 HGR 생성기)": [f"{Q}/ext/etghgr/{f}" for f in ("hgr_model.py", "hgrj.py", "chk_port.py", "p_queue_hgrj.py", "p_queue_hgrj_tests.py")],
 "심사 보완 분석(관계 유형 정의·기여 분해·Sports·공동 학습 집계)": [f"{Q}/motiv/defense_rel.py", f"{Q}/motiv/defense_etg.py", f"{Q}/motiv/defense_rel_agg.py", f"{Q}/motiv/defense_hgrj.py", f"{Q}/motiv/defense/FEEDBACK_PREP.md"] + [f"{Q}/motiv/defense/{k}_{d}.json" for k in ("rel", "etg", "hgrj") for d in ("Beauty", "Toys", "Sports")],
 "구현 점검": [f"{Q}/chk24_hpg.py", f"{Q}/chk24_hplayers.py", f"{Q}/chk24_hpl.py", f"{Q}/chk24_extra.py"],
}
GRF = sorted(p[len(GR) + 1:] for p in glob.glob(f"{GR}/genrec/**/*.py", recursive=True)) + sorted(p[len(GR) + 1:] for p in glob.glob(f"{GR}/scripts/*")) + ["configs/defaults.yaml"] + sorted(p[len(GR) + 1:] for p in glob.glob(f"{GR}/configs/v7/*.yaml"))
SPEC = {"BeautyRaw2014": "tiger_orig-f111e1139e3a", "SportsRaw2014": "tiger_orig-c2a24b2d588f", "ToysRaw2014": "tiger_orig-7a6e215e0c3f"}
GRF += [f"work/{d}/5_recommender/{s}/{f}" for d, s in SPEC.items() for f in ("spec.json", "step_config.json")]
def sha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()
rows = []
def cp(root, rel, sub, role):
    src = f"{root}/{rel}"; assert os.path.isfile(src), src; dst = f"{OUT}/src/{sub}/{rel}"; os.makedirs(os.path.dirname(dst), exist_ok=True); shutil.copy2(src, dst); assert sha(src) == sha(dst); rows.append((f"src/{sub}/{rel}", role, src, sha(dst)))
for role, fs in G.items():
    for f in fs: cp(PB, f, "prefix_bridge", role)
for f in GRF:
    if os.path.isfile(f"{GR}/{f}"): cp(GR, f, "genrec_repro", "SID 파이프라인(Sentence-T5 → RQ-VAE → 색인)·T5 모델 정의")
with open(f"{OUT}/MANIFEST.tsv", "w") as f:
    f.write("사본\t역할\t원본\tsha256\n"); [f.write("\t".join(r) + "\n") for r in rows]
print(len(rows), "files")
