# HGR_final

HGR(Hierarchical Generative Recommendation) 최종 논문·발표(HGR_defense_1217)에 쓰인 코드 모음. 결과 수치는 `RESULTS.md`.

- `src/` 안의 파일은 원본 작업 트리 파일과 바이트 단위로 같은 사본이다(원본 경로·sha256은 `MANIFEST.tsv`).
- 코드 안의 절대 경로는 원본 위치(`/data2/home/hklee/ETC/prefix_bridge`, `genrec_repro`)를 가리킨다. 이 폴더는 보관용이며, 실행은 원본 위치에서 한다.
- 데이터, 체크포인트, 사례별 예측 파일, 공식 외부 코드(SST·LETTER)는 복사하지 않았다.

## 구성

| 내용 | 파일 (`src/prefix_bridge/` 기준) |
|---|---|
| HGR 모델: IPE·ICE(`enc_hier`), HCA(`hca`), decoder(`dec_hier`) | `sasprop/joint/q20/lib20.py` (arch `HP`) |
| TIGER | `xfer/xfer.py`(Xfer), `fw/train.py` |
| 학습 | `sasprop/joint/q20/t20.py` (실행 래퍼 `obsgap/tune7.py`) |
| 평가 | `sasprop/joint/q24/eval24.py` (+ `joint.py`, `q8~q11/lib*.py`) |
| Ablation ① 양방향 IPE / ② h₄만 / ③ 단일 softmax | `lib20.py` arch `HPb` / `HPl` / `HPn` |
| 부록: 전체 이력 IPE, 층 배분 3-1·1-3, 파라미터 일치 TIGER | `q24/ext/mod_hpg.py`, `q24/ext/hplayers_impl.py`, `lib20.py` arch `Aw` |
| 기준선 SASRec / SST / HCTM / LETTER | `q24/sas24.py`, `q24/ext/sst/`, `q24/ext/mod_hctm.py`, `q24/ext/letter/` + `q24/letter/` |
| 200k 고정 규약·test 관문·대기열 | `q24/mkF200.py`, `mktestF2.py`, `paper/p_queue_*.py`, `sched24.py` |
| 분석: 관계 구간 / 빈도 / attention / 부록 표 | `q24/motiv/data_split_perf.py`, `paper/f2_sparse_target.py`, `attn/`, `paper/f2_layers.py`·`f2_hpg.py` |
| SID 생성과 T5 모델 정의 | `src/genrec_repro/genrec/`, `configs/v7/`, `work/*/5_recommender/*/spec.json` |

## 실행 예 (원본 위치에서)

```bash
cd /data2/home/hklee/ETC/prefix_bridge
# 학습: HGR, Toys, 시드 42, 200k step 고정 (Beauty는 RUNS_SFX=_noshuf)
FAST=1 PATIENCE=0 WINDOW=200000 MAXSTEPS=200000 DS=ToysRaw2014 RUNS_SFX=_noshuf7 \
  python obsgap/tune7.py sasprop/joint/q20/t20.py dsHPF2 42 --arch HP
# 검증 평가 (test는 mktestF2.py가 만든 관문 명령으로만 실행)
DS=ToysRaw2014 RUNS_SFX=_noshuf7 SEED=42 ARCH=HP RUN=dsHPF2 MODEL=HP PROTO=F2 CKPT=best.pt SPLIT=vjudge BEAM24=20 TF=0 \
  python obsgap/tune7.py sasprop/joint/q24/eval24.py
```

`tools/build_archive.py`는 사본과 `MANIFEST.tsv`를, `tools/make_results.py`는 `RESULTS.md`를 다시 만든다.
