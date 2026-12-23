# ETEGRec(공식 코드, 우리 데이터·분할·평가 규약) 학습·평가 준비 명세

- 작성 2026-12-11, 구현 에이전트. 근거: `q24/ext/IMPL_BRIEF.md`, 본보기 `q24/ext/letter/SPEC.md`·`q24/ext/hctm/SPEC.md`.
- 대상: "Generative Recommender with End-to-End Learnable Item Tokenization"(SIGIR 2025, arXiv 2409.05546). 공식 코드 https://github.com/RUCAIBox/ETEGRec (README가 논문 DOI 10.1145/3726302.3729989를 명시) → `q24/ext/third_party/ETEGRec/`, 커밋 `945d000af19e47254e1310937ac32ea8222e2739`(2025-04-18, 커밋 1개).
- 주 학습·V-judge 전체 평가·test 평가는 하지 않았다. queue.json과 기존 파일은 고치지 않았다. 새 파일은 `q24/ext/etegrec/`, `q24/ext/third_party/ETEGRec/`에만 있다.
- 모든 설정은 결과를 보기 전에 고정했다(탐색 없음). 공식 코드는 수정하지 않고 경로로 불러온다(파일 sha256을 `official_sha256.json`과 매 실행 대조).

## 1. 방법 요지(논문 3절 + 공식 코드 확인)
- 구성: 상품 토크나이저(RQ-VAE: MLP encoder → 잔차 양자화 3수준×256 → MLP decoder) + 생성 추천기(T5 encoder–decoder). SID = RQ 코드 3개 + 같은 접두사 안 등장 순번(넷째 코드, TIGER 방식).
- 정렬 손실 2종으로 두 부품을 묶는다.
  - 열–상품 정렬 L_SIA(코드 `kl_loss`): 추천기 encoder 출력의 평균 pooling → 선형층(128→128) → 토크나이저 코드북에 넣어 얻은 수준별 코드 분포와, 정답 상품 임베딩의 수준별 코드 분포 사이의 대칭 KL.
  - 선호–의미 정렬 L_PSA(코드 `dec_cl_loss`): decoder 첫 자리 hidden → 선형층(128→입력 차원)과 정답 상품의 재구성 임베딩 사이의 양방향 InfoNCE(batch 내 음성, cos, τ 0.07).
- 교대 학습(주기 C 에폭): 주기의 첫 에폭은 토크나이저만(L_SQ + μ·L_SIA + λ·L_PSA, 추천기 고정) 학습하고 곧바로 전 상품 SID를 다시 계산한다. 나머지 에폭은 추천기만(L_REC + 정렬 손실, 토크나이저 고정) 학습한다. 수렴 뒤 토크나이저를 고정하고 추천기만 끝까지 학습한다(코드의 `finetune()`).
- 추천기 구조(코드): 수준별 코드 임베딩 표 4개(256×128)를 encoder 입력·decoder 입력·출력 사영에 함께 쓴다. 출력은 수준별 256 코드 softmax(전체 어휘 softmax가 아님). 사용자 token·EOS 없음.

### 공식 코드에서 직접 확인한 사항(논문과 다르거나 논문에 없는 것)
1. 토크나이저 입력: 논문·코드 모두 **SASRec에서 얻은 256차원 협업 임베딩**(`scientific_emb_256.npy`). 텍스트 임베딩이 아니다.
2. 계수 대응: 논문 4.4.3은 μ(SIA) = 3e-4, λ(PSA) = 1e-4가 최적이라 적었으나, `run.sh`·`config/scientific.yaml`은 `kl_loss`(SIA) = 1e-4, `dec_cl_loss`(PSA) = 3e-4다(두 값이 논문 본문과 뒤바뀜). 우리는 코드 값을 쓴다.
3. SIA의 코드 분포: 논문 식 (6)은 exp(−거리)지만 코드(`vq.py`의 `logit = d`)는 거리 d에 그대로 softmax를 건다(부호 반대). 양쪽 분포에 같은 규칙이 쓰인다. 수정하지 않았다.
4. 실행 단위: `run.sh`는 `accelerate` 4-GPU DDP(프로세스당 batch 512)로 띄운다. 5절 편차 5 참고.
5. 정렬 손실은 `warm_epoch` 10 이전에는 꺼져 있다. 토크나이저 에폭에서 추천 손실 가중치(`id_code_loss`)는 0이다.
6. 검증·시험 평가(`_test_epoch`): 비제약 빔 20(자체 구현 `my_beam_search`), 상위 10개, 생성 코드열과 정답 코드열 일치로 적중 판정, 이력 제외 없음.
7. 2단계: `train()`(최대 400 에폭, 2 에폭마다 검증, 15회 연속 미개선 시 종료) 뒤 `finetune()`(최고 체크포인트에서 추천기만, lr 5e-4 cosine, 최대 100 에폭, 매 에폭 검증, 10회 미개선 시 종료). `finetune()`은 최고 점수를 0으로 초기화하므로 최종 모형은 항상 finetune 단계의 최고다(공식 main.py의 "Test Results").
8. 사전 학습 RQ-VAE(`RQVAE/`)는 본 학습과 별개 스크립트다. 본 학습 설정이 가리키는 `256-512-256-128.rqvae.pth`가 사전 학습의 어느 체크포인트(best_loss / best_collision / 마지막)인지는 저장소에 없다. 사전 학습 시드는 코드 안에 2024로 고정, 본 학습 시드는 설정값 2020.
9. `finetune()`의 동결 검사 이름이 `module.semantic_embedding`(DDP 전용)이라 단일 프로세스에서는 입력 임베딩 표가 풀리고, 기울기 0 + AdamW weight decay로 값만 조금씩 줄어든다. 이 단계에서 색인은 시작 때 한 번 계산해 고정하고 정렬 손실 가중치가 0이라 색인·손실·점수에는 영향이 없다(smoke에서 확인: 1 에폭 뒤 표 norm 비 0.995, 색인 해시 동일).
10. 저장소에 없는 것: 데이터 전처리 코드(Google Drive 자료로 대체), Beauty·Toys·Sports 설정(공개 설정은 scientific 하나), 데이터셋별 탐색 결과(논문은 lr·C·μ·λ를 데이터셋별로 탐색했다고만 적음), 요구 패키지 판본(torch 2.4.0 외 미기재).

## 2. 공식 설정(`config/scientific.yaml` + `run.sh` + `RQVAE/run_pretrain.sh`)

| 구분 | 항목 | 공식값 |
|---|---|---|
| 토크나이저 | RQ-VAE | encoder/decoder MLP [in, 512, 256, 128], 코드북 3×256, e_dim 128, β 0.25, L2 거리, 손실 MSE |
| 사전 학습 | `RQVAE/main.py` | AdamW lr 1e-3, wd 1e-4, batch 1024, 10,000 에폭, linear 스케줄(warmup 50 에폭), k-means 초기화, Sinkhorn 없음, 시드 2024, 50 에폭마다 충돌률 평가 |
| 추천기 | T5 | encoder 6층 + decoder 6층, d 128, d_ff 512, 4헤드×64, dropout 0.1, ReLU |
| 본 학습 | 최적화 | AdamW wd 0.05, lr 추천기 5e-3 / 토크나이저 1e-4, cosine, warmup 8,000 step(토크나이저는 ÷주기), batch 512(프로세스당), 기울기 norm 1 자르기 |
| | 교대 | 주기 2 에폭(토크나이저 1 + 추천기 1), 정렬 warm 10 에폭, 최대 400 에폭, 2 에폭마다 검증, 조기 종료 15회 |
| | 손실 가중치 | 토크나이저: vq 1, code 0, kl 1e-4, dec_cl 3e-4 / 추천기: code 1, kl 1e-4, dec_cl 3e-4, τ 0.07, cos |
| | finetune | 추천기만, lr 5e-4 cosine(warmup 0), 최대 100 에폭, 조기 종료 10회 |
| 데이터 | | Amazon 2023(Instrument·Scientific·Game), 5-core, leave-one-out, 최대 이력 50, 4-GPU DDP, 시드 2020 |
| 평가 | | 비제약 빔 20, Recall/NDCG@{5,10}, 검증 선택 = ndcg@10 |

실행 때 세 파일을 다시 읽어 `etg_lib.OFFICIAL_CFG`·`OFFICIAL_RUNSH`·`OFFICIAL_PRETRAIN`과 대조한다(다르면 중단).

## 3. 실행 경로(파일)

| 파일 | 역할 |
|---|---|
| `etg_lib.py` | 공식 파일 sha256 대조, 없는 패키지 대역, 공식 설정 읽기·대조, fw/common 분할 → 공식 Dataset 입력, 누수 assert, 모형 무관 트라이 빔·사례 파일 열 |
| `pretrain_rqvae.py` | 공식 `RQVAE/main.py`를 runpy로 그대로 실행(인자 = run_pretrain.sh). 데이터셋당 1회, flock, `pretrain/<DS>/rqvae_best_collision.pth` + `_DONE.json`(수준별 사용 코드 수 포함) |
| `run_etegrec.py` | 공식 `Trainer.train()` → `Trainer.finetune()`. 저장 시점마다 색인 해시·검증 점수를 `history.jsonl`에, 최종본을 `best.pt`·`best.pt.rqvae`·`best.code.json`·`_DONE.json`에 기록 |
| `eval_etegrec.py` | 평가 규약 E20(트라이 제약 빔 20, 이력 전체 제외) → `q24/cases/<DS>/<split>/ETEGRec__official__etegrec_g<seed>__b20.{npz,json}`(eval24와 같은 열) |
| `chk_data.py`, `chk_eval.py` | 점검(7절) |
| `mkq_etegrec.py` | 대기열 초안 생성(9절) |

- 실행은 모두 `obsgap/tune7.py` 경유(동률 셔플 끔; `python -I`). 공식 모듈은 `sys.path`에 잠깐 넣어 import하고 파일 경로를 assert한다.
- 데이터 변환 파일은 만들지 않는다. 공식 `load_split_data`(jsonl) 대신 fw/common 예시에서 공식 `SequentialSplitDataset` 입력(상품 번호 +1 열)을 메모리에서 만든다. 공식 `Collator`·Dataset·Trainer는 그대로 쓴다. 학습 프로세스는 V-judge·test 사례를 만들자마자 버린다.
- 평가 시점 색인 고정: 공식 `safe_save`가 체크포인트와 같이 쓰는 `<epoch>.code.json`을 최종본으로 복사하고 내용 해시(`code_sha`)를 `_DONE.json`에 넣는다. 평가기는 (가) 파일 해시 = `_DONE`, (나) 저장된 토크나이저 + 원 입력 임베딩으로 다시 계산한 색인 = 파일, (다) 색인이 1:1(넷째 코드로 중복 없음)임을 assert하고, test 명령에는 `EXPECT_CKPT_SHA`·`EXPECT_CODE_SHA`를 건다.

## 4. 우리 설정(공식과 같은 것은 생략)

| 항목 | 값 |
|---|---|
| 데이터·분할 | genrec_repro *Raw2014, fw/common: 학습 = s[:-2] 연속 예시(이력 최근 20), 검증 선택 = V-sel, 평가 = V-judge / test |
| 토크나이저 입력 | 기준 TIGER 토크나이저와 같은 sentence-T5 임베딩(`fw/common.emb_path()`, N×768, 정규화 없이 그대로) |
| 사전 학습 | 공식 인자 그대로, 데이터셋당 1회(시드 2024 고정), 선택 = `best_collision_model.pth` |
| 본 학습 시드 | 42·43·44(공식 `init_seed`) |
| 체크포인트 선택 | 공식 절차(V-sel에서 공식 `_test_epoch`의 ndcg@10). 최종 = finetune 단계 최고 |
| 평가 | 트라이 제약 빔 20, 점수 = 수준별 256 코드 log softmax 합, 이력 전체 제외, 사례 파일 저장 |

## 5. 공식 설정과의 편차
1. **데이터·분할**: Amazon 2014 Beauty·Toys·Sports(우리 전처리), 검증은 사용자 절반(V-sel)만 선택에 쓴다. 공식 자료는 Amazon 2023 세 범주.
2. **입력 임베딩**: SASRec 협업 임베딩 256차원 → sentence-T5 768차원(지시 사항). 이에 따라 RQ-VAE encoder가 [768, 512, 256, 128], 추천기 쪽 `dec_adapter`가 128→768이 된다(구조 인자는 그대로, 입력 차원만 따라감). 정렬 손실의 "상품 쪽" 신호가 협업 임베딩에서 텍스트 임베딩으로 바뀌는 것이므로 방법의 전제에 닿는 편차다(10절 결정 1).
3. **최대 이력 50 → 20**(우리 공통 규약). 모형의 `max_length` 210은 그대로 둔다(잘림 없음).
4. **평가 규약**: 공식(비제약 빔 20, 코드열 일치, 이력 미제외) → 우리 E20. 점수의 softmax 범위는 ETEGRec 출력층 그대로 256 코드다(기준 TIGER는 전체 어휘 3,026). 트라이 밖 코드는 버리고 재정규화하지 않는 점은 같다.
5. **단일 GPU**: 공식 `run.sh`는 4-GPU DDP(갱신당 실효 batch 2,048, 에폭당 갱신 수 1/4, 스케줄은 에폭 기준으로 같음)다. 우리는 프로세스 1개·batch 512(설정 파일 값)로 돌린다. 갱신당 batch가 1/4, 에폭당 갱신 수가 4배다. batch 내 음성 수(512)는 같다. 논문 수치가 어느 쪽에서 나왔는지는 확인할 수 없다(10절 결정 2).
6. **패키지 대역**: mvsid 환경에 `accelerate`·`colorama`·`faiss`가 없다. 설치하지 않고 `etg_lib.install_shims`가 단일 프로세스 동작(prepare = 장치 이동, backward, 기울기 자르기, 저장)만 옮긴 대역을 공식 모듈 import 동안만 넣는다. `faiss`는 공식 코드에서 쓰이지 않는 함수에서만 참조된다. 실제 accelerate의 단일 프로세스 경로와 값이 같다고 보지만 실제 패키지와 대조하지는 못했다(미확인).
7. **판본 차이**: torch 2.6.0·transformers 5.16.1·numpy 2.4.6(공식 torch 2.4.0, 나머지 미기재). (가) transformers 5에 없는 `_supports_cache_class` 속성을 T5 객체에 False로 붙인다(공식 Model이 복사만 함). (나) numpy 2에서 없어진 `np.asfarray`를 같은 뜻의 별칭으로 넣는다(공식 metrics.py). 둘 다 값에 영향이 없다.
8. **사전 학습본 선택**(해석): 최저 충돌률 체크포인트. 저장소에 근거가 없어 고정한 해석이다(1절 8번). 사전 학습 시드는 공식 코드가 2024로 고정하므로 세 시드가 같은 사전 학습본에서 출발한다(LETTER·TIGER의 토크나이저 1개 관례와 같음). 단, 교대 학습에서 토크나이저가 시드마다 달라지므로 시드 변동에는 토크나이저 변동이 포함된다.
9. **시험 분할 미사용·기록 추가**: 공식 main.py의 `trainer.test()` 두 번을 부르지 않는다. `Q24Trainer`는 공식 Trainer를 상속해 저장 때 기록을 남기고 같은 단계의 이전 최고 파일을 지우며, 단계별 저장 폴더(joint/, finetune/)를 나눈다(공식은 같은 폴더에 에폭 번호로 저장해 finetune이 앞 단계 파일을 덮어쓸 수 있음). 학습·선택 로직은 그대로다.
10. **실행 설정**: DataLoader worker 8 → 0, 사전 학습 worker 2 → 0, 진행 막대 끔(배치 순서·값에 영향 없음). 공식 `convert_config_dict`(문자열 eval)는 부르지 않는다(yaml이 이미 형을 정함).
11. **하이퍼파라미터**: 공개된 유일한 설정(scientific)을 세 데이터셋에 그대로 쓴다. 논문은 lr(추천기 {5e-3, 3e-3, 1e-3}, 토크나이저 {5e-4, 1e-4, 5e-5}), 주기 {2, 4}, μ·λ를 데이터셋별로 탐색했다. 우리는 탐색하지 않는다(10절 결정 3).
12. **골격 크기**: 공식 값(6+6층, d_ff 512, 4헤드)을 유지한다. 기준 TIGER(4+4층, d_ff 1024, 6헤드)와 맞추지 않았다. 학습 매개변수: 추천기 4,183,296(T5 3,936,640 + 코드 임베딩 131,072 + 사영 115,584) + 토크나이저 1,214,848. 기준 TIGER 4,846,976.

## 6. 누수·일관성 assert 목록
- `etg_lib.load_data`: 동률 셔플 꺼짐(inter = 원 파일), 상호작용 파일 sha256 = `q24/expected_hashes.jsonl`, 상품 번호 0..N−1.
- `etg_lib.assert_train_only`(학습 시작 때마다): 학습 예시 = 사용자별 s[:-2] 연속 접두사(이력 최근 20)를 원 상호작용에서 독립적으로 다시 만든 것과 완전 일치, 개수 = Σ max(len(s) − 3, 0).
- `etg_lib.assert_eval_cases`: V 정답 = s[-2]·이력 = s[:-2] 최근 20, test 정답 = s[-1]·이력 = s[:-1] 최근 20.
- `run_etegrec.py`: V-judge·test 사례 즉시 삭제, `Trainer.test_data is None`, 프로세스 1개·누적 1 assert, 사전 학습본의 데이터셋·임베딩 sha256·파일 sha256 대조, 주 실행에 smoke 사전 학습본·설정 덮어쓰기 금지, RQ-VAE 키·크기 엄격 대조(공식 `safe_load`는 strict=False), finetune 전후 색인 해시 동일, 색인 1:1.
- 사전 학습 부품: 협업 임베딩 등 상호작용에서 만드는 사전 학습 부품은 **없다**. RQ-VAE 사전 학습은 전 상품의 텍스트 임베딩만 쓴다(기준 TIGER 토크나이저와 같은 범위). 상호작용이 토크나이저에 들어가는 경로는 교대 학습의 정렬 손실뿐이고 그 입력은 위 학습 예시다.
- `eval_etegrec.py`: 체크포인트·색인·토크나이저 sha256 = `_DONE`, 재계산 색인 = 저장 색인, run 설정 = 현재 고정 설정, 추천기·토크나이저 strict 로드, test는 `ALLOW_TEST=1`일 때만, smoke run·부분 표본 출력은 `q24/cases` 밖으로만, `EXPECT_CKPT_SHA`·`EXPECT_CODE_SHA`·`EXPECT_EID`.
- `chk_data.py`: 모든 사용자의 s[-2:]를 무작위 상품으로 바꿔도 학습 입력 해시 동일, s 전체를 학습 구간으로 주면 달라짐.

## 7. 점검 결과

| 점검 | 내용 | 결과 |
|---|---|---|
| 데이터 변환 `chk_data_{Toys,Beauty,Sports}.log`(CPU) | 사례 수·사용자 순서 = fw/common.splits, V-sel/V-judge 분할, 공식 Dataset·Collator 입력 내용, 평가기 입력 = 공식 trainer 입력, 누수 민감도 2종 | 세 데이터셋 PASS([OK] 12개씩). 학습/V-sel/V-judge/test: Toys 109,361/9,728/9,684/19,412, Beauty 131,413/11,165/11,198/22,363, Sports 189,543/17,802/17,796/35,598 |
| 평가 규약 양성 대조 (A) `chk_eval_Toys.log`(CPU) | 같은 트라이 빔·목록·사례 열 코드에 **표준 TIGER 체크포인트**(Toys std_g42)를 물려 eval24가 저장한 사례 파일(앞 320)과 대조 | 추천 목록·순위·생존·유효 빔 수·이력 제외 수·부가 열 11종 완전 일치, 점수 최대 차 1.4e-5 |
| 평가기 (B) 같은 로그 | ETEGRec smoke 체크포인트: stepper 단계별 log 확률 = 공식 forward 교사 강제(차 1.7e-6), 점수 정규화 = 공식 code_loss의 softmax, 빔 점수 = 전 상품 전수 채점 점수(6사례×11,924상품, 차 2.9e-6), 이력 제외·정답-이력 처리, 색인 고정(재계산 = 저장 = _DONE) | PASS. 참고: 공식 비제약 빔 출력 320개 중 64개가 색인에 없는 코드열(트라이 제약에서는 0) |
| 방어 assert 음성 시험 `chk_guards.log`(CPU) | test 무허가, smoke 출력을 q24/cases로, 색인 해시 기대값 불일치, 주 실행에 smoke 사전 학습본, 주 실행 설정 덮어쓰기 | 5종 모두 기대 메시지로 실패 |
| smoke: 사전 학습 `smoke/chk_pretrain_smoke_Toys.log`(GPU 1, 100 에폭) | 공식 RQVAE/main.py 종단, 산출 형식 | 통과. 0.15초/에폭. 충돌률 0.196 |
| smoke: 본 학습 `smoke/chk_train_smoke_Toys_g42.log`(GPU 1) | Toys 시드 42, 교대 4 에폭(warm 2, warmup 100 step으로 축소) + finetune 1 에폭 = 추천기 642 step + 토크나이저 428 step, V-sel 앞 2,048 | 끝까지 실행(`_DONE.json`, 색인 고정 assert 통과). 손실 유한(code_loss 5.58 → 3.02). 2분 40초 |
| smoke: 평가 `smoke/chk_eval_smoke_Toys_g42.log`(GPU 1) | V-judge 앞 256, 사례 파일 → `smoke_cases/` | 통과(1초, GPU 1.6GB). smoke 모형의 수치는 해석하지 않는다 |

### 미확인·주의
1. **수준 1 코드북 쏠림(중요)**: sentence-T5 입력으로 공식 사전 학습을 100 에폭 돌린 시점에 수준 1에서 256개 중 **12개만** 쓰인다(수준 2·3은 217·250, 최다 코드 점유 15%; GPU·CPU 두 실행 모두 12). 공식 RQ-VAE에는 죽은 코드 재설정·Sinkhorn이 없다. 10,000 에폭에서 회복되는지는 확인하지 못했다(전체 사전 학습은 주 학습이라 실행하지 않음). 교대 학습 2주기에서도 12개 그대로였다. 회복되지 않으면 ETEGRec은 첫 코드 분기 12개로 학습된다. `pretrain_rqvae.py`가 `_DONE.json`에 `used_codes`를 남기므로 사전 학습만 먼저 돌려 볼 수 있다(9절). 이 값을 보고 설정을 바꾸는 것은 편차 추가이므로 사용자 결정 사항이다.
2. smoke GPU 메모리: 본 학습 최대 할당 **4.6GB**(batch 512, 80 token, 6+6층)로 smoke 제한 3GB를 넘었다. 첫 시도에서는 검증 batch를 256으로 올린 탓에 12GB까지 올라가 중단하고 공식값 32로 되돌렸다(해당 덮어쓰기 삭제). GPU 1 사용 시간은 합쳐 약 8분.
3. 사전 학습은 실행마다 결과가 조금 다르다(같은 인자의 두 GPU 실행에서 100 에폭 충돌률 0.177 / 0.196). 공식 코드의 비결정 요소(k-means 다중 스레드, GPU 연산)로 보이며 고치지 않았다. 그래서 사전 학습본 sha256을 `_DONE.json`에 고정하고 모든 실행이 대조한다.
4. accelerate 대역이 실제 패키지의 단일 프로세스 경로와 같은지는 코드 대조만 했다(5절 6번).
5. Beauty·Sports는 데이터 점검만 했고 smoke 학습은 Toys만 했다.
6. 공식 수치 재현(Amazon 2023 자료로 논문 표 재현)은 하지 않았다.

## 8. 예상 학습 시간·GPU 메모리(Toys smoke 실측에서 환산; GPU 1이 다른 작업과 공유되던 상태)
- 사전 학습: Toys·Beauty 약 25~30분, Sports 약 40분, 데이터셋당 1회, 1GB 미만.
- 본 학습(Toys 실측): 토크나이저 에폭 15초, 추천기 에폭 32초(214 step), V-sel 검증(batch 32) 전체 약 36초(2,048사례 7.5초에서 환산).
  - 교대 단계 상한 400 에폭 ≈ 4.6시간, finetune 상한 100 에폭 ≈ 1.9시간 → Toys 상한 약 6.5시간. Beauty ×1.2(약 8시간), Sports ×1.75(약 11.5시간). 조기 종료 시점은 알 수 없다(warmup 8,000 step이 Toys 37 에폭에 해당).
  - 9런 상한 합계 약 78 GPU-시간. 최대 할당 4.6GB(예약 포함 6GB 안팎 예상) → 초안의 w = 7.0.
- V-judge 평가: 1분 미만, 2GB 미만. test 평가도 같은 규모(w = 3.0).

## 9. 대기열 명령 초안(실행·queue.json 수정은 하지 않음)
- 생성: `python -I q24/ext/etegrec/mkq_etegrec.py [--tier 1] [--w 7.0]`. 작업 디렉터리 `/data2/home/hklee/ETC/prefix_bridge`.
- **학습 + V-judge 평가 9줄**: `q24/ext/etegrec/queue_draft_etegrec.json`(이름 `etegrec_<Toys|Beauty|Sports>_g<42|43|44>`, tier 1, w 7.0). 한 작업 = 사전 학습(이미 있으면 즉시 통과, flock) → 본 학습 → `_DONE.json` 확인 → V-judge 평가. Toys 시드 42:
```
{"name": "etegrec_Toys_g42", "w": 7.0, "tier": 1, "cmd": "DS=ToysRaw2014 RUNS_SFX=_noshuf7 /home/hklee/miniconda3/envs/mvsid/bin/python -I obsgap/tune7.py sasprop/joint/q24/ext/etegrec/pretrain_rqvae.py > sasprop/joint/q24/logs/pretrain_etegrec_Toys_g42.log 2>&1 && DS=ToysRaw2014 RUNS_SFX=_noshuf7 SEED=42 /home/hklee/miniconda3/envs/mvsid/bin/python -I obsgap/tune7.py sasprop/joint/q24/ext/etegrec/run_etegrec.py > sasprop/joint/q24/logs/train_etegrec_Toys_g42.log 2>&1 && [ -f sasprop/joint/q24/ext/etegrec/runs/ToysRaw2014/etegrec_g42/_DONE.json ] && DS=ToysRaw2014 RUNS_SFX=_noshuf7 SEED=42 RUN=etegrec MODEL=ETEGRec PROTO=official SPLIT=vjudge BEAM24=20 /home/hklee/miniconda3/envs/mvsid/bin/python -I obsgap/tune7.py sasprop/joint/q24/ext/etegrec/eval_etegrec.py > sasprop/joint/q24/logs/eval_vjudge_b20_official_etegrec_Toys_g42.log 2>&1"}
```
  Beauty는 `DS=BeautyRaw2014 RUNS_SFX=_noshuf`, Sports는 `DS=SportsRaw2014 RUNS_SFX=_noshuf7`(RUNS_SFX는 fw/common이 기존 폴더만 참조하게 하려는 값이며 ETEGRec 출력 위치와 무관하다. 출력은 `q24/ext/etegrec/{pretrain,runs}/`).
- **(선택) 사전 학습만 3줄**: `queue_draft_etegrec_pretrain.json`(`etegrec_pretrain_<D>`, w 2.0). 7절 주의 1을 먼저 확인하려 할 때 쓴다.
- **test 평가 9줄(관문 통과 뒤, 따로 구분)**: `queue_draft_etegrec_test.json`(`test_b20_official_ETEGRec_<D>_g<seed>`, w 3.0). `EXPECT_CKPT_SHA`·`EXPECT_CODE_SHA`는 지금 자리표시(`<CKPT_SHA_..>`, `<CODE_SHA_..>`)이며 학습이 끝난 뒤 `mkq_etegrec.py`를 다시 돌리면 `_DONE.json` 값으로 채워진다. `EXPECT_EID`는 `q24/test_manifest.jsonl`의 값(Toys 76f9dbe44de2af74, Beauty 414fd986475ee8d0, Sports dcf797410b8d28cb)이다. Toys 시드 42:
```
{"name": "test_b20_official_ETEGRec_Toys_g42", "w": 3.0, "tier": 1, "cmd": "DS=ToysRaw2014 RUNS_SFX=_noshuf7 SEED=42 RUN=etegrec MODEL=ETEGRec PROTO=official SPLIT=test ALLOW_TEST=1 BEAM24=20 EXPECT_CKPT_SHA=<CKPT_SHA_Toys_g42> EXPECT_CODE_SHA=<CODE_SHA_Toys_g42> EXPECT_EID=76f9dbe44de2af74 /home/hklee/miniconda3/envs/mvsid/bin/python -I obsgap/tune7.py sasprop/joint/q24/ext/etegrec/eval_etegrec.py > sasprop/joint/q24/logs/eval_test_b20_official_etegrec_Toys_g42.log 2>&1"}
```
- 사례 파일 이름의 규약 표지는 `official`(공식 학습 절차)이다. 주 규약 L로 학습한 것이 아니므로 L 표지를 쓰지 않았다. `run_manifest.jsonl` 등록은 조정자가 한다.
- 중단된 실행은 처음부터 다시 돈다(이어받기 없음). `_DONE.json`이 있으면 바로 끝난다.

## 10. 사용자 결정이 필요한 사항
1. **토크나이저 입력**: 지시대로 sentence-T5를 썼다. 공식 방법은 SASRec 협업 임베딩(256차원)이며 정렬 손실이 "협업 임베딩의 코드 분포"에 맞추는 구조다. 공식 입력으로 가려면 s[:-2]만으로 학습한 256차원 SASRec 임베딩이 필요하다(준비하지 않음). 7절 주의 1(수준 1 코드 12개)도 이 선택과 얽혀 있을 수 있다.
2. **단일 GPU batch 512 대 공식 4-GPU DDP(실효 2,048)**: 현재는 설정 파일 값 그대로 단일 프로세스다. DDP 실효 조건을 흉내 내려면 별도 구현이 필요하다(하지 않음).
3. **하이퍼파라미터**: scientific 설정 하나를 세 데이터셋에 고정(논문은 데이터셋별 탐색). 기준선에 불리할 수 있는 선택이다.
4. **이력 길이 20**(공식 50), **골격 크기 공식값 유지**(기준 TIGER와 불일치), **점수 softmax 범위 256 코드**(모형 고유).
5. **최종 체크포인트 = finetune 단계 최고**, 선택 지표 = 공식 비제약 빔 ndcg@10(V-sel). 우리 `rank_eval`과 성격은 같지만(비제약·이력 미제외) 구현은 공식 것이다.
6. **사전 학습본 = 최저 충돌률, 데이터셋당 1개(시드 2024)**: 저장소에 근거가 없는 해석이다.
7. **패키지**: 대역으로 처리했다. 실제 `accelerate`로 돌리려면 별도 venv(torch 2.4.0, accelerate, colorama, faiss-cpu; transformers 판본은 README에 없고 model.py 주석이 v4.39.3을 가리킴)를 만드는 방법이 있다. mvsid 환경에는 설치하지 않았다.

## 11. 파일과 sha256 앞 16자리(작성 시점)
- `etg_lib.py` 65d3854c3baf65bf, `run_etegrec.py` 6403ef2cd4a417be, `eval_etegrec.py` b334a5b284d74003, `pretrain_rqvae.py` 6ceda0c65917b0ee, `chk_data.py` cd0725a6db3bdcae, `chk_eval.py` 751d452f9eacbbfa, `mkq_etegrec.py`, `official_sha256.json`(공식 파일 21개 sha256).
- 의존(수정 없음): `q24/eval24.py` 9483193fcbe84e4d(규약 참조만, import하지 않음), `fw/common.py` 1fbfc952b5a73795, `obsgap/tune7.py` 6810639e9bf300fa.
- 로그: `chk_data_*.log`, `chk_eval_Toys.log`, `chk_guards.log`, `smoke/chk_*.log`. smoke 산출물: `smoke/`(약 290MB; `chk_eval.py`가 `smoke/runs`를 읽는다), `smoke_cases/`.
- 논문 원문: arXiv HTML 판(2409.05546)을 내려받아 3절·4.1절·4.4.3절을 읽었다.
