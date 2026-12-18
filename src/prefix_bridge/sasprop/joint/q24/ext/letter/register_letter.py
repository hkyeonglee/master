"""q24 LETTER 색인 등록(register_letter.py). 토크나이저(q24/letter/, genrec_repro 단계 3-4)가 끝난 뒤 데이터셋마다 한 번 실행한다. 모형 결과는 보지 않는다.
- 색인 경로: --index를 주지 않으면 genrec_repro/work/<DS>/4_index/*/<DS>.index.q24_letter4.json 중 정확히 하나를 찾는다(여러 개면 중단).
- 형식 점검: 4단계 토큰(<a_><b_><c_><d_>), 코드 0~255, 상품 번호 집합 = 기준 TIGER 색인(expected_hashes.jsonl)의 상품 번호 집합(0..N-1).
- 기록: sha256, 단계별 사용 코드 수, 단계별 고유 접두사 수, 잔존 중복 SID(묶음 수·상품 수·최대 크기·묶음 목록),
  정답이 중복 SID에 걸린 사례 수(V-sel·V-judge·test; 데이터 분할 통계일 뿐 모형 평가 아님), 학습 예시 중 정답이 중복 SID인 수.
- 출력: letter_index_registry.jsonl(정식) 또는 --dev이면 letter_index_registry_dev.jsonl(개발용, 결과 비교 금지). 같은 데이터셋이 이미 있으면 sha256이 같을 때만 통과(덮어쓰기 금지).
사용법: python q24/ext/letter/register_letter.py --ds ToysRaw2014 [--index <path>] [--dev]"""
import argparse, glob, hashlib, json, os, sys, time
from collections import Counter
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import lib_letter as LL
GR = "/data2/home/hklee/ETC/genrec_repro"; R_ = "/data2/home/hklee/ETC/prefix_bridge/sasprop/joint"; LD = f"{R_}/q24/ext/letter"
ap = argparse.ArgumentParser(); ap.add_argument("--ds", required=True); ap.add_argument("--index"); ap.add_argument("--dev", action="store_true"); a = ap.parse_args()
idx = a.index
if not idx:
    c = sorted(glob.glob(f"{GR}/work/{a.ds}/4_index/*/{a.ds}.index.q24_letter4.json")); assert len(c) == 1, ("색인 후보가 하나가 아님", c); idx = c[0]
idx = os.path.realpath(idx); raw = json.load(open(idx)); sha = LL.sha256_file(idx)
EH = {r["ds"]: r for r in map(json.loads, open(f"{R_}/q24/expected_hashes.jsonl"))}[a.ds]
tig = json.load(open(EH["index"])); assert LL.sha256_file(EH["index"]) == EH["sha256"]
assert set(raw) == set(tig) and set(map(int, raw)) == set(range(len(raw))), "상품 번호 집합이 기준 TIGER 색인과 다름"
codes = {}
for k, toks in raw.items():
    assert len(toks) == 4, (k, toks)
    cs = []
    for l, t in enumerate(toks):
        assert t.startswith(f"<{'abcd'[l]}_") and t.endswith(">"), (k, t); c_ = int(t[3:-1]); assert 0 <= c_ < 256, (k, t); cs.append(c_)
    codes[int(k)] = tuple(cs)
N = len(codes); cnt = Counter(codes.values()); grp = {}
for v in range(N): grp.setdefault(codes[v], []).append(v)
GROUPS = {vs[0]: vs for vs in grp.values() if len(vs) > 1}
inter = json.load(open(EH["inter"])); assert LL.sha256_file(EH["inter"]) == EH["inter_sha256"]
isj = lambda u: hashlib.sha1(str(u).encode()).digest()[0] % 2 == 1
dupset = {v for vs in GROUPS.values() for v in vs}
vsel = [s[-2] for u, s in inter.items() if len(s[:-2]) > 0 and not isj(u)]; vjd = [s[-2] for u, s in inter.items() if len(s[:-2]) > 0 and isj(u)]; tst = [s[-1] for u, s in inter.items() if len(s[:-1]) > 0]
trn = [s[:-2][t] for s in inter.values() for t in range(1, len(s[:-2]))]
rep = {"ds": a.ds, "index": idx, "sha256": sha, "dev": a.dev, "n_items": N, "levels": 4,
       "codes_used_per_level": [len({c[l] for c in codes.values()}) for l in range(4)], "unique_prefixes_per_level": [len({c[:l + 1] for c in codes.values()}) for l in range(4)],
       "n_dup_groups": len(GROUPS), "n_dup_items": len(dupset), "max_group_size": max([len(v) for v in GROUPS.values()] or [1]), "groups": {str(r): vs for r, vs in sorted(GROUPS.items())},
       "n_vsel": len(vsel), "n_vsel_target_dup": sum(t in dupset for t in vsel), "n_vjudge": len(vjd), "n_vjudge_target_dup": sum(t in dupset for t in vjd),
       "n_test": len(tst), "n_test_target_dup": sum(t in dupset for t in tst), "n_train_examples": len(trn), "n_train_target_dup": sum(t in dupset for t in trn),
       "tiger_index": EH["index"], "tiger_index_sha256": EH["sha256"], "registered_at": time.strftime("%Y-%m-%d %H:%M:%S")}
rp = os.path.join(os.path.dirname(idx), "index_report.json")
if os.path.exists(rp): rep["index_report"] = rp; rep["index_report_sha256"] = LL.sha256_file(rp)
out = f"{LD}/letter_index_registry{'_dev' if a.dev else ''}.jsonl"; old = LL.load_registry(out, a.ds)
if old is not None:
    assert old["sha256"] == sha and os.path.realpath(old["index"]) == idx, ("이미 다른 색인이 등록됨(덮어쓰기 금지)", old["index"], old["sha256"]); print("이미 등록됨(같은 sha256)")
else:
    with open(out, "a") as f: f.write(json.dumps(rep, ensure_ascii=False) + "\n")
print(json.dumps({k: v for k, v in rep.items() if k != "groups"}, ensure_ascii=False, indent=1))
