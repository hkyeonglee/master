"""SST 전처리(IST + BCA), train-only 재구성. 반드시 `python -I build_sst.py --ds <DS> --out <dir>`로 실행한다.
- 입력: q24/expected_hashes.jsonl의 기준 TIGER SID 인덱스와 inter.json(원 파일 순서 = noshuf). 두 파일 sha256을 assert한다.
- IST: 상품 가중치 = 사용자별 s[:-2] 안 출현 횟수(공식 train_data.json 가중치는 검증·시험 상호작용 포함이라 쓰지 않음).
  병합은 공식 `train_iterative_pair_merge_patterns`·`encode_index_with_merge_rules`(third_party/SST, 수정 없음)를 경로로 불러 그대로 쓴다.
- BCA: 공식 `load_inter_pid_sequences`(items[:-2])·`build_prefix_sequences_from_pid_sequences`·`count_prefix_pairs`·`score_prefix_pairs`·
  `build_sequence_replay_pools_from_pid_sequences`·`build_sequence_replay_augmented_rows`를 그대로 호출한다(이력 = 가변 길이 색인, 목표 = 고정 SID).
- 누수 assert: IST 가중치 합 = s[:-2] 상호작용 수, BCA 창 쌍 총수 = s[:-2]에서 계산한 값, 증강 예마다 이력·목표가 같은 사용자 s[:-2]의 연속 구간.
출력 <out>/sst_art.json(학습·평가가 읽는 유일한 산출물), <out>/ist_stats.json(병합 통계), <out>/bca_meta.json, <out>/src/(공식 함수 입력용 기호 링크)."""
import argparse, hashlib, importlib.util, json, os, re, sys
from collections import Counter
from pathlib import Path

Q24 = "/data2/home/hklee/ETC/prefix_bridge/sasprop/joint/q24"
SST = f"{Q24}/ext/third_party/SST"
OFF, CB, NBASE = 2, 256, 2 + 256 * 4 + 2000   # tiger_orig_lib: PAD 0, EOS 1, OFF 2, 코드 4자리 × 256, 사용자 token 2000 → 기준 어휘 3026
BASE_RE = re.compile(r"^<([a-d])_(\d+)>$")


def sha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()


def load_official(name):
    sp = importlib.util.spec_from_file_location(f"sst_{name}", f"{SST}/tools/{name}.py"); md = importlib.util.module_from_spec(sp); sp.loader.exec_module(md); return md


ap = argparse.ArgumentParser()
ap.add_argument("--ds", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--ist-strategy", default="bpe"); ap.add_argument("--ist-k", type=int, default=128); ap.add_argument("--ist-f", type=float, default=20.0); ap.add_argument("--ist-s", type=int, default=10)
ap.add_argument("--bca-p", type=int, default=2); ap.add_argument("--bca-w", type=int, default=3); ap.add_argument("--bca-k", type=int, default=256); ap.add_argument("--bca-c", type=int, default=10)
ap.add_argument("--bca-m", type=int, default=50); ap.add_argument("--bca-h", type=int, default=3); ap.add_argument("--bca-seed", type=int, default=42)
a = ap.parse_args()
assert sys.flags.isolated, "python -I로 실행할 것(외부 코드 import 규칙)"
IV = load_official("build_varlen_sid_index"); BA = load_official("build_prefix_pair_augmentation")
EH = {r["ds"]: r for r in map(json.loads, open(f"{Q24}/expected_hashes.jsonl"))}[a.ds]
assert sha(EH["index"]) == EH["sha256"], "인덱스 sha256 불일치"; assert sha(EH["inter"]) == EH["inter_sha256"], "inter sha256 불일치"
out = Path(a.out); src = out / "src"; src.mkdir(parents=True, exist_ok=True)
for nm, p in ((f"{a.ds}.index.json", EH["index"]), (f"{a.ds}.inter.json", EH["inter"])):   # 공식 로더가 *.index.json / *.inter.json을 glob하므로 기호 링크로 같은 파일을 준다
    if (src / nm).is_symlink() or (src / nm).exists(): (src / nm).unlink()
    os.symlink(p, src / nm)
index_data = json.load(open(EH["index"])); inter = json.load(open(EH["inter"]))
assert all(len(v) == 4 for v in index_data.values()) and sorted(map(int, index_data)) == list(range(len(index_data)))
TP = {u: s[:-2] for u, s in inter.items()}                                   # 학습 구간 s[:-2]
n_train_inter = sum(len(p) for p in TP.values())

# ---------------- IST ----------------
cnt = Counter(i for p in TP.values() for i in p)
weights = {iid: float(cnt.get(int(iid), 0)) for iid in index_data}          # 공식과 같이 기본 0.0(학습 구간에 없는 상품은 가중치 0)
assert sum(weights.values()) == n_train_inter, ("IST 가중치 합 ≠ s[:-2] 상호작용 수", sum(weights.values()), n_train_inter)
if a.ist_k > 0:
    patterns, merge_rules, _mpl = IV.train_iterative_pair_merge_patterns(index_data=index_data, item_weights=weights, strategy=a.ist_strategy, top_k=a.ist_k, max_span_len=4,
                                                                          min_weighted_freq=a.ist_f, min_item_support=a.ist_s, allowed_slots=None)
else: patterns, merge_rules = {}, []
new_index, old2new, merged_items, usage = IV.encode_index_with_merge_rules(index_data=index_data, patterns=patterns, merge_rules=merge_rules)
rules = sorted(merge_rules, key=lambda r: int(r["step"])); MID = {r["new_token"]: NBASE + j for j, r in enumerate(rules)}   # 병합 token 번호 = 기준 어휘 뒤, 병합 순서대로
assert len(MID) == len(rules) == len(patterns)


def tok_id(t):
    m = BASE_RE.match(t)
    if m: return OFF + CB * "abcd".index(m.group(1)) + int(m.group(2))
    return MID[t]


item_tokens = {int(k): [tok_id(t) for t in v] for k, v in new_index.items()}
fixed = {int(k): [tok_id(t) for t in v] for k, v in index_data.items()}
for i, toks in item_tokens.items():                                          # 가변 길이 열을 기준 token으로 펼치면 원래 고정 SID와 같아야 한다
    exp = [t for s in new_index[str(i)] for t in IV.expand_pattern_token(s)]; assert exp == index_data[str(i)], (i, exp)
    assert 1 <= len(toks) <= 4
lens = [len(v) for v in item_tokens.values()]
def hist_tok_len(h): return sum(len(item_tokens[i]) for i in h[-20:])
tr_hist = [p[:t] for p in TP.values() for t in range(1, len(p))]             # 공통 학습 예(목표 위치 1부터, 최대 이력 20 상품)
ist_stats = {"strategy": a.ist_strategy, "top_k": a.ist_k, "min_weighted_freq": a.ist_f, "min_item_support": a.ist_s, "max_span_len": 4, "num_items": len(index_data),
             "weight_source": "per-user s[:-2] item occurrences", "weight_sum": sum(weights.values()), "n_train_interactions": n_train_inter,
             "num_items_with_positive_weight": sum(1 for w in weights.values() if w > 0), "num_patterns": len(patterns), "num_merged_items": len(merged_items),
             "num_used_pattern_tokens": sum(1 for t, c in usage.items() if c > 0), "avg_len_before": 4.0, "avg_len_after": sum(lens) / len(lens), "length_distribution_after": dict(sorted(Counter(lens).items())),
             "train_examples_common": len(tr_hist), "avg_hist_tokens_common_before": sum(4 * len(h[-20:]) for h in tr_hist) / max(len(tr_hist), 1),
             "avg_hist_tokens_common_after": sum(hist_tok_len(h) for h in tr_hist) / max(len(tr_hist), 1), "merge_rules": rules, "pattern_usage": dict(usage)}

# ---------------- BCA ----------------
fixed_pid_to_sid = BA.load_pid_to_sid(src); pid_seqs, inter_path = BA.load_inter_pid_sequences(src)
assert Path(inter_path).resolve() == Path(EH["inter"]).resolve()
users2 = [u for u, s in inter.items() if len(s[:-2]) >= 2]                   # 공식 로더의 행 순서(len(items[:-2]) ≥ 2인 사용자, 파일 순서)
assert len(users2) == len(pid_seqs) and all([str(i) for i in TP[u]] == ps for u, ps in zip(users2, pid_seqs)), "BCA 입력이 s[:-2]가 아님"
pref_seqs = BA.build_prefix_sequences_from_pid_sequences(pid_seqs, fixed_pid_to_sid=fixed_pid_to_sid, prefix_tokens=a.bca_p); assert len(pref_seqs) == len(pid_seqs)
method, wsc, raw, lc, rc, total_raw = BA.count_prefix_pairs(prefix_sequences=pref_seqs, window_size=a.bca_w, exclude_self_pair=False)
exp_total = sum(min(a.bca_w, len(p) - 1 - i) for p in pid_seqs for i in range(len(p)))
assert total_raw == exp_total, ("창 쌍 총수 불일치", total_raw, exp_total)
scored = BA.score_prefix_pairs(weighted_scores=wsc, raw_counts=raw, left_counts=lc, right_counts=rc, total_raw=total_raw, pair_score="count")
selected = [r for r in scored if int(r["raw_count"]) >= a.bca_c][:a.bca_k]
pools = BA.build_sequence_replay_pools_from_pid_sequences(pid_seqs, fixed_pid_to_sid=fixed_pid_to_sid, selected_pair_keys={r["pair"] for r in selected},
                                                          prefix_tokens=a.bca_p, window_size=a.bca_w, replay_history_items=a.bca_h)
hist_pid_to_sid = {str(k): IV.sid_string(v) for k, v in new_index.items()}  # 이력 = 가변 길이 색인(공식: history_pid_to_sid = varlen index), 목표 = 고정 SID
rows = BA.build_sequence_replay_augmented_rows(base_rows=[], selected_pairs=selected, sequence_replay_pools=pools, history_pid_to_sid=hist_pid_to_sid,
                                               target_pid_to_sid=fixed_pid_to_sid, max_augmentations_per_pair=a.bca_m, seed=a.bca_seed)
aug = []
for r in rows:                                                               # 누수 assert: 증강 예의 이력·목표 = 같은 사용자 s[:-2]의 연속 구간(목표 위치 < len(s[:-2]))
    mt = r["augmentation_meta"]; u = users2[mt["source_row_idx"]]; p = TP[u]; hs, ri = mt["history_start"], mt["right_idx"]
    hist = [int(x) for x in mt["history_pids"]]; tgt = int(mt["target_pid"])
    assert 0 <= hs < ri < len(p) and p[hs:ri] == hist and p[ri] == tgt and 1 <= len(hist) <= a.bca_h, ("증강 예가 s[:-2] 밖", u, mt)
    assert r["text"] == "".join(hist_pid_to_sid[str(i)] for i in hist) and r["sid_ground_truth"] == [fixed_pid_to_sid[str(tgt)]]
    s_full = inter[u]; assert ri < len(s_full) - 2
    aug.append([u, hist, tgt, ri])
bca_meta = {"mode": "sequence_replay", "pattern_method": method, "prefix_tokens": a.bca_p, "window_size": a.bca_w, "top_k": a.bca_k, "min_count": a.bca_c, "pair_score": "count",
            "max_augmentations_per_pair": a.bca_m, "replay_history_items": a.bca_h, "exclude_self_pair": False, "seed": a.bca_seed, "n_source_sequences": len(pid_seqs),
            "total_window_pairs": total_raw, "num_candidate_pairs": len(scored), "num_selected_pairs": len(selected), "num_pairs_with_pool": sum(1 for r in selected if pools.get(r["pair"])),
            "pool_sizes": [len(pools.get(r["pair"], [])) for r in selected], "n_aug": len(aug), "avg_hist_items_aug": sum(len(x[1]) for x in aug) / max(len(aug), 1),
            "avg_hist_tokens_aug": sum(hist_tok_len(x[1]) for x in aug) / max(len(aug), 1), "aug_leak_assert": "passed",
            "top_pairs": [{"pair": list(r["pair"]), "count": int(r["raw_count"]), "pool": len(pools.get(r["pair"], []))} for r in selected[:50]]}

art = {"ds": a.ds, "index": EH["index"], "index_sha256": EH["sha256"], "inter": EH["inter"], "inter_sha256": EH["inter_sha256"], "n_base_vocab": NBASE, "n_merge": len(rules),
       "vocab_size": NBASE + len(rules), "merge_tokens": [r["new_token"] for r in rules], "item_tokens": {str(k): v for k, v in sorted(item_tokens.items())},
       "aug": aug, "settings": vars(a), "official_commit": "ad993ddf887e14c7b49f6eefce4999707d3cd5bd",
       "official_sha256": {f: sha(f"{SST}/tools/{f}") for f in ("build_varlen_sid_index.py", "build_prefix_pair_augmentation.py")},
       "summary": {k: ist_stats[k] for k in ("num_patterns", "num_merged_items", "avg_len_after", "avg_hist_tokens_common_before", "avg_hist_tokens_common_after", "weight_sum", "n_train_interactions")}
                  | {k: bca_meta[k] for k in ("num_selected_pairs", "n_aug", "avg_hist_tokens_aug", "total_window_pairs")}}
json.dump(ist_stats, open(out / "ist_stats.json", "w"), indent=1, ensure_ascii=False); json.dump(bca_meta, open(out / "bca_meta.json", "w"), indent=1, ensure_ascii=False)
json.dump(art, open(out / "sst_art.json", "w"), ensure_ascii=False)
print(json.dumps({"ds": a.ds, "out": str(out), "sst_art_sha256": sha(out / "sst_art.json"), **art["summary"]}, ensure_ascii=False), flush=True)
