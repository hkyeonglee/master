"""Reproduction table (Markdown) for VALIDATION.md: per-seed and mean Recall@5/10, NDCG@5/10 from
runs/<prefix>_s<seed>/results.json (official test.py numbers) vs paper rows, relative differences, and the
pre-registered +-5% verdict on the seed mean (Recall@10 and NDCG@10 both inside).

  python -m genrec.analysis.repro_table --prefix v5_instruments_tiger_fast --paper letter_tiger_instruments
"""
import argparse
import json
import os
import statistics as st

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# (R@5, R@10, N@5, N@10). LETTER arXiv 2405.07314v3 Table 1; TIGER arXiv 2305.05065v3 Table 1 (checked 2026-10-26)
PAPERS = {
    "letter_tiger_instruments": ("LETTER 논문 TIGER 행 (Instruments)", (0.0870, 0.1058, 0.0737, 0.0797)),
    "letter_lettertiger_instruments": ("LETTER 논문 LETTER-TIGER 행 (Instruments)", (0.0909, 0.1122, 0.0763, 0.0831)),
    "letter_tiger_beauty": ("LETTER 논문 TIGER 행 (Beauty)", (0.0395, 0.0610, 0.0262, 0.0331)),
    "tiger_paper_beauty": ("TIGER 논문 (Beauty, 참고)", (0.0454, 0.0648, 0.0321, 0.0384)),
}
KEYS = ("hit@5", "hit@10", "ndcg@5", "ndcg@10")
NAMES = ("Recall@5", "Recall@10", "NDCG@5", "NDCG@10")


def table(prefix, seeds, papers, verdict_paper, tol=0.05):
    rows, vals = [], {}
    for s in seeds:
        p = os.path.join(ROOT, "runs", f"{prefix}_s{s}", "results.json")
        if not os.path.exists(p):
            rows.append(f"| seed {s} | (미완료) | | | | |")
            continue
        r = json.load(open(p))
        ok = r.get("extra", {}).get("official_check_passed", None)
        vals[s] = [r["official"][k] for k in KEYS]
        rows.append(f"| seed {s} | " + " | ".join(f"{v:.4f}" for v in vals[s]) + f" | {ok} |")
    out = ["| 실행 | " + " | ".join(NAMES) + " | official_check_passed |", "|---|---|---|---|---|---|"] + rows
    if not vals:
        return "\n".join(out)
    mean = [st.mean(v[i] for v in vals.values()) for i in range(4)]
    sd = [st.stdev(v[i] for v in vals.values()) if len(vals) > 1 else 0.0 for i in range(4)]
    out.append(f"| 평균 (n={len(vals)}) | " + " | ".join(f"{m:.4f}" for m in mean) + " | |")
    out.append(f"| 표준편차 | " + " | ".join(f"{x:.4f}" for x in sd) + " | |")
    for key in papers:
        label, ref = PAPERS[key]
        out.append(f"| {label} | " + " | ".join(f"{x:.4f}" for x in ref) + " | |")
        out.append(f"| 상대 차이 (평균/논문 − 1) | " + " | ".join(f"{m / x - 1:+.1%}" for m, x in zip(mean, ref)) + " | |")
    label, ref = PAPERS[verdict_paper]
    inside = [abs(mean[i] / ref[i] - 1) <= tol for i in (1, 3)]
    complete = len(vals) == len(seeds)
    v = "재현됨" if all(inside) else "재현되지 않음"
    out.append("")
    out.append(f"판정({label} 기준, ±{tol:.0%}, seed {len(vals)}/{len(seeds)}개 평균): Recall@10 "
               f"{'안' if inside[0] else '밖'}, NDCG@10 {'안' if inside[1] else '밖'} → **{v}**"
               + ("" if complete else " (잠정: 일부 seed 미완료)"))
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", required=True)
    ap.add_argument("--seeds", default="42,0,1,2")
    ap.add_argument("--papers", default=None, help="comma list of PAPERS keys (default: --verdict only)")
    ap.add_argument("--verdict", required=True, help="PAPERS key the +-5% verdict applies to")
    a = ap.parse_args()
    print(table(a.prefix, a.seeds.split(","), (a.papers or a.verdict).split(","), a.verdict))


if __name__ == "__main__":
    main()
