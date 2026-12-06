"""P4: how well each selector score ranks the references (per item Spearman between score and reference quality),
and how often its pick lands in the top third. Quality = -recon overall (depth items) or item AUC@30 (pose-only).
Usage: p4_analyze.py --rows DIR --model M
"""
import argparse, json, os
from collections import defaultdict
import numpy as np
from scipy.stats import spearmanr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", required=True); ap.add_argument("--model", required=True)
    a = ap.parse_args()
    ev = {json.loads(l)["id"]: json.loads(l) for l in open(os.path.join(a.rows, f"rows_{a.model}.jsonl"))}
    fu = {json.loads(l)["id"]: json.loads(l) for l in open(os.path.join(a.rows, f"fuse_{a.model}.jsonl"))}
    acc = defaultdict(lambda: defaultdict(list))
    for iid, r in ev.items():
        if iid not in fu or r["S"] < 4:
            continue
        q = -np.array(r["per_ref"]["overall"]) if "overall" in r["per_ref"] else np.array(r["per_ref"]["auc30"])
        b = f"{r['bench']}_{r['setting']}"
        top = q >= np.sort(q)[::-1][max(len(q) // 3 - 1, 0)]
        for s, v in fu[iid]["scores"].items():
            v = np.array(v)
            if np.ptp(v) == 0 or np.ptp(q) == 0:
                continue
            acc[b][s].append((spearmanr(v, q)[0], float(top[int(np.argmax(v))])))
        acc[b]["ref0"].append((np.nan, float(top[0])))
    for b, d in sorted(acc.items()):
        print(f"\n{a.model} {b}: selector  mean Spearman(score, quality)  P(pick in top third)  n")
        for s, v in sorted(d.items(), key=lambda kv: -np.nanmean([x[0] for x in kv[1]]) if kv[0] != "ref0" else 9):
            v = np.array(v)
            print(f"  {s:12s} {np.nanmean(v[:, 0]):+.3f}  {v[:, 1].mean():.2f}  {len(v)}")


if __name__ == "__main__":
    main()
