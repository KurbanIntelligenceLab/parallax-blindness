"""Env-switch check for N1/N2: the same sequences run in the old (/N/project) and the new (scratch) env. For every
Table 5 / Fig. 2c signal: number of matched rows, share of bit-identical values, Spearman rho old vs new, median
|relative change|, and the raw print-vs-scene AUROC on these rows in each env (all s, both splits pooled).
Usage: n1_envchk.py --old 'DIR/rows/m_*.jsonl' --new 'DIR/rows/m_*.jsonl'"""
import argparse, glob, json
import numpy as np
from scipy.stats import spearmanr
from n1_tables import SIGNALS, auc

KEYS = [k for k, _ in SIGNALS] + ["ratio", "raft_rel", "gate", "rmax", "lrm"]


def load(pat):
    rows = [json.loads(l) for f in sorted(glob.glob(pat)) for l in open(f)]
    return {(r["model"], r["set"], r["item"], r["s"], r["cls"]): r for r in rows}


def num(x):
    return np.nan if x is None else float(x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--old", required=True); ap.add_argument("--new", required=True)
    a = ap.parse_args()
    O, N = load(a.old), load(a.new)
    ks = sorted(set(O) & set(N))
    print(f"rows old {len(O)} new {len(N)} matched {len(ks)}")
    pr = np.array([k[4] == "print" for k in ks])
    print("| signal | n | identical | rho | med abs rel change | AUROC old | AUROC new |\n|---|---|---|---|---|---|---|")
    for key in KEYS:
        o = np.array([num(O[k].get(key)) for k in ks]); n = np.array([num(N[k].get(key)) for k in ks])
        ok = np.isfinite(o) & np.isfinite(n)
        if ok.sum() < 3:
            continue
        same = float(np.mean(o[ok] == n[ok]))
        rho = spearmanr(o[ok], n[ok])[0] if np.ptp(o[ok]) > 0 else np.nan
        rel = float(np.median(np.abs(n[ok] - o[ok]) / np.maximum(np.abs(o[ok]), 1e-12)))
        print(f"| {key} | {ok.sum()} | {same:.2f} | {rho:.4f} | {rel:.2e} | {auc(o[ok & pr], o[ok & ~pr]):.3f} | {auc(n[ok & pr], n[ok & ~pr]):.3f} |")


if __name__ == "__main__":
    main()
