"""P1: compact summary of p1_solve.py outputs (shards merged): per split (dev / test, from the path) and parallax bin,
median depth AbsRel (per-frame median scaling), share of windows improved, pairwise pose errors (RRA / RTA medians and
AUC@30 over all frame pairs, the VGGT / pi3 convention: min(rot, tdir) error per pair), and optional offline gates.
Gates (--gate): 'g:<variant>:<fallback>:<delta>' picks <variant> per window when its median px residual is below the
fallback's by more than delta px, else the fallback's output.
Usage: p1_summary.py --glob 'out/v3/vggt_*.json' [--bins 0.02,0.08] [--gate ...]
"""
import argparse, glob, json
import numpy as np


def auc(err, thr=30):
    e = np.sort(np.asarray(err)); e = e[np.isfinite(e)]
    if len(e) == 0:
        return np.nan
    return float(np.mean([np.mean(e <= t) for t in range(1, thr + 1)]))


def summarise(rows, vs, title):
    print(f"\n#### {title} (n={len(rows)})")
    print("| variant | AbsRel med | AbsRel mean | better | RRA med | RTA med | AUC@30 | AUC@5 |")
    print("|---|---|---|---|---|---|---|---|")
    b = np.array([np.mean([f[0] for f in r["res"]["base"]["frame"]]) for r in rows])
    for v in vs:
        a = np.array([np.mean([f[0] for f in r["res"][v]["frame"]]) for r in rows])
        pc = np.concatenate([np.array(r["res"][v]["pair_cam"])[:, :2] if "pair_cam" in r["res"][v] else np.array(r["res"][v]["cam"]) for r in rows])
        pe = np.nanmax(pc, 1)
        print(f"| {v} | {np.median(a):.4f} | {np.mean(a):.4f} | {np.mean(a < b) if v != 'base' else 0:.2f} | "
              f"{np.nanmedian(pc[:, 0]):.3f} | {np.nanmedian(pc[:, 1]):.2f} | {auc(pe):.3f} | {auc(pe, 5):.3f} |")


def apply_gate(rows, g):
    _, v, fb, d = g.split(":"); d = float(d)
    for r in rows:
        pv, pf = r["res"][v].get("med_px", np.nan), r["res"][fb].get("med_px", np.nan)
        r["res"][g] = r["res"][v] if (np.isfinite(pv) and np.isfinite(pf) and pf - pv > d) else r["res"][fb]
    return g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--glob", required=True); ap.add_argument("--bins", default="0.02,0.08")
    ap.add_argument("--gate", action="append", default=[]); ap.add_argument("--variants", default=None)
    a = ap.parse_args()
    rows = []
    for f in sorted(glob.glob(a.glob)):
        rows += json.load(open(f))
    vs = a.variants.split(",") if a.variants else list(rows[0]["res"].keys())
    for g in a.gate:
        vs.append(apply_gate(rows, g))
    edges = [0] + [float(x) for x in a.bins.split(",")] + [9]
    for split in ("dev", "test"):
        R = [r for r in rows if (("ooddev" in r["seq"] or "/dev_" in r["seq"]) == (split == "dev"))]
        if not R:
            continue
        summarise(R, vs, f"{split} all")
        for lo, hi in zip(edges[:-1], edges[1:]):
            Rb = [r for r in R if lo < r["s"] <= hi]
            if Rb:
                summarise(Rb, vs, f"{split} s in ({lo}, {hi}]")


if __name__ == "__main__":
    main()
