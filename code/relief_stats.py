"""T7: summary statistics of a relief-twin set (relief_twins.py output root).

Counts per split / family / s, lam' range per family, the pair-level GT flow-difference statistics of the last frame
(flow_med, flow_p90, flow_p99, flow_frac_gt1, flow_obj_p90; median and 10th / 90th percentile over pairs) per family and
s, the frame-0 checks over all pairs (independent lam' render vs stored frame 0, visible-triangle change), the hollow
visibility change (vis_change_frac) and shell culling (share of object triangles kept), and the skip log (lam' caps,
hollow pairs above the 1% visibility-change limit).
Usage: relief_stats.py --root <set root> --out <json>
"""
import argparse, glob, json, os
from collections import Counter
import numpy as np


def q(x, p):
    x = [v for v in x if v is not None]
    return float(np.percentile(x, p)) if x else None


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = [json.loads(l) for f in sorted(glob.glob(os.path.join(a.root, "index_*.jsonl"))) for l in open(f) if l.strip()]
    skips = [json.loads(l) for f in sorted(glob.glob(os.path.join(a.root, "skipped_*.jsonl"))) for l in open(f) if l.strip()]
    out = {"n_pairs": len(rows), "n_objects": len({r["object"] for r in rows}),
           "by_split": dict(Counter(r["volume"] for r in rows)),
           "objects_by_split": {sp: len({r["object"] for r in rows if r["volume"] == sp}) for sp in ("train", "val")},
           "by_family": dict(Counter(r["family"] for r in rows)), "by_s": {str(k): v for k, v in sorted(Counter(r["s"] for r in rows).items())},
           "skips": dict(Counter(s["reason"] for s in skips)), "n_skipped_layouts_cap": sum(1 for s in skips if s["reason"] == "cap"),
           "frame0_indep_maxabs_max_lam_ge0": max((r["frame0_indep_maxabs"] for r in rows if r["lam"] >= 0), default=None),
           "vis_change_frac_max_lam_ge0": max((r["vis_change_frac"] for r in rows if r["lam"] >= 0), default=None)}
    fam = {}
    for f in sorted({r["family"] for r in rows}):
        R = [r for r in rows if r["family"] == f]
        d = {"n": len(R), "lam_min": min(r["lam"] for r in R), "lam_max": max(r["lam"] for r in R),
             "lam_median": float(np.median([r["lam"] for r in R])), "per_s": {}}
        for s in sorted({r["s"] for r in R}):
            Rs = [r for r in R if r["s"] == s]
            d["per_s"][str(s)] = {"n": len(Rs), **{f"{k}_{p}": q([r.get(k) for r in Rs], p) for k in
                                  ("flow_med", "flow_p90", "flow_p99", "flow_frac_gt1", "flow_obj_p90") for p in (10, 50, 90)}}
        if f == "hollow":
            d["vis_change_frac"] = {p: q([r["vis_change_frac"] for r in R], p) for p in (50, 90, 99, 100)}
            d["n_vis_change_dropped"] = sum(1 for s in skips if s["reason"] == "vis_change")
            kept = []
            for r in R:
                if r["s"] == 0:
                    m = json.load(open(os.path.join(r["print_dir"], "meta.json")))["geom_print"]
                    kept.append(m["n_tri_kept"] / m["n_tri_obj"])
            d["shell_tri_kept_frac"] = {p: q(kept, p) for p in (10, 50, 90)}
        fam[f] = d
    out["families"] = fam
    out["obj_px_frac0"] = {p: q([r["obj_px_frac0"] for r in rows if r["s"] == 0], p) for p in (10, 50, 90)}
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "families"}, indent=1))
    for f, d in fam.items():
        print(f, d["n"], round(d["lam_min"], 3), round(d["lam_max"], 3), {s: (v["n"], v["flow_p90_50"]) for s, v in d["per_s"].items()})
