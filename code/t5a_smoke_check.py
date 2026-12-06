"""T5a smoke check on TUM structure (3D) vs nostructure (flat poster) sequences.

For every model: relief t = relative plane residual of predicted inverse depth in frame 0 (analyze_all.tum_rows,
the statistic of the pilot), per sequence, next to the ground-truth relief; AUC structure vs poster.
A model with working weights separates the two classes (the 4 pilot models: AUC = 1 at every s).
Regression (--ref_root): for models also present in the pilot output root, compare the saved arrays
of the new run with the pilot's arrays for the same sequences (max |difference| per field).
"""
import argparse, json, os
import numpy as np
from analyze_all import tum_rows, load_out
from score import auc

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_root", required=True)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--list", required=True)
    ap.add_argument("--ref_root", default=None, help="pilot output root for the regression check")
    ap.add_argument("--report", required=True)
    a = ap.parse_args()
    rep = {}
    seqs = [l.strip() for l in open(a.list) if l.strip()]
    for m in a.models:
        md = os.path.join(a.out_root, m)
        if not os.path.isdir(md):
            rep[m] = {"error": "no outputs"}; continue
        rows = tum_rows(md, a.list)
        r = {"n": len(rows), "rows": [{k: x[k] for k in ("seq", "s", "cls", "t", "t_gt", "conf")} for x in rows]}
        for s in sorted({x["s"] for x in rows}):
            sc = [x["t"] for x in rows if x["s"] == s and x["cls"] == "scene"]
            pr = [x["t"] for x in rows if x["s"] == s and x["cls"] == "print"]
            r[f"s{s}"] = {"auc": auc(sc, pr) if sc and pr else None, "relief_structure_median": float(np.median(sc)),
                          "relief_poster_median": float(np.median(pr)),
                          "gt_structure_median": float(np.median([x["t_gt"] for x in rows if x["s"] == s and x["cls"] == "scene"])),
                          "gt_poster_median": float(np.median([x["t_gt"] for x in rows if x["s"] == s and x["cls"] == "print"]))}
        if a.ref_root and os.path.isdir(os.path.join(a.ref_root, m)):
            diffs = {}
            for sd in seqs:
                z1, z0 = load_out(md, sd), load_out(os.path.join(a.ref_root, m), sd)
                if z1 is None or z0 is None:
                    continue
                for k in ("depth_z", "conf", "cam_trans", "cam_quats", "focal_px"):
                    d = float(np.nanmax(np.abs(z1[k].astype(np.float64) - z0[k].astype(np.float64))))
                    diffs[k] = max(diffs.get(k, 0.0), d)
                diffs["n_seq"] = diffs.get("n_seq", 0) + 1
            r["regression_vs_pilot_maxabs"] = diffs
        rep[m] = r
        print(m, json.dumps({k: v for k, v in r.items() if k != "rows"}, default=float), flush=True)
    json.dump(rep, open(a.report, "w"), indent=1, default=float)
