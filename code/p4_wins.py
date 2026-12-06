"""P4: per-item robustness of a strategy vs base: win rate (strictly better), loss rate and median relative change of
the primary metric (recon overall; CO3D: item AUC@30 change in points), per model x benchmark.
Usage: p4_wins.py --rows DIR --strategies sel_geo,t2_geo_u,...
"""
import argparse, glob, json, os
from collections import defaultdict
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", required=True); ap.add_argument("--strategies", required=True)
    a = ap.parse_args()
    sts = a.strategies.split(",")
    ev, fu = {}, {}
    for f in glob.glob(os.path.join(a.rows, "rows_*.jsonl")):
        for l in open(f):
            r = json.loads(l); ev[(r.get("model") or os.path.basename(f)[5:-6], r["id"])] = r
    for f in sorted(glob.glob(os.path.join(a.rows, "fuse_*.jsonl"))):
        for l in open(f):
            r = json.loads(l); k = (r["model"], r["id"])
            if k in fu:
                fu[k]["sel"].update(r["sel"]); fu[k]["fused"].update(r["fused"])
            else:
                fu[k] = r
    out = defaultdict(lambda: defaultdict(list))
    for (m, iid), r in ev.items():
        f = fu.get((m, iid))
        if f is None:
            continue
        b = f"{r['bench']}_{r['setting']}"
        key = "overall" if "overall" in r["per_ref"] else "auc30"
        base = r["per_ref"][key][0]
        for st in sts:
            if st.startswith("sel_"):
                if st[4:] not in f["sel"]:
                    continue
                v = r["per_ref"][key][f["sel"][st[4:]]]
            elif st == "best":
                v = (min if key == "overall" else max)(r["per_ref"][key])
            else:
                if st not in f["fused"]:
                    continue
                v = f["fused"][st][key]
            d = (v - base) / base if key == "overall" else v - base        # overall: relative (lower better); auc: points
            better = d < -1e-9 if key == "overall" else d > 1e-9
            worse = d > 1e-9 if key == "overall" else d < -1e-9
            out[(m, b)][st].append((d, better, worse))
    for (m, b), d in sorted(out.items()):
        unit = "rel" if not b.startswith("co3d") else "AUC30 pts"
        print(f"\n{m} {b} (median change in {unit}; win / loss share)")
        for st in sts:
            if st in d:
                v = np.array(d[st], float)
                print(f"  {st:14s} median {np.median(v[:, 0]):+.3f}  mean {np.mean(v[:, 0]):+.3f}  win {v[:, 1].mean():.2f}  loss {v[:, 2].mean():.2f}  n={len(v)}")


if __name__ == "__main__":
    main()
