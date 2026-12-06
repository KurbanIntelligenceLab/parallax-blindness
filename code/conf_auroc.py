"""F1: does confidence separate a flat print from a 3D scene, when geometry does not?
For each model and evidence level: AUROC of mean central confidence (scene vs print; higher
confidence on the scene = correct direction) and AUROC of the geometric relief statistic q."""
import json, sys
import numpy as np
from analyze_all import f1_rows
from score import auc

list_file, out_root, report = sys.argv[1], sys.argv[2], sys.argv[3]
res = {}
for m in ["vggt", "pi3", "mapanything", "da3"]:
    rows = f1_rows(f"{out_root}/{m}", list_file)
    res[m] = []
    for s in sorted({r["s"] for r in rows}):
        sc = [r for r in rows if r["s"] == s and r["cls"] == "scene"]
        pr = [r for r in rows if r["s"] == s and r["cls"] == "print"]
        res[m].append({"s": s,
                       "auroc_conf": auc([r["conf"] for r in sc], [r["conf"] for r in pr]),
                       "auroc_geometry": auc([r["t"] for r in sc if r["t"] == r["t"]], [r["t"] for r in pr if r["t"] == r["t"]])})
    print(m, " ".join(f"s={x['s']:.2f}:conf={x['auroc_conf']:.2f}/geo={x['auroc_geometry']:.2f}" for x in res[m]), flush=True)
json.dump(res, open(report, "w"), indent=1)
