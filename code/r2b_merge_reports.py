"""Merge the four partial harness reports of r2b_analyze_part.sbatch into report_v3_vggt.json (the file harness_analyze_v3.sbatch writes).
usage: python3 r2b_merge_reports.py <harness dir> [model]   (reads report_part{1..4}.json, writes report_v3_<model>.json; refuses overlapping keys)"""
import json, sys, os
d = sys.argv[1]; model = sys.argv[2] if len(sys.argv) > 2 else "vggt"
HEAD = ("out_root", "model", "n_boot", "ood_cluster")
out = {}
for k in range(1, 5):
    p = os.path.join(d, f"report_part{k}.json")
    rep = json.load(open(p))
    for key, v in rep.items():
        if key in HEAD:
            assert out.setdefault(key, v) == v, f"header key {key} differs in part {k}"
        else:
            assert key not in out, f"key {key} appears twice (part {k})"
            out[key] = v
    print("part", k, sorted(x for x in rep if x not in HEAD and not x.endswith(("_rows", "_relief"))))
out["_merged_from"] = [f"report_part{k}.json" for k in range(1, 5)]
dst = os.path.join(d, f"report_v3_{model}.json")
assert not os.path.exists(dst), f"{dst} exists, not overwriting"
json.dump(out, open(dst, "w"), indent=1, default=float)
print("wrote", dst, "keys", len(out))
