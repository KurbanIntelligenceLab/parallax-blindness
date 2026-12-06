"""Unit test of the near-planar rule in harness_report.py (--min_relief / --min_relief_sets): real OOD GT depth +
meta of a few sequences, synthetic model outputs (scene: pred = GT -> q = 1; print: pred = GT on even items, flat on
odd items). With the threshold at the median GT relief: print-side numbers must equal the no-rule run, and the
scene side must lose exactly the items with GT relief below the threshold. Usage: t3_nearplanar_test.py <stim_root> <tmp>"""
import glob, json, os, subprocess, sys
import numpy as np
from analyze_all import plane_resid, central_mask

stim, tmp = sys.argv[1], sys.argv[2]
md = os.path.join(tmp, "out", "vggt"); os.makedirs(md, exist_ok=True)
seqs = sorted(os.path.dirname(f) for f in glob.glob(os.path.join(stim, "**", "meta.json"), recursive=True))
rel = {}
for i, sd in enumerate(sorted(s for s in seqs if "/scene/" in s)):
    gt = np.load(os.path.join(sd, "gt_depth.npz"))["depth"].astype(np.float32)
    h, w = gt.shape[1:]
    m = central_mask(h, w) & (gt[0] > 0)
    rel[sd] = plane_resid(1 / gt[0], m)
    for cls, pred in [("scene", gt), ("print", gt if i % 2 == 0 else np.full_like(gt, float(np.median(gt[0][gt[0] > 0]))))]:
        d = sd.replace("/scene/", f"/{cls}/")
        p = np.where(pred > 0, pred, 1.0)
        np.savez_compressed(os.path.join(md, d.rstrip("/").replace("/", "__")[-180:] + ".npz"), depth_z=p, conf=np.ones_like(p))
lst = os.path.join(tmp, "list.txt"); open(lst, "w").write("\n".join(seqs) + "\n")
thr = float(np.median(list(rel.values())))
run = lambda extra, out: subprocess.run([sys.executable, "harness_report.py", "--out_root", os.path.join(tmp, "out"), "--model", "vggt",
                                          "--f1", f"ood={lst}", "--n_boot", "50", "--report", out] + extra, check=True, capture_output=True)
run(["--min_relief", str(thr), "--min_relief_sets", "ood"], os.path.join(tmp, "rule.json")); run([], os.path.join(tmp, "norule.json"))
a = json.load(open(os.path.join(tmp, "rule.json")))["f1_ood"]; b = json.load(open(os.path.join(tmp, "norule.json")))["f1_ood"]
ok = True
for x, y in zip(a["per_s"], b["per_s"]):
    s = x["s"]
    below = sum(1 for sd, r in rel.items() if json.load(open(os.path.join(sd, "meta.json")))["s"] == s and r < thr)
    n_all = sum(1 for sd in rel if json.load(open(os.path.join(sd, "meta.json")))["s"] == s)
    c1 = x["p3d_print"] == y["p3d_print"] and x["p3d_print_ci"] == y["p3d_print_ci"] or x["p3d_print"] == y["p3d_print"]
    c2 = x["n_scene_near_planar_excluded"] == below and x["n_pairs"] == n_all - below and y["n_pairs"] == n_all
    c3 = x["p3d_scene"] == 1.0 and y["p3d_scene"] == 1.0
    print(f"s={s} items {n_all} below thr {below} | print rule {x['p3d_print']:.3f} norule {y['p3d_print']:.3f} | pairs rule {x['n_pairs']} norule {y['n_pairs']} excluded {x['n_scene_near_planar_excluded']} | checks {c1} {c2} {c3}")
    ok &= c1 and c2 and c3
print("threshold", round(thr, 4), "relief values", sorted(round(v, 4) for v in rel.values()))
print("NEAR-PLANAR TEST", "PASS" if ok else "FAIL")
