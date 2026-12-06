"""Read-only: GT focal / model frame-0 focal (both / image width) for a list of saved outputs (model \t fname \t flat)."""
import os, sys, json, csv, time, numpy as np
from concurrent.futures import ThreadPoolExecutor
BASE = "<scratch_root>/outputs/harness/base"
STIM = "<project_root>/stimuli/f1_ood_v2_rn/traj"
lst, out, nthr = sys.argv[1], sys.argv[2], int(sys.argv[3])
todo = [l.rstrip("\n").split("\t") for l in open(lst) if l.strip()]
kc = {}
def gt(cls, s, item):
    key = item.rsplit("_", 1)[0]
    if key not in kc:
        K = np.array(json.load(open(f"{STIM}/{cls}/{s}/{item}/meta.json"))["K"]); kc[key] = K[0, 0] / (2 * K[0, 2] + 1)
    return kc[key]
def one(r):
    m, fname, flat = r
    cls, s, item = fname.split("__traj__")[1][:-4].split("__")
    z = np.load(f"{BASE}/{m}/{fname}")
    wm = float(z["res_hw"][1]) if "res_hw" in z.files else float(z["res"])
    fn_m = float(z["focal_px"][0]) / wm
    g = gt(cls, s, item)
    return [m, item, flat, f"{fn_m:.6f}", f"{g:.6f}", f"{g / fn_m:.5f}"]
t = time.time()
for r in todo:                                    # warm the K cache serially (one meta.json per source scene)
    cls, s, item = r[1].split("__traj__")[1][:-4].split("__"); gt(cls, s, item)
print("K cache", len(kc), round(time.time() - t), "s", flush=True)
rows = []
with ThreadPoolExecutor(nthr) as ex:
    for i, row in enumerate(ex.map(one, todo)):
        rows.append(row)
        if i % 200 == 0: print(i, round(time.time() - t), "s", flush=True)
with open(out, "w") as fh:
    w = csv.writer(fh); w.writerow(["model", "item", "flat", "fn_model", "fn_gt", "ratio_gt_over_model"]); w.writerows(rows)
print("done", len(rows), round(time.time() - t), "s", flush=True)
