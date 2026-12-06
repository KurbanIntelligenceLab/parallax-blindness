"""Read-only: for (a) the windows in diag_focal_list_1109.tsv and (b) every processed OOD v2 print twin at s = 0.08,
write the stimulus GT camera (K, z_med, per-frame R_cw, t_cw) and the model's frame-0 focal / width, one JSON line each."""
import os, sys, json, glob, time, numpy as np
from concurrent.futures import ThreadPoolExecutor
BASE = "<scratch_root>/outputs/harness/base"
STIM = "<project_root>/stimuli/f1_ood_v2_rn/traj"
todo = [(l.split("\t")[0], l.split("\t")[1], l.split("\t")[2].strip()) for l in open(sys.argv[1]) if l.strip()]
for m in ["vggt", "mapanything", "cut3r", "dust3r"]:
    for f in sorted(glob.glob(f"{BASE}/{m}/*f1_ood_v2_rn__traj__print__s0.0800__*.npz")):
        todo.append((m, os.path.basename(f), "p"))
def one(r):
    m, fname, flag = r
    cls, s, item = fname.split("__traj__")[1][:-4].split("__")
    meta = json.load(open(f"{STIM}/{cls}/{s}/{item}/meta.json"))
    z = np.load(f"{BASE}/{m}/{fname}")
    wm = float(z["res_hw"][1]) if "res_hw" in z.files else float(z["res"])
    return json.dumps(dict(model=m, fname=fname, flag=flag, cls=cls, s=s, item=item, fn_model=float(z["focal_px"][0]) / wm,
                           wm=wm, K=meta["K"], z_med=meta.get("z_med"), cams=meta["cams"]))
t = time.time()
with ThreadPoolExecutor(16) as ex, open(sys.argv[2], "w") as out:
    for i, line in enumerate(ex.map(one, todo)):
        out.write(line + "\n")
        if i % 500 == 0: print(i, len(todo), round(time.time() - t), "s", flush=True)
print("done", len(todo), round(time.time() - t), "s", flush=True)
