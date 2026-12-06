"""R12 check: rba_apply.py (the frozen region rule, run on full npz files) and r12_eval's offline rule (saved fields) give the
same decision on every file. Prints only the agreement count. Usage: r12_check_apply.py RAW_DIR APPLY_DIR"""
import glob, os, sys
import numpy as np

raw, app = sys.argv[1:3]
n = eq = 0
for f in sorted(glob.glob(os.path.join(raw, "*.npz"))):
    z = np.load(f, allow_pickle=True); za = np.load(os.path.join(app, os.path.basename(f)), allow_pickle=True)
    if "rba_hyp" in z.files:
        lr0, lrm = float(z["rba_hyp"][5]), float(z["rba_hyp"][6]); rg = z["rba_regions"]; ok = rg[:, 1] >= 100
        mine = bool(int(z["rba_gate"]) and lr0 > 5000 and lr0 >= lrm and ok.any() and np.max(rg[ok, 0]) < 0.3)
    else:
        mine = False
    theirs = float(za["rba_decision"]) == 0.0
    changed = not np.array_equal(z["depth_z"][0], za["depth_z"][0])
    n += 1; eq += int(mine == theirs and changed == theirs)
print(f"[r12_check_apply] {raw}: offline rule == rba_apply.py decision (and frame-0 depth changed iff flat) in {eq}/{n} files")
