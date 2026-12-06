"""Unit check for refine_mc.py: frame-0 relief (plane residual of inverse depth in the harness's central mask)
of the base model and of the measure-and-correct output, per sequence, the share of pixels with flow evidence
(when refine_mc ran with --save_debug) and the per-frame pose diagnostics refine_mc stored."""
import argparse, glob, os
import numpy as np
from analyze_all import plane_resid, central_mask

ap = argparse.ArgumentParser()
ap.add_argument("--base_dir", required=True); ap.add_argument("--mc_dir", required=True)
a = ap.parse_args()
rows = []
for f in sorted(glob.glob(os.path.join(a.mc_dir, "*.npz"))):
    z = np.load(f, allow_pickle=True); b = np.load(os.path.join(a.base_dir, os.path.basename(f)), allow_pickle=True)
    h, w = z["depth_z"][0].shape
    m = central_mask(h, w)
    rb = plane_resid(1 / b["depth_z"][0], m); rm = plane_resid(1 / z["depth_z"][0], m)
    tag = "/".join(str(z["seq_dir"]).split("/")[-3:])
    cov = float((z["mc_n_ev"] > 0).mean()) if "mc_n_ev" in z else np.nan
    pe = "" if "mc_pose_err" not in z else " pose_err(k,rot,tdir,kind)=" + str(np.round(z["mc_pose_err"], 1).tolist())
    if "ra_flag" in z:
        pe = f" ra start={z['ra_start']} flag={int(z['ra_flag'])}" + ("" if "ra_pose_err" not in z else " pose_err(k,rot,tdir)=" + str(np.round(z["ra_pose_err"], 1).tolist()))
    print(f"{tag:42s} relief {rb:.4f} -> {rm:.4f}  evidence-cover {cov:.2f}{pe}")
    rows.append((tag.split("/")[0], tag.split("/")[1], rb, rm))
for cls in ["scene", "print"]:
    for lev in sorted({r[1] for r in rows}):
        sel = [r for r in rows if r[0] == cls and r[1] == lev]
        if sel:
            print(f"== {cls:5s} {lev:8s} n={len(sel)} median relief base {np.median([r[2] for r in sel]):.4f} -> mc {np.median([r[3] for r in sel]):.4f}")
