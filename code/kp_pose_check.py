"""Known-camera runs: did the model's output cameras follow the GT cameras it was given? (numpy only)

For every npz in <out_root>/<model>/ written by run_known_pose.py: relative rotation error (deg, max over
frames 1..V-1), translation-direction error (deg, frames with a GT baseline > 0), the predicted / GT
translation-length ratio, the predicted focal vs the input focal, and NaN counts. Summarised per family
and evidence level s (median and 90th percentile).
"""
import argparse, glob, json, os
from collections import defaultdict
import numpy as np


def quat_to_R(q):
    x, y, z, w = q / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def pose_errors(cam_trans, cam_quats, c2w_gt):
    P = []
    for t, q in zip(cam_trans, cam_quats):
        T = np.eye(4); T[:3, :3] = quat_to_R(q); T[:3, 3] = t; P.append(T)
    P = np.linalg.inv(P[0])[None] @ np.stack(P)
    rot, tdir, scl = [], [], []
    for k in range(1, len(P)):
        dR = P[k, :3, :3] @ c2w_gt[k, :3, :3].T
        rot.append(np.degrees(np.arccos(np.clip((np.trace(dR) - 1) / 2, -1, 1))))
        tp, tg = P[k, :3, 3], c2w_gt[k, :3, 3]
        if np.linalg.norm(tg) > 1e-9 and np.linalg.norm(tp) > 1e-12:
            tdir.append(np.degrees(np.arccos(np.clip(tp @ tg / np.linalg.norm(tp) / np.linalg.norm(tg), -1, 1))))
            scl.append(np.linalg.norm(tp) / np.linalg.norm(tg))
    return max(rot), (max(tdir) if tdir else np.nan), (float(np.median(scl)) if scl else np.nan)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_root", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--report", required=True)
    a = ap.parse_args()
    groups = defaultdict(lambda: defaultdict(list))
    n_nan = 0
    for f in sorted(glob.glob(os.path.join(a.out_root, a.model, "*.npz"))):
        z = np.load(f, allow_pickle=True)
        sd = str(z["seq_dir"]); meta = json.load(open(os.path.join(sd, "meta.json")))
        fam = sd.split("/stimuli/")[1].split("/")[0]
        key = (fam, float(meta.get("s", meta.get("s_target", -1))))
        bad = int(np.isnan(z["depth_z"]).any() or np.isnan(z["cam_trans"]).any())
        n_nan += bad
        r, t, s = pose_errors(z["cam_trans"].astype(float), z["cam_quats"].astype(float), z["gt_c2w"].astype(float))
        g = groups[key]
        g["rot"].append(r); g["tdir"].append(t); g["scale"].append(s); g["nan"].append(bad)
        g["focal_ratio"].append(float(np.median(z["focal_px"]) / z["K_in"][0, 0]))
    rows = []
    for (fam, s), g in sorted(groups.items()):
        q = lambda v, p: float(np.nanpercentile(v, p)) if np.isfinite(v).any() else None
        rows.append({"family": fam, "s": s, "n": len(g["rot"]), "n_nan": int(sum(g["nan"])),
                     "rot_err_deg_med": q(g["rot"], 50), "rot_err_deg_p90": q(g["rot"], 90),
                     "tdir_err_deg_med": q(g["tdir"], 50), "tdir_err_deg_p90": q(g["tdir"], 90),
                     "t_scale_ratio_med": q(g["scale"], 50), "focal_ratio_med": q(g["focal_ratio"], 50)})
        print(json.dumps(rows[-1]), flush=True)
    json.dump({"out_root": a.out_root, "model": a.model, "n_files_with_nan": n_nan, "rows": rows}, open(a.report, "w"), indent=1)
