"""A6c: read-only extraction of the fit-check fields that refine_ba.py --decision select saved (rba_raw outputs).

No method code. For every sequence npz it keeps the few small arrays that the fit check and the model selection wrote
(rba_info, rba_hyp, rba_hyp_params, rba_params, rba_regions, rba_regions_cost, rba_lam_se, rba_gate, ra_flag, cls_stats,
ra_pose_err) plus, from the base model fields kept in the same file, the model cameras' rotation angle and translation norm per
frame (relative to frame 0) and the median frame-0 depth (so that the model's own baseline / depth ratio can be formed).

rba_info rows are [k, rotation-only misfit (px), free-fit median residual (px), evidence flag] per frame k = 1..nf; the fit
check of refine_ba.py is  median over k of column 2 <= 1.5 px  (NaN when a frame has no correspondences: the comparison is False).

Usage: a6c_fitcheck_extract.py --label ark_sq --dir D1[,D2] [--keys keys.txt] [--no_depth] --out out.json.gz
"""
import argparse, glob, gzip, json, os
import numpy as np


def arr(z, k):
    return np.asarray(z[k]).astype(float).tolist() if k in z.files else None


def rel_cams(z):
    """Per frame k >= 1: relative rotation angle (deg) between the model cameras 0 and k, and |t_k - t_0| (model units)."""
    if "cam_quats" not in z.files or "cam_trans" not in z.files:
        return None, None
    q = np.asarray(z["cam_quats"], float); t = np.asarray(z["cam_trans"], float)
    q = q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
    ang = 2 * np.degrees(np.arccos(np.clip(np.abs(q[1:] @ q[0]), 0.0, 1.0)))
    return ang.tolist(), np.linalg.norm(t[1:] - t[0], axis=1).tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True); ap.add_argument("--dir", required=True); ap.add_argument("--keys", default=None)
    ap.add_argument("--no_depth", action="store_true"); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    keep = None
    if a.keys:
        keep = {l.strip() for l in open(a.keys) if l.strip()}
    rows, n_seen = [], 0
    for d in a.dir.split(","):
        for f in sorted(glob.glob(os.path.join(d, "*.npz"))):
            stem = os.path.basename(f)[:-4]
            if keep is not None and stem not in keep:
                continue
            n_seen += 1
            try:
                z = np.load(f, allow_pickle=True)
                row = {"key": stem, "dir": d.rstrip("/").split("/")[-3]}
                row["n_frames"] = int(np.asarray(z["cam_trans"]).shape[0]) if "cam_trans" in z.files else None
                for k_out, k_in in (("info", "rba_info"), ("hyp", "rba_hyp"), ("hyp_params", "rba_hyp_params"), ("params", "rba_params"),
                                    ("regions", "rba_regions"), ("lam_se", "rba_lam_se"), ("cls", "cls_stats"), ("pose_err", "ra_pose_err")):
                    row[k_out] = arr(z, k_in)
                for k_out, k_in in (("regions_cost", "rba_regions_cost"), ("gate", "rba_gate"), ("flag", "ra_flag")):
                    row[k_out] = float(np.asarray(z[k_in])) if k_in in z.files else None
                row["rot_deg"], row["tnorm"] = rel_cams(z)
                row["focal"] = float(np.asarray(z["focal_px"])[0]) if "focal_px" in z.files else None
                if not a.no_depth and "depth_z" in z.files:
                    row["depth_med"] = float(np.median(np.asarray(z["depth_z"][0], float)))
                rows.append(row)
            except Exception as e:
                rows.append({"key": stem, "error": str(e)[:120]})
            if n_seen % 500 == 0:
                print(a.label, n_seen, flush=True)
    with gzip.open(a.out, "wt") as fh:
        json.dump({"label": a.label, "dirs": a.dir.split(","), "n": len(rows), "rows": rows}, fh)
    print("saved", a.out, len(rows), "of", n_seen, flush=True)


if __name__ == "__main__":
    main()
