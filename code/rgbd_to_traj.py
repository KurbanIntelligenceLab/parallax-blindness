"""Convert a real RGB-D sequence in TUM format (TUM RGB-D, ETH3D SLAM) to the trajectory layout of
hypersim_fetch_traj.py, so that gen_twins.py --type traj builds out-of-domain F1 twins from it (D1b):
scene = real frames, print = reference frame warped by the homography of the plane z = z_med.

Input: rgb.txt, depth.txt (or associated.txt), groundtruth.txt (timestamp tx ty tz qx qy qz qw,
camera-to-world pose of the colour camera's optical centre), depth PNG in 1/5000 m, intrinsics from
calibration.txt (ETH3D) or the published TUM values. Depth is registered to the colour camera in both
datasets. Output per kept frame: frame.XXXX.jpg (quality 95), frame.XXXX.z.npy (planar z in metres,
float16, NaN where the sensor gave no depth), and cams.json with OpenCV camera-from-world poses plus
the per-frame statistics the twin generator filters on. Frames without a ground-truth pose within
20 ms are dropped; every --step-th remaining frame is kept.

--undistort (TUM freiburg1/freiburg2, whose published RGB images are distorted): colour image
remapped with cv2.initUndistortRectifyMap(K, dist, None, K) + INTER_LINEAR (identical to cv2.undistort),
depth with the same map and INTER_NEAREST (no depth mixing across edges); K is kept. Pixels that map
outside the sensor become black / no-depth. freiburg3 images are already undistorted (no-op).
Default behaviour (no flag) is unchanged.
"""
import argparse, json, os
import numpy as np
import cv2
from scipy.spatial.transform import Rotation as Rot

TUM_INTR = {"freiburg1": (517.3, 516.5, 318.6, 255.3), "freiburg2": (520.9, 521.0, 325.1, 249.7),
            "freiburg3": (535.4, 539.2, 320.1, 247.6)}
# published RGB-camera distortion (k1 k2 p1 p2 k3), cvg.cit.tum.de/data/datasets/rgbd-dataset/file_formats
TUM_DIST = {"freiburg1": (0.2624, -0.9531, -0.0054, 0.0026, 1.1633), "freiburg2": (0.2312, -0.7849, -0.0033, -0.0001, 0.9172),
            "freiburg3": (0.0, 0.0, 0.0, 0.0, 0.0)}


def read_list(p):
    return [l.split() for l in open(p) if l.strip() and not l.startswith("#")]


def nearest(ts, t):
    j = int(np.searchsorted(ts, t))
    c = [k for k in (j - 1, j) if 0 <= k < len(ts)]
    return min(c, key=lambda k: abs(ts[k] - t))


def convert(seq_dir, out, name, step=2, max_dt=0.02, depth_scale=5000.0, undistort=False):
    if os.path.exists(os.path.join(seq_dir, "calibration.txt")):
        fx, fy, cx, cy = [float(x) for x in open(os.path.join(seq_dir, "calibration.txt")).read().split()[:4]]
        fr = None
    else:
        fr = [k for k in TUM_INTR if k in os.path.basename(seq_dir.rstrip("/"))][0]
        fx, fy, cx, cy = TUM_INTR[fr]
    maps = None                                                          # (map1, map2) built on the first frame
    if undistort:
        assert fr is not None, "--undistort needs a TUM sequence (published distortion); ETH3D calibration is pinhole"
        dist = np.array(TUM_DIST[fr], np.float64)
        undistort = bool(np.any(dist))
    rgb = read_list(os.path.join(seq_dir, "rgb.txt")); dep = read_list(os.path.join(seq_dir, "depth.txt"))
    gt = read_list(os.path.join(seq_dir, "groundtruth.txt"))
    dts = np.array([float(d[0]) for d in dep]); gts = np.array([float(g[0]) for g in gt])
    gtv = np.array([[float(v) for v in g[1:8]] for g in gt])
    d = os.path.join(out, name)
    os.makedirs(d, exist_ok=True)
    cams, kept = {}, 0
    for i, r in enumerate(rgb):
        t = float(r[0])
        jd = nearest(dts, t); jg = nearest(gts, t)
        if abs(dts[jd] - t) > max_dt or abs(gts[jg] - t) > max_dt:
            continue
        kept += 1
        if (kept - 1) % step:
            continue
        fid = len(cams)
        im = cv2.imread(os.path.join(seq_dir, r[1]))
        z = cv2.imread(os.path.join(seq_dir, dep[jd][1]), cv2.IMREAD_UNCHANGED).astype(np.float32) / depth_scale
        if undistort:
            if maps is None:
                Km = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])
                maps = cv2.initUndistortRectifyMap(Km, dist, None, Km, (im.shape[1], im.shape[0]), cv2.CV_32FC1)
            assert z.shape == im.shape[:2], "depth must be registered to the colour image"
            im = cv2.remap(im, maps[0], maps[1], cv2.INTER_LINEAR)
            z = cv2.remap(z, maps[0], maps[1], cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        z[z <= 0] = np.nan
        C = gtv[jg, :3]; R_wc = Rot.from_quat(gtv[jg, 3:7]).as_matrix()      # scalar-last (qx qy qz qw)
        cv2.imwrite(os.path.join(d, f"frame.{fid:04d}.jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 95])
        np.save(os.path.join(d, f"frame.{fid:04d}.z.npy"), z.astype(np.float16))
        R_cw = R_wc.T
        cams[fid] = {"R_cw": R_cw.tolist(), "t_cw": (-R_cw @ C).tolist(), "valid_frac": float(np.isfinite(z).mean()),
                     "rgb_mean": float(im.mean()), "rgb_std": float(im.std()), "z_med": float(np.nanmedian(z)) if np.isfinite(z).any() else 0.0,
                     "timestamp": t, "src_rgb": r[1]}
    json.dump({"scene": name, "K": [[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]], "source": os.path.abspath(seq_dir),
               "undistorted": bool(undistort), "frames": cams}, open(os.path.join(d, "cams.json"), "w"))
    return len(cams)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seqs", nargs="+", required=True, help="seq_dir=name pairs")
    ap.add_argument("--out", required=True)
    ap.add_argument("--step", type=int, default=2)
    ap.add_argument("--undistort", action="store_true", help="TUM fr1/fr2: undistort RGB (linear) and depth (nearest) with the published coefficients")
    a = ap.parse_args()
    for kv in a.seqs:
        sd, name = kv.split("=")
        print(name, convert(sd, a.out, name, a.step, undistort=a.undistort), flush=True)
