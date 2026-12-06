"""Real-data analogue of F1 on TUM RGB-D: flat poster scenes vs 3D-structure scenes.

For each sequence we pick reference frames and, for each target evidence level s, three more
frames whose camera centres lie at about s * z_med * k/3 (k = 1..3) from the reference camera
(z_med = median ground-truth depth of the reference frame). Frames are centre-cropped to a square
and written as 00..03.png; the reference ground-truth depth (metres) and intrinsics are stored.

Statistic (as F1): relative plane residual of predicted inverse depth in frame 0,
  r = std(1/z - plane fit) / mean(1/z),
which is ~0 for a flat poster and > 0 for 3D structure; it is invariant to the unknown global scale.
"""
import argparse, json, os
import numpy as np
import cv2
from scipy.spatial.transform import Rotation as Rot

INTR = {"freiburg1": (517.3, 516.5, 318.6, 255.3), "freiburg2": (520.9, 521.0, 325.1, 249.7),
        "freiburg3": (535.4, 539.2, 320.1, 247.6)}


def read_list(p):
    out = []
    for l in open(p):
        if l.startswith("#") or not l.strip():
            continue
        out.append(l.split())
    return out


def associate(a, b, max_dt=0.02):
    bt = np.array([float(x[0]) for x in b])
    res = []
    for x in a:
        t = float(x[0]); j = int(np.argmin(np.abs(bt - t)))
        if abs(bt[j] - t) < max_dt:
            res.append((x, b[j]))
    return res


def load_seq(root):
    rgb = read_list(os.path.join(root, "rgb.txt")); dep = read_list(os.path.join(root, "depth.txt"))
    gt = read_list(os.path.join(root, "groundtruth.txt"))
    pairs = associate(rgb, dep)
    gtt = np.array([float(g[0]) for g in gt]); gtv = np.array([[float(v) for v in g[1:8]] for g in gt])
    frames = []
    for r, d in pairs:
        t = float(r[0]); j = int(np.argmin(np.abs(gtt - t)))
        if abs(gtt[j] - t) > 0.02:
            continue
        C = gtv[j, :3]; q = gtv[j, 3:7]                   # camera centre, quaternion (x y z w), cam->world
        frames.append({"t": t, "rgb": os.path.join(root, r[1]), "depth": os.path.join(root, d[1]),
                       "C": C, "R_wc": Rot.from_quat(q).as_matrix()})
    return frames


def crop_square(img):
    h, w = img.shape[:2]; s = min(h, w); y0 = (h - s) // 2; x0 = (w - s) // 2
    return img[y0:y0 + s, x0:x0 + s], x0, y0


def build(root, out, levels, n_ref=20, n_frames=4, seed=0):
    rng = np.random.default_rng(seed)
    name = os.path.basename(root.rstrip("/")); cam = name.split("_")[2]
    fx, fy, cx, cy = INTR[cam]
    fr = load_seq(root)
    Cs = np.array([f["C"] for f in fr])
    refs = rng.choice(np.arange(len(fr) // 10, len(fr) - len(fr) // 10), size=n_ref, replace=False)
    made = []
    for s in levels:
        for i in refs:
            d0 = cv2.imread(fr[i]["depth"], cv2.IMREAD_UNCHANGED).astype(np.float32) / 5000.0
            z_med = float(np.median(d0[d0 > 0]))
            target = [s * z_med * k / (n_frames - 1) for k in range(1, n_frames)]
            # search forward then backward for frames at the target distances from the reference
            i = int(i); idx = [i]
            for tgt in target:
                dist = np.linalg.norm(Cs - Cs[i], axis=1)
                cand = np.argsort(np.abs(dist - tgt))
                j = next((c for c in cand if c not in idx and abs(c - i) < 300), None)
                idx.append(int(j))
            achieved = [float(np.linalg.norm(Cs[j] - Cs[i])) / z_med for j in idx[1:]]
            d = os.path.join(out, name, f"s{s:.3f}", f"ref{i:05d}")
            os.makedirs(d, exist_ok=True)
            for k, j in enumerate(idx):
                im, x0, y0 = crop_square(cv2.imread(fr[j]["rgb"]))
                cv2.imwrite(os.path.join(d, f"{k:02d}.png"), im)
            dc, x0, y0 = crop_square(d0)
            np.savez_compressed(os.path.join(d, "gt_depth_ref.npz"), depth=dc.astype(np.float16))
            json.dump({"family": "real_tum", "seq": name, "s_target": s, "s_achieved": achieved,
                       "frames": idx, "z_med": z_med, "K": [[fx, 0, cx - x0], [0, fy, cy - y0], [0, 0, 1]],
                       "flat": "nostructure" in name},
                      open(os.path.join(d, "meta.json"), "w"))
            made.append(d)
    return made


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tum_root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seqs", nargs="+", required=True)
    ap.add_argument("--n_ref", type=int, default=20)
    a = ap.parse_args()
    levels = [0.005, 0.01, 0.02, 0.04, 0.08, 0.16]
    allm = []
    for s in a.seqs:
        allm += build(os.path.join(a.tum_root, s), a.out, levels, a.n_ref)
    open(os.path.join(a.out, "list_real_tum.txt"), "w").write("\n".join(allm) + "\n")
    print(len(allm), "sequences")
