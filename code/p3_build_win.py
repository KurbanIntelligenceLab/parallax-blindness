"""P3 full-frame known-pose windows from TUM RGB-D and ETH3D SLAM (no crop): 8 frames, every `stride`-th frame, windows
started every `gap` frames (at most `max_win` per recording). Per window: meta.json (original RGB paths, intrinsics
and world-to-camera GT at the model resolution 518 x round(h 518 / w / 14) 14, integer pixel-centre convention) and
gt_depth.npz (GT depth resized with nearest neighbour to the model resolution, 0 = invalid). Frames without GT pose or
depth are skipped. Split: dev = the physical scenes of P2's dev set, test = the rest."""
import argparse, json, os
import numpy as np
import cv2
from real_tum import INTR, load_seq

R = "<project_root>"
DEV_TUM = {"freiburg1_desk", "freiburg1_desk2", "freiburg2_coke", "freiburg3_cabinet"}
DEV_ETH = ("cables", "table", "sfm_lab_room")


def calib(root):
    if "freiburg" in root:
        return INTR["freiburg" + root.split("freiburg")[1][0]]
    return tuple(float(v) for v in open(os.path.join(root, "calibration.txt")).read().split()[:4])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--stride", type=int, default=10)
    ap.add_argument("--gap", type=int, default=150)
    ap.add_argument("--max_win", type=int, default=4)
    a = ap.parse_args()
    roots = sorted(os.path.join(R, "data/tum", d) for d in os.listdir(os.path.join(R, "data/tum")) if d.startswith("rgbd_"))
    roots += sorted(os.path.join(R, "data/eth3d_slam", d) for d in os.listdir(os.path.join(R, "data/eth3d_slam"))
                    if not d.startswith("_") and os.path.exists(os.path.join(R, "data/eth3d_slam", d, "groundtruth.txt")))
    lists = {"dev": [], "test": []}
    for root in roots:
        name = os.path.basename(root)
        tum = name.startswith("rgbd_")
        tag = ("tum-" + name.replace("rgbd_dataset_", "")) if tum else ("eth-" + name)
        split = "dev" if (name.replace("rgbd_dataset_", "") in DEV_TUM if tum else name.startswith(DEV_ETH)) else "test"
        try:
            fr = load_seq(root)
        except Exception as e:
            print("skip", name, e); continue
        fx, fy, cx, cy = calib(root)
        h0, w0 = cv2.imread(fr[0]["rgb"]).shape[:2]
        W = 518; H = round(h0 * (W / w0) / 14) * 14
        sx, sy = W / w0, H / h0
        K = np.array([[fx * sx, 0, (cx + 0.5) * sx - 0.5], [0, fy * sy, (cy + 0.5) * sy - 0.5], [0, 0, 1]])
        span = (a.n - 1) * a.stride
        nw = 0
        for s0 in range(0, len(fr) - span, a.gap):
            if nw >= a.max_win:
                break
            idx = [s0 + k * a.stride for k in range(a.n)]
            D, w2c = [], []
            for i in idx:
                d = cv2.imread(fr[i]["depth"], cv2.IMREAD_UNCHANGED).astype(np.float32) / 5000.0
                D.append(cv2.resize(d, (W, H), interpolation=cv2.INTER_NEAREST))
                Rwc, C = fr[i]["R_wc"], fr[i]["C"]
                w2c.append(np.r_[np.c_[Rwc.T, -Rwc.T @ C], [[0, 0, 0, 1]]])
            D = np.stack(D)
            if (D > 0).mean() < 0.3:
                continue
            od = os.path.join(a.out, split, f"{tag}_{s0:05d}")
            os.makedirs(od, exist_ok=True)
            C = np.array([fr[i]["C"] for i in idx])
            json.dump({"paths": [fr[i]["rgb"] for i in idx], "K": K.tolist(), "w2c": np.stack(w2c).tolist(), "hw": [H, W],
                       "src": tag, "frames": idx, "split": split,
                       "baseline_over_depth": float(np.linalg.norm(C - C.mean(0), axis=1).max() / np.median(D[D > 0]))},
                      open(os.path.join(od, "meta.json"), "w"))
            np.savez_compressed(os.path.join(od, "gt_depth.npz"), depth=D.astype(np.float16))
            lists[split].append(od); nw += 1
        print(name, split, nw, (H, W), flush=True)
    for k, v in lists.items():
        open(os.path.join(a.out, f"{k}.txt"), "w").write("\n".join(v) + "\n")
        print(k, len(v))


if __name__ == "__main__":
    main()
