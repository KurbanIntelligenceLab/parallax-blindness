"""Real-data check on the 3D Visual Illusion real test set (Yao et al., NeurIPS 2025; Apache-2.0).

Each test scene has rectified ZED stereo (left/right), ground-truth disparity (L515, PFM) and an
illusion mask (a flat picture/poster/screen that depicts 3D content). For each scene and frame we
build two inputs from a square crop centred on the illusion region:
  mono   : [left]           (no parallax, s = 0)
  stereo : [left, right]    (s = baseline / depth = disparity / focal, ~0.03-0.1)
Statistic (as F1): relative plane residual of predicted inverse depth inside the illusion mask
(a flat surface gives ~0; a hallucinated 3D relief gives > 0), and the same for ground truth.
"""
import argparse, glob, json, os, re
import numpy as np
import cv2


def read_pfm(path):
    with open(path, "rb") as f:
        header = f.readline().decode().strip()
        color = header == "PF"
        w, h = map(int, re.findall(r"\d+", f.readline().decode())[:2])
        scale = float(f.readline().decode().strip())
        data = np.fromfile(f, "<f4" if scale < 0 else ">f4")
    data = data.reshape(h, w, 3) if color else data.reshape(h, w)
    return np.flipud(data).astype(np.float32)


def build(root, out, size=1024, frames=(0,)):
    made = []
    for scene in sorted(os.listdir(os.path.join(root, "left"))):
        for fi in frames:
            fn = f"frame_{fi:04d}"
            L = cv2.imread(os.path.join(root, "left", scene, fn + ".png"))
            R = cv2.imread(os.path.join(root, "right", scene, fn + ".png"))
            mp = os.path.join(root, "mask", scene, fn + ".jpg")
            dp = os.path.join(root, "disp", scene, fn + ".pfm")
            if L is None or R is None or not os.path.exists(mp) or not os.path.exists(dp):
                continue
            M = cv2.imread(mp, cv2.IMREAD_GRAYSCALE) > 127
            D = read_pfm(dp)
            if M.sum() < 500:
                continue
            h, w = M.shape
            side = min(h, w, size)
            ys, xs = np.nonzero(M)
            cy, cx = int(np.median(ys)), int(np.median(xs))
            y0 = int(np.clip(cy - side // 2, 0, h - side)); x0 = int(np.clip(cx - side // 2, 0, w - side))
            crop = lambda a: a[y0:y0 + side, x0:x0 + side]
            dvals = crop(D)[crop(M) & (crop(D) > 0)]
            for mode, imgs in [("mono", [L]), ("stereo", [L, R])]:
                d = os.path.join(out, mode, f"{scene}_{fn}")
                os.makedirs(d, exist_ok=True)
                for k, im in enumerate(imgs):
                    cv2.imwrite(os.path.join(d, f"{k:02d}.png"), crop(im))
                np.savez_compressed(os.path.join(d, "gt.npz"), disp=crop(D).astype(np.float32), mask=crop(M))
                json.dump({"family": "real_illusion", "scene": scene, "frame": fi, "mode": mode,
                           "category": scene.split("_")[0], "crop": [int(y0), int(x0), int(side)],
                           "median_disp_px": float(np.median(dvals)) if len(dvals) else None},
                          open(os.path.join(d, "meta.json"), "w"))
                made.append(d)
    return made


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help=".../real/test")
    ap.add_argument("--out", required=True)
    ap.add_argument("--calib_fx", type=float, default=1543.5)   # ZED left fx (calib/ZED_calib.yaml, RAW 1080p)
    a = ap.parse_args()
    made = build(a.root, a.out)
    open(os.path.join(a.out, "list_illusion.txt"), "w").write("\n".join(made) + "\n")
    print(len(made), "sequences")
