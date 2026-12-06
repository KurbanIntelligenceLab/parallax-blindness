"""P6 (CPU): per-frame degradation statistics of RealX3D (data_4) pairs, to see whether the degradation varies from
frame to frame within a sequence (the precondition for frame weighting).

RealX3D data_4/{condition}/{scene}: train/ = degraded (LQ) frames, val/ = their clean (GT) counterparts at identical
poses (transforms_train.json and transforms_val.json hold the same matrices), test/ = held-out clean views. Which of
train / val is the LQ split is decided per scene from the data (the split with the lower mean sharpness or brightness
is LQ) and reported.

Per frame, on the model input scale (grey image resized to width 518, INTER_AREA):
  lap      variance of the Laplacian (sharpness; low = blurred)
  bright   mean grey level (0..1)
  noise    Immerkaer's fast noise sigma (0..1 scale)
  psnr     PSNR of the LQ frame against its GT counterpart (pair severity; LQ only)
  ssim     mean SSIM (7x7 box windows) LQ vs GT
Usage: p6_degr_stats.py --root $S/p6/realx3d/x --out F.json
"""
import argparse, glob, json, os
import numpy as np
import cv2


def grey518(path):
    im = cv2.imread(path, cv2.IMREAD_COLOR)
    h, w = im.shape[:2]
    im = cv2.resize(im, (518, round(h * 518 / w)), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float64) / 255.0


def lap_var(g):
    return float(cv2.Laplacian(g, cv2.CV_64F, ksize=3).var())


def noise_sigma(g):
    """Immerkaer (1996): sigma = sqrt(pi/2) / (6 (W-2)(H-2)) * sum |I * M|."""
    M = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float64)
    r = cv2.filter2D(g, cv2.CV_64F, M)[1:-1, 1:-1]
    return float(np.sqrt(np.pi / 2) * np.abs(r).sum() / (6.0 * r.size))


def ssim(a, b, k=7):
    C1, C2 = 0.01 ** 2, 0.03 ** 2
    mu_a, mu_b = cv2.blur(a, (k, k)), cv2.blur(b, (k, k))
    saa = cv2.blur(a * a, (k, k)) - mu_a ** 2
    sbb = cv2.blur(b * b, (k, k)) - mu_b ** 2
    sab = cv2.blur(a * b, (k, k)) - mu_a * mu_b
    m = ((2 * mu_a * mu_b + C1) * (2 * sab + C2)) / ((mu_a ** 2 + mu_b ** 2 + C1) * (saa + sbb + C2))
    return float(m.mean())


def frame_stats(g):
    return {"lap": lap_var(g), "bright": float(g.mean()), "noise": noise_sigma(g)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = {}
    for cdir in sorted(glob.glob(os.path.join(a.root, "*"))):
        cond = os.path.basename(cdir)
        for sdir in sorted(glob.glob(os.path.join(cdir, "*"))):
            sc = os.path.basename(sdir)
            tr = json.load(open(os.path.join(sdir, "transforms_train.json")))["frames"]
            va = json.load(open(os.path.join(sdir, "transforms_val.json")))["frames"]
            assert len(tr) == len(va)
            same = max(float(np.abs(np.array(x["transform_matrix"]) - np.array(y["transform_matrix"])).max())
                       for x, y in zip(tr, va))
            rows = []
            for x, y in zip(tr, va):
                gt_, gv = grey518(os.path.join(sdir, x["file_path"])), grey518(os.path.join(sdir, y["file_path"]))
                st, sv = frame_stats(gt_), frame_stats(gv)
                rows.append({"name": os.path.basename(x["file_path"]), "train": st, "val": sv,
                             "pair_mse": float(((gt_ - gv) ** 2).mean()), "pair_ssim": ssim(gt_, gv)})
            # LQ split: lower mean sharpness (blur) or brightness (low light)
            key = "bright" if cond == "lowlight" else "lap"
            mt = np.mean([r["train"][key] for r in rows]); mv = np.mean([r["val"][key] for r in rows])
            lq = "train" if mt < mv else "val"
            for r in rows:
                r["psnr"] = float(10 * np.log10(1.0 / max(r["pair_mse"], 1e-12)))
            out[f"{cond}/{sc}"] = {"cond": cond, "scene": sc, "lq_split": lq, "pose_maxdiff": same, "n": len(rows),
                                   "rows": rows}
            ps = np.array([r["psnr"] for r in rows]); lq_l = np.array([r[lq]["lap"] for r in rows])
            gt_l = np.array([r["val" if lq == "train" else "train"]["lap"] for r in rows])
            print(f"{cond:15s} {sc:12s} n={len(rows):2d} lq={lq:5s} psnr {ps.mean():5.1f}+-{ps.std():4.1f} "
                  f"[{ps.min():5.1f},{ps.max():5.1f}]  lapratio LQ/GT med {np.median(lq_l / gt_l):.3f} "
                  f"iqr [{np.percentile(lq_l / gt_l, 25):.3f},{np.percentile(lq_l / gt_l, 75):.3f}]", flush=True)
    json.dump(out, open(a.out, "w"))


if __name__ == "__main__":
    main()
