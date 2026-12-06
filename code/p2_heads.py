"""P2 step 1: accuracy of VGGT's attention correspondences per (global layer, head) against GT correspondences.

Input: p2_attn_corr.py --heads all outputs (dev subset). Per sequence, frame pair 0 -> k, valid GT points:
  epe      end-point error (px) of the readout position
  pc7      share of points with EPE < 7 px (half a patch)
  par_r    parallax recovery: correlation between the readout's and the GT's residual to their own best homography
           (scene twins only; the part of the motion a plane cannot explain, which is what a print lacks)
Aggregated as medians over sequences, split by class (scene / print). Writes a JSON and prints the top heads.
"""
import argparse, glob, json, os
import numpy as np
from p2_common import gt_corr, homography_residual, seq_info
import cv2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_dir", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    files = sorted(glob.glob(os.path.join(a.in_dir, "*.npz")))
    rows = []
    for f in files:
        z = np.load(f, allow_pickle=True)
        sd = str(z["seq_dir"]); inf = seq_info(sd)
        _, K, xy0, xyk, val = gt_corr(sd)
        pos = z["pos"].astype(np.float64)              # [L, M, S-1, P, 2]
        L, M = pos.shape[:2]
        epe = np.full((L, M, len(xyk)), np.nan); pc7 = epe.copy(); par = epe.copy()
        for k in range(len(xyk)):
            v = val[k]
            if v.sum() < 50:
                continue
            e = np.linalg.norm(pos[:, :, k][:, :, v] - xyk[k][v], axis=-1)    # [L, M, n]
            epe[:, :, k] = np.median(e, -1); pc7[:, :, k] = (e < 7).mean(-1)
            if inf["cls"] == "scene" and inf["s"] > 0:
                Hg, _ = cv2.findHomography(xy0[v], xyk[k][v], 0)
                rg = xyk[k][v] - cv2.perspectiveTransform(xy0[v][:, None], Hg)[:, 0]
                if np.linalg.norm(rg, axis=1).mean() < 0.5:
                    continue
                for l in range(L):
                    for m in range(M):
                        p1 = pos[l, m, k][v]
                        H, _ = homography_residual(xy0[v], p1)
                        if H is None:
                            continue
                        ra = p1 - cv2.perspectiveTransform(xy0[v][:, None], H)[:, 0]
                        par[l, m, k] = np.corrcoef(ra.ravel(), rg.ravel())[0, 1]
        rows.append({"seq": sd, **inf, "epe": np.nanmean(epe, -1), "pc7": np.nanmean(pc7, -1), "par": np.nanmean(par, -1)})
    L, M = rows[0]["epe"].shape
    out = {"n_seq": len(rows), "L": L, "M": M, "layers": np.load(files[0])["layers"].tolist()}
    for cls in ("scene", "print"):
        R = [r for r in rows if r["cls"] == cls and r["s"] > 0]
        for key in ("epe", "pc7", "par"):
            out[f"{key}_{cls}"] = np.nanmedian(np.stack([r[key] for r in R]), 0).tolist()
    out["rows"] = [{k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in r.items()} for r in rows]
    json.dump(out, open(a.out, "w"))
    E = np.array(out["epe_scene"]); Pp = np.array(out["epe_print"]); C = np.array(out["par_scene"])
    print("layer | best head epe scene/print | head-mean epe scene/print | best par_r head")
    for l in range(L):
        h = int(np.nanargmin(E[l, :-1]))
        hp = int(np.nanargmax(np.nan_to_num(C[l, :-1], nan=-9)))
        print(f"{out['layers'][l]:2d} | h{h:02d} {E[l, h]:.1f}/{Pp[l, h]:.1f} | {E[l, -1]:.1f}/{Pp[l, -1]:.1f} | "
              f"h{hp:02d} r={C[l, hp]:.2f} (epe {E[l, hp]:.1f})")
    flat = [(E[l, m], out["layers"][l], m) for l in range(L) for m in range(M - 1) if np.isfinite(E[l, m])]
    print("top 15 heads by scene EPE:", [(f"{l}:{m}", round(e, 2), round(C[out['layers'].index(l), m], 2)) for e, l, m in sorted(flat)[:15]])


if __name__ == "__main__":
    main()
