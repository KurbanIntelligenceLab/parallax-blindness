"""P2 dev: sub-patch readouts from the stored 5x5 attention windows (p2_attn_corr.py --heads sel), against GT.
Variants: c3 (3x3 centroid, the default readout), c5 (5x5 centroid), lp (separable log-parabola on the 3x3 cross),
q2 (2-D quadratic fit to log attention over the 3x3 window, peak of the fitted surface, clipped to +-1 patch),
c3s (3x3 centroid of the sharpened map A^beta, beta 2). Reports median EPE, share < 3 px, and the residual to the
best homography for prints (pure noise) and scenes (noise + parallax), by s."""
import argparse, glob, os
import numpy as np
from p2_common import gt_corr, homography_residual, seq_info, PATCH


def readouts(win, arg, g=37):
    W = win.astype(np.float64)                                   # [S-1, P, 5, 5]
    ai, aj = (arg // g).astype(np.float64), (arg % g).astype(np.float64)
    d5 = np.arange(-2, 3, dtype=np.float64); d3 = d5[1:4]
    out = {}
    def cen(w, d):
        m = w.sum((-1, -2)) + 1e-12
        return (w.sum(-2) * d).sum(-1) / m, (w.sum(-1) * d).sum(-1) / m       # dj (x), di (y)
    W3 = W[..., 1:4, 1:4]
    out["c3"] = cen(W3, d3); out["c5"] = cen(W, d5); out["c3s"] = cen(W3 ** 2, d3)
    L = np.log(np.maximum(W3, 1e-8))
    def par(lm, l0, lp_):
        den = lm - 2 * l0 + lp_
        return np.clip(np.where(den < -1e-9, 0.5 * (lm - lp_) / np.where(den < -1e-9, den, -1), 0.0), -1, 1)
    out["lp"] = (par(L[..., 1, 0], L[..., 1, 1], L[..., 1, 2]), par(L[..., 0, 1], L[..., 1, 1], L[..., 2, 1]))
    # 2-D quadratic: l = a + b x + c y + d x^2 + e xy + f y^2 on the 3x3 grid (least squares, closed form via pinv)
    yy, xx = np.meshgrid(d3, d3, indexing="ij")
    A = np.stack([np.ones(9), xx.ravel(), yy.ravel(), xx.ravel() ** 2, (xx * yy).ravel(), yy.ravel() ** 2], 1)
    coef = L.reshape(*L.shape[:-2], 9) @ np.linalg.pinv(A).T
    b, c, dd, e, f = coef[..., 1], coef[..., 2], coef[..., 3], coef[..., 4], coef[..., 5]
    det = 4 * dd * f - e * e
    ok = (det > 1e-9) & (dd < 0)
    x = np.where(ok, (e * c - 2 * f * b) / np.where(ok, det, 1), 0.0); y = np.where(ok, (e * b - 2 * dd * c) / np.where(ok, det, 1), 0.0)
    out["q2"] = (np.clip(x, -1, 1), np.clip(y, -1, 1))
    res = {}
    for k, (dj, di) in out.items():
        res[k] = np.stack([(aj + dj) * PATCH + (PATCH - 1) / 2, (ai + di) * PATCH + (PATCH - 1) / 2], -1)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_dirs", nargs="+", required=True)
    a = ap.parse_args()
    for d in a.in_dirs:
        acc = {}
        for f in sorted(glob.glob(os.path.join(d, "*.npz"))):
            z = np.load(f, allow_pickle=True); sd = str(z["seq_dir"]); inf = seq_info(sd)
            _, K, xy0, xyk, val = gt_corr(sd)
            R = readouts(z["win5"][0], z["arg"][0])
            mass = z["mass"][0, 0].astype(np.float64); bwd = z["bwd"][0, 0]
            for name, pos in R.items():
                for k in range(len(xyk)):
                    v = val[k]
                    if v.sum() < 50:
                        continue
                    m = v & (mass[k] >= np.quantile(mass[k][v], 0.5)) & (bwd[k] <= 1)
                    e = np.linalg.norm(pos[k][m] - xyk[k][m], axis=1)
                    _, eh = homography_residual(xy0[m], pos[k][m])
                    acc.setdefault((name, inf["cls"], inf["s"]), []).append((np.median(e), (e < 3).mean(), np.nanmedian(eh)))
        print(f"== {os.path.basename(d)}")
        print("readout cls   s     epe  pc3  Hres")
        for (name, cls, s), v in sorted(acc.items()):
            v = np.array(v)
            print(f"{name:6s} {cls:5s} {s:<5.2f} {np.median(v[:, 0]):5.2f} {np.median(v[:, 1]):.2f} {np.median(v[:, 2]):5.2f}")


if __name__ == "__main__":
    main()
