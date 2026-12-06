"""Decision statistics, sensitivity (d') and psychometric summaries.

Each family defines a continuous decision statistic t per trial, signed so that t > 0 means the
model reported the PRIOR-FAVOURED / class-A interpretation:
  F1 (scene vs flat print): t = relief ratio q in [0, ~1]; q ~ 1 = 3D answer, q ~ 0 = flat answer.
  F2 (dome vs bowl):         t = corr(predicted depth at dots, dome depth pattern); > 0 = dome.
  F3 (convex vs hollow face): t = corr(predicted depth on face, convex depth pattern); > 0 = convex.

Sensitivity at each evidence level s: d' = sqrt(2) * Phi^-1(AUC) between the two classes, which is
criterion-free (equal-variance Gaussian assumption). Bias is reported separately as the fraction of
prior-favoured answers on incongruent trials. Efficiency: eta(s) = (d'_model / d'_ideal)^2.
"""
import numpy as np
from scipy.stats import norm, rankdata


def sample_bilinear(img, uv):
    img = np.asarray(img).reshape(img.shape[0], img.shape[1])
    h, w = img.shape
    u = np.clip(uv[:, 0] - 0.5, 0, w - 1.001); v = np.clip(uv[:, 1] - 0.5, 0, h - 1.001)
    u0, v0 = np.floor(u).astype(int), np.floor(v).astype(int)
    du, dv = u - u0, v - v0
    return ((1 - du) * (1 - dv) * img[v0, u0] + du * (1 - dv) * img[v0, u0 + 1]
            + (1 - du) * dv * img[v0 + 1, u0] + du * dv * img[v0 + 1, u0 + 1])


def corr(a, b):
    a = a - a.mean(); b = b - b.mean()
    den = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / den) if den > 0 else 0.0


def stat_f2(depth0, uv0, dome_pattern, stim_res=518):
    """depth0: predicted z-depth of frame 0 at model resolution; uv0: dot pixels at stimulus res."""
    s = depth0.shape[1] / stim_res
    z = sample_bilinear(depth0, uv0 * s)
    return corr(z, np.asarray(dome_pattern))


def relief_ratio(inv_depth, mask, ref_inv_depth):
    """Plane-residual of inverse depth (a plane is affine in inverse depth), relative to the
    plane-residual of the 3D scene's inverse depth. Both normalised by their mean so the
    unknown global scale of the prediction cancels."""
    h, w = inv_depth.shape
    yy, xx = np.mgrid[0:h, 0:w]
    A = np.c_[xx[mask], yy[mask], np.ones(mask.sum())]
    def resid(d):
        d = d[mask] / d[mask].mean()
        coef, *_ = np.linalg.lstsq(A, d, rcond=None)
        return np.std(d - A @ coef)
    return float(resid(inv_depth) / max(resid(ref_inv_depth), 1e-9))


def auc(pos, neg):
    """P(t_pos > t_neg) via ranks (ties count half)."""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    r = rankdata(np.r_[pos, neg])
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def dprime_from_auc(a, n_pos, n_neg):
    eps = 0.5 / max(n_pos, n_neg)                       # avoid infinite d' at AUC 0 or 1
    return float(np.sqrt(2) * norm.ppf(np.clip(a, eps, 1 - eps)))


def bootstrap_dprime(pos, neg, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    pos, neg = np.asarray(pos), np.asarray(neg)
    ds = [dprime_from_auc(auc(rng.choice(pos, len(pos)), rng.choice(neg, len(neg))), len(pos), len(neg))
          for _ in range(n_boot)]
    return np.percentile(ds, [2.5, 97.5])


def threshold_at(svals, dvals, target=1.0, log=True):
    """Evidence level where d' first crosses `target` (linear interpolation in log s)."""
    s = np.log(np.asarray(svals, float)) if log else np.asarray(svals, float)
    d = np.asarray(dvals, float)
    for i in range(1, len(s)):
        if d[i - 1] < target <= d[i]:
            x = s[i - 1] + (target - d[i - 1]) * (s[i] - s[i - 1]) / (d[i] - d[i - 1])
            return float(np.exp(x) if log else x)
    return float("nan")
