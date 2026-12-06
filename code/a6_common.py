"""Shared helpers of the A6 real-flat evidence scripts (a6_flat_eval.py, a6_3dvi.py, ingest_captures.py).

No method code lives here. The frozen RBA-select rule (ops/LOG.md, 23 Oct 03:30) is only re-evaluated from the fields that
refine_ba.py --decision select --lr_thresh inf --regions 3 saved (the same arithmetic as rba_apply.py --rule region and
rba_test_eval.py), and the relief statistic is the harness one:

  r = relative plane residual of the inverse depth over the central 80 % (analyze_all.plane_resid / central_mask, copied so
      that the scripts also run without scipy, checked against analyze_all by test_a6_common.py);
  q = r_pred / max(r_gt, FLOOR). With FLOOR = 0.02 this is exactly the harness q (predicted relief over the GT relief of the
      scene twin) for every item whose GT relief reaches the near-planar threshold, and it continues the measure below that
      threshold, where the harness drops scene-side items. A surface is "reported as 3D" when q > 0.5.
  q_strict = r_pred / r_gt with the raw GT relief of a flat item (the harness formula applied to a flat scene; it divides by
      a few thousandths, so almost any relief counts as 3D); reported next to q for transparency.
"""
import numpy as np

FLOOR = 0.02                                   # near-planar threshold of the harness (harness_report --min_relief)
TAU, LAM_MAX, MIN_PTS = 5000.0, 0.3, 100       # frozen RBA-select rule: LR0 > tau, max region gain < lam_max, regions >= 100 points


def plane_resid(inv, mask):
    h, w = inv.shape
    yy, xx = np.mgrid[0:h, 0:w]
    A = np.c_[xx[mask], yy[mask], np.ones(mask.sum())]
    d = inv[mask] / np.mean(inv[mask])
    coef, *_ = np.linalg.lstsq(A, d, rcond=None)
    return float(np.std(d - A @ coef))


def central_mask(h, w, frac=0.8):
    m = np.zeros((h, w), bool)
    y0, x0 = int(h * (1 - frac) / 2), int(w * (1 - frac) / 2)
    m[y0:h - y0, x0:w - x0] = True
    return m


def seq_key(sd):
    """File name stem of run_models.py / refine_ba.py outputs for a sequence directory."""
    return sd.rstrip("/").replace("/", "__")[-180:]


def rule_record(z):
    """The decision-free RBA fields of one sequence and the frozen rule's outcome.

    z: dict-like npz of refine_ba.py --decision select --lr_thresh inf --regions 3 (or z=None: no output file).
    Returns dict: gate, lr0, lrm, rmax, rot (max pure-rotation misfit over frames, px), fit (median per-frame fit error of the
    best free fit, px), evid (a frame carries translation evidence), n_flow, outcome and switch (the frozen rule fires).
    outcome: 'switch' | 'keep_lr' (gate open, LR test does not reject the model's relief at tau, or flat is not the best
    alternative) | 'keep_region' (LR passes, some region with >= 100 points keeps a gain >= lam_max) | 'poor_fit' (translation
    evidence present but the relief family fits worse than 1.5 px: abstain) | 'no_evidence' (rotation explains the motion as
    well as the joint fit: no translation evidence, abstain) | 'single_frame' | 'missing'."""
    if z is None:
        return {"outcome": "missing", "switch": False, "gate": 0}
    if "rba_hyp" not in z:
        return {"outcome": "single_frame", "switch": False, "gate": 0}
    h = np.asarray(z["rba_hyp"], float); rg = np.asarray(z["rba_regions"], float); info = np.asarray(z["rba_info"], float)
    ok = rg[:, 1] >= MIN_PTS
    gate = int(z["rba_gate"])
    lr0, lrm = float(h[5]), float(h[6])
    rmax = float(np.max(rg[ok, 0])) if ok.any() else float("nan")
    rec = {"gate": gate, "lr0": lr0, "lrm": lrm, "rmax": rmax, "rot": float(np.max(info[:, 1])), "fit": float(np.median(info[:, 2])),
           "evid": int(np.any(info[:, 3] > 0.5)), "n_flow": int(len(info)), "sigma": float(h[4])}
    lr_ok = lr0 > TAU and lr0 >= lrm
    reg_ok = bool(ok.any() and rmax < LAM_MAX)
    rec["switch"] = bool(gate and lr_ok and reg_ok)
    if gate:
        rec["outcome"] = "switch" if rec["switch"] else ("keep_lr" if not lr_ok else "keep_region")
    else:
        rec["outcome"] = "poor_fit" if rec["evid"] else "no_evidence"
    return rec


def relief(depth, gt_inv=None, mask=None, floor=FLOOR):
    """Relative plane residual of the inverse depth of one predicted depth map (pred > 0, central 80 % unless a mask is given)
    and, with gt_inv (GT inverse depth or disparity on the same grid), of the GT over the same pixels. Returns (r_pred, r_gt, n)."""
    h, w = depth.shape
    m = (central_mask(h, w) if mask is None else mask) & (depth > 0)
    if gt_inv is not None:
        m = m & (gt_inv > 0)
    if m.sum() < 100:
        return float("nan"), float("nan"), int(m.sum())
    r = plane_resid(1.0 / depth, m)
    rg = plane_resid(gt_inv, m) if gt_inv is not None else float("nan")
    return r, rg, int(m.sum())


def q_reported(r_pred, r_gt, floor=FLOOR):
    """(q, q_strict): predicted relief over the GT relief floored at the near-planar threshold; and over the raw GT relief."""
    return r_pred / max(r_gt, floor), r_pred / max(r_gt, 1e-9)


def boot_ci(vals, groups=None, stat=np.mean, n_boot=2000, seed=0):
    """Percentile 95 % interval of stat(vals) with resampling of groups (clusters) when given, else of the values."""
    v = np.asarray(vals, float)
    keep = ~np.isnan(v)
    v = v[keep]
    if len(v) == 0:
        return [float("nan"), float("nan")]
    rng = np.random.default_rng(seed)
    if groups is None:
        draws = [stat(v[rng.integers(0, len(v), len(v))]) for _ in range(n_boot)]
    else:
        g = np.asarray(groups)[keep]
        ug = sorted(set(g.tolist()))
        idx = {u: np.nonzero(g == u)[0] for u in ug}
        draws = []
        for _ in range(n_boot):
            pick = rng.integers(0, len(ug), len(ug))
            draws.append(stat(np.concatenate([v[idx[ug[i]]] for i in pick])))
    return [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))]
