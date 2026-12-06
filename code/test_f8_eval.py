"""Unit tests for the F8 metrics in f8_eval.py (numpy only; run: python test_f8_eval.py).
1. depth_metrics equals eval_nonreg.depth_metrics (AbsRel, delta < 1.25 per view mean) on random depth with invalid pixels; the
   clamp diagnostics count relief_depth's 1e6 pixels and drop them from the no-clamp AbsRel.
2. pose_err equals refine_mc.pose_error's formula (rotation angle, signed translation-direction angle) on random cameras.
3. relief_q equals the harness q (plane_resid of 1/pred over plane_resid of 1/GT, central 80 %, GT > 0, pred > 0) and an exact
   plane in inverse depth has relief ~0 (q < 1e-6).
4. boot_paired: identical inputs give a zero difference and interval; a constant shift gives that shift.
"""
import numpy as np
import f8_eval as E
from a6_common import plane_resid, central_mask


def ref_depth_metrics(pred, gt, valid):                    # eval_nonreg.depth_metrics (copied: eval_nonreg imports the vggt path)
    s = np.median(gt[valid]) / np.median(pred[valid])
    absrel, d125 = [], []
    for p, g, m in zip(pred, gt, valid):
        p, g = s * p[m].astype(np.float64), g[m].astype(np.float64)
        r = np.maximum(p / g, g / p)
        absrel.append(np.mean(np.abs(p - g) / g)); d125.append(np.mean(r < 1.25))
    return float(np.mean(absrel)), float(np.mean(d125))


def test_depth_metrics():
    rng = np.random.default_rng(0)
    gt = rng.uniform(1, 5, (4, 40, 50)); gt[rng.random(gt.shape) < 0.2] = 0
    pred = gt * rng.uniform(0.8, 1.25, gt.shape) * 3.0 + 0.01
    valid = gt > 1e-4
    dm = E.depth_metrics(pred, gt, valid)
    a, d = ref_depth_metrics(pred, gt, valid)
    assert abs(dm["absrel_all"] - a) < 1e-12 and abs(dm["d125_all"] - d) < 1e-12
    pred2 = pred.copy(); pred2[1, :5, :5] = 1e6
    dm2 = E.depth_metrics(pred2, gt, valid)
    assert dm2["n_clamp"] == [0, 25, 0, 0] and dm2["absrel"][1] > 100 and dm2["absrel_noclamp"][1] < 1
    print("1 depth_metrics = eval_nonreg; clamp diagnostics: PASS")


def test_pose_err():
    import cv2
    rng = np.random.default_rng(1)
    for _ in range(50):
        R1 = cv2.Rodrigues(rng.normal(size=(3, 1)))[0]; R2 = cv2.Rodrigues(rng.normal(size=(3, 1)))[0]
        t1, t2 = rng.normal(size=3), rng.normal(size=3)
        er, et = E.pose_err(R1, t1, R2, t2)
        er_ref = np.degrees(np.arccos(np.clip((np.trace(R1 @ R2.T) - 1) / 2, -1, 1)))
        et_ref = np.degrees(np.arccos(np.clip(t1 @ t2 / np.linalg.norm(t1) / np.linalg.norm(t2), -1, 1)))
        assert abs(er - er_ref) < 1e-9 and abs(et - et_ref) < 1e-9
    assert np.isnan(E.pose_err(np.eye(3), np.zeros(3), np.eye(3), np.ones(3))[1])
    print("2 pose_err = refine_mc.pose_error: PASS")


def test_relief_q():
    rng = np.random.default_rng(2)
    h, w = 60, 80
    yy, xx = np.mgrid[0:h, 0:w]
    gt = 2.0 + 0.3 * np.sin(xx / 7.0) + 0.2 * np.cos(yy / 5.0); gt[rng.random(gt.shape) < 0.1] = 0
    pred = 1.0 / (0.4 + 0.001 * xx - 0.002 * yy)                      # exact plane in inverse depth
    r, rg, q = E.relief_q(pred, gt, 1e-9)
    m = central_mask(h, w) & (gt > 0) & (pred > 0)
    assert abs(rg - plane_resid(1 / gt, m)) < 1e-12 and q < 1e-6, (r, rg, q)
    pred2 = gt.copy(); pred2[gt == 0] = 1.0
    r2, rg2, q2 = E.relief_q(pred2, gt, 1e-9)
    assert abs(q2 - 1.0) < 1e-12
    print("3 relief_q = harness q, plane -> 0: PASS")


def test_boot():
    rng = np.random.default_rng(3)
    x = rng.random(200); g = rng.integers(0, 20, 200)
    b = E.boot_paired(x, x, g)
    assert b["diff"] == 0 and b["ci"] == [0.0, 0.0]
    b = E.boot_paired(x, x + 0.5, g)
    assert abs(b["diff"] - 0.5) < 1e-12 and abs(b["ci"][0] - 0.5) < 1e-9 and abs(b["ci"][1] - 0.5) < 1e-9
    print("4 boot_paired: PASS")


if __name__ == "__main__":
    test_depth_metrics(); test_pose_err(); test_relief_q(); test_boot()
    print("all tests PASS")
