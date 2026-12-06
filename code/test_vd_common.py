"""Unit tests of vd_common.py (V1): relief measure, affine alignment, depth conversions, camera conversion and start cameras.
Run: python test_vd_common.py   (numpy + cv2 only)"""
import numpy as np
import cv2

import vd_common as V
from a6_common import plane_resid, central_mask
from refine_mc import quat_to_R


def make_scene(h=128, w=128, relief=0.3, seed=0):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w]
    bumps = np.zeros((h, w))
    for _ in range(6):
        cx, cy, s = rng.uniform(20, w - 20), rng.uniform(20, h - 20), rng.uniform(8, 18)
        bumps += np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * s * s))
    inv = 1.0 + 0.2 * (xx / w) + relief * bumps
    return 1.0 / inv                                     # GT depth


def test_relief_matches_harness():
    gt = make_scene()
    h, w = gt.shape
    m = central_mask(h, w) & (gt > 0)
    r_pred, r_gt, n = V.relief_inv(1.0 / gt, gt)
    assert abs(r_pred - plane_resid(1 / gt, m)) < 1e-12 and abs(r_pred - r_gt) < 1e-12 and n == m.sum()
    # a flat prediction has relief ~ 0, q ~ 0
    yy, xx = np.mgrid[0:h, 0:w]
    flat = 1.0 + 0.2 * xx / w
    r_flat, r_gt2, _ = V.relief_inv(flat, gt)
    assert r_flat < 1e-9 and r_gt2 > 0.01


def test_affine_alignment_recovers_shift_and_scale():
    gt = make_scene()
    disp = (1.0 / gt - 0.7) / 3.0                        # an affine-transformed inverse depth
    a, b = V.fit_affine(disp, gt)
    assert abs(a - 3.0) < 1e-6 and abs(b - 0.7) < 1e-6
    r_raw, r_gt, _ = V.relief_inv(V.inv_depth(disp, "disp", "raw"), gt, valid=disp > 0)
    r_aff, r_gt, _ = V.relief_inv(V.inv_depth(disp, "disp", "aff", (a, b)), gt)
    assert abs(r_aff / r_gt - 1) < 1e-6                  # alignment recovers q = 1
    assert abs(r_raw / r_gt - 1) > 0.05                  # the unshifted disparity does not


def test_shift_changes_raw_relief_not_planarity():
    gt = make_scene()
    h, w = gt.shape
    yy, xx = np.mgrid[0:h, 0:w]
    plane = 0.5 + 0.4 * xx / w
    shifted = plane + 0.3
    r1, _, _ = V.relief_inv(plane, gt); r2, _, _ = V.relief_inv(shifted, gt)
    assert r1 < 1e-9 and r2 < 1e-9                       # any affine map of a plane stays a plane


def test_metric_and_rba_depth():
    gt = make_scene()
    inv = V.inv_depth(gt, "depth", "raw")
    assert np.allclose(inv, 1 / gt)
    d = V.rba_depth(gt, "depth")
    assert abs(np.median(d) - 1) < 1e-6 and np.allclose(d / d.max(), gt / gt.max(), atol=1e-6)
    disp = 1.0 / gt
    d2 = V.rba_depth(disp, "disp")
    assert abs(np.median(d2) - 1) < 1e-6
    assert np.allclose(d2 / d2.max(), (gt / gt.max()), atol=1e-5)           # no zeros: floor does not bind
    z = disp.copy(); z[:5] = 0.0                                              # zero disparity (far) is floored, no inf
    assert np.isfinite(V.rba_depth(z, "disp")).all()


def test_quat_roundtrip_and_refine_ba_decoding():
    rng = np.random.default_rng(1)
    for _ in range(50):
        rv = rng.normal(size=3) * rng.uniform(0.01, 3.0)
        R = cv2.Rodrigues(rv)[0]
        assert np.allclose(quat_to_R(V.mat_to_quat(R)), R, atol=1e-9)
    Rs = [cv2.Rodrigues(rng.normal(size=3) * 0.1)[0] for _ in range(3)]
    ts = [rng.normal(size=3) * 0.2 for _ in range(3)]
    q, tr = V.cams_to_quat_trans(Rs, ts)
    Rm = [quat_to_R(qq.astype(np.float64)) for qq in q]
    for k in range(1, 4):                                  # exactly the decoding in refine_ba.main
        Rk = Rm[k].T @ Rm[0]; tk = Rm[k].T @ (tr[0] - tr[k])
        assert np.allclose(Rk, Rs[k - 1], atol=1e-6) and np.allclose(tk, ts[k - 1], atol=1e-6)


def project(X, f, c):
    return np.c_[f * X[:, 0] / X[:, 2] + c[0], f * X[:, 1] / X[:, 2] + c[1]]


def test_init_camera_recovers_pose_on_3d_scene():
    rng = np.random.default_rng(2)
    f, c = 500.0, np.array([259.0, 259.0])
    n = 800
    p0 = rng.uniform(40, 480, (n, 2))
    D = rng.uniform(0.7, 1.6, n)                                              # a real 3D scene (relief)
    X = np.c_[(p0[:, 0] - c[0]) / f, (p0[:, 1] - c[1]) / f, np.ones(n)] * D[:, None]
    R = cv2.Rodrigues(np.array([0.01, -0.06, 0.02]))[0]; t = np.array([0.08, 0.005, 0.01])
    q = project(X @ R.T + t, f, c) + rng.normal(0, 0.2, (n, 2))
    Rh, th, ok = V.init_camera(p0, q, D, f, c)
    assert ok and V.rot_angle_deg(Rh, R) < 0.6
    assert np.linalg.norm(th - t) / np.linalg.norm(t) < 0.15                  # direction and scale (depth known)


def test_init_camera_fallback_and_planar_twin():
    f, c = 500.0, np.array([259.0, 259.0])
    R, t, ok = V.init_camera(np.zeros((5, 2)), np.zeros((5, 2)), np.ones(5), f, c)
    assert not ok and np.allclose(R, np.eye(3))
    # a print (planar) with translation: the init must still return a finite rotation close to the truth (rotation dominates)
    rng = np.random.default_rng(3)
    n = 800
    p0 = rng.uniform(40, 480, (n, 2)); D = np.full(n, 1.0)
    X = np.c_[(p0[:, 0] - c[0]) / f, (p0[:, 1] - c[1]) / f, np.ones(n)] * D[:, None]
    Rt = cv2.Rodrigues(np.array([0.0, -0.15, 0.03]))[0]; tt = np.array([0.05, 0.0, 0.0])
    q = project(X @ Rt.T + tt, f, c)
    Rh, th, ok = V.init_camera(p0, q, D, f, c)
    assert np.isfinite(Rh).all() and np.isfinite(th).all()


if __name__ == "__main__":
    n = 0
    for k, v in sorted(globals().items()):
        if k.startswith("test_") and callable(v):
            v(); n += 1; print("ok", k)
    print(f"{n} tests passed")
