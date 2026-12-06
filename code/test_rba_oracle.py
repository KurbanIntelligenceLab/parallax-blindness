"""Unit tests for rba_oracle.py (numpy/cv2/scipy, no GPU; run: python test_rba_oracle.py).

Synthetic sequences: 3 frames of 1200 points on a 518 x 518 grid, a smooth model relief rho0 (inverse depth), cameras
x_k = R_k x_0 + t_k, the true frame-0 depth a member of refine_ba's relief family (lam_true = 1: the model is right, a
"scene"; lam_true = 0: a plane, a "print"), focal f0 * fs, correspondences + Gaussian px noise.
1. Parametrisations: Cams("ref").full is the identity; Cams("rot") / Cams("cam") give refine_ba.residuals exactly the
   full vector with the fixed rotations (and alpha * t_gt) inserted; solve_c(ref) == refine_ba.solve (same x, same cost).
2. Known-rotation null: with t = 0 the known-rotation misfit is at the noise level (< 0.2 px), also when the model
   focal is 37 % too short (the continuous oracle focal range covers it); with a 2 % baseline it exceeds the 0.8 px
   evidence threshold; a 0.2 deg gyro error about the optical axis alone raises it well above the noise level.
3. Gyro noise draw: gyro_rotations(.., 0) == GT; the error angle scales linearly with the level (paired draws).
   Gyro box (rotb): w = 0 gives the exact-gyro parametrisation and w is bounded by +-3 sd; the box null absorbs a 0.2 deg
   gyro error that the exact-gyro null reads as motion, equals it as sd -> 0, and still sees a 2 % baseline.
4. Oracles on a print at s = 0.01 with rotations that mimic translation: with GT rotation (and with GT cameras) the free
   lam is ~0, the gate is open and LR0 favours the plane; on a scene (lam_true 1) LR0 favours the model.
5. load_corr round trip: the compact corr format rebuilds refine_ba's data tuples bit-identically.
"""
import os, tempfile
import numpy as np
import cv2
import refine_ba as rb
import rba_oracle as ro

F0, C0, RES = 500.0, np.array([258.5, 258.5]), 518


def synth(lam_true, s=0.01, rot_deg=1.0, n=1200, noise=0.05, fs=1.05, seed=0):
    rng = np.random.default_rng(seed)
    p0 = np.c_[rng.integers(20, RES - 20, n), rng.integers(20, RES - 20, n)].astype(np.float64)
    u, v = (p0[:, 0] - C0[0]) / F0, (p0[:, 1] - C0[1]) / F0
    rho0 = 1.0 / (2.0 + 0.6 * np.sin(3 * u) * np.cos(2 * v) + 0.4 * u)       # model relief (inverse depth)
    A = np.c_[u, v, np.ones(n)]; pc = np.linalg.lstsq(A, rho0, rcond=None)[0]
    pip = A @ pc
    rho_true = (1 - lam_true) * pip + lam_true * rho0
    f = F0 * fs
    uu, vv = u * F0 / f, v * F0 / f                                        # normalised coordinates under the true focal
    rho_t = (1 - lam_true) * (pc[0] * uu + pc[1] * vv + pc[2]) + lam_true * rho0
    X = np.stack([uu / rho_t, vv / rho_t, 1 / rho_t], 1)
    zmed = float(np.median(X[:, 2]))
    data, pts, gt = [], [], []
    ax = np.array([0.2, 1.0, 0.1]); ax /= np.linalg.norm(ax)
    for k in (1, 2, 3):
        Rk = cv2.Rodrigues(ax * np.radians(rot_deg) * k / 3)[0]
        tk = s * zmed * k / 3 * np.array([-1.0, 0.2, 0.1])                   # mostly lateral: the case a rotation mimics
        Xk = X @ Rk.T + tk
        q = np.c_[f * Xk[:, 0] / Xk[:, 2] + C0[0], f * Xk[:, 1] / Xk[:, 2] + C0[1]] + rng.normal(0, noise, (n, 2))
        data.append((u, v, rho0, pip, q, F0, C0)); pts.append((p0, q)); gt.append((Rk, tk))
    rids = [np.minimum(2, (p0[:, 1] * 3 / RES).astype(int)) * 3 + np.minimum(2, (p0[:, 0] * 3 / RES).astype(int))] * 3
    return data, pts, gt, rids, rho_true


def test_parametrisations():
    data, pts, gt, rids, _ = synth(1.0)
    nf = 3
    rv = np.array([cv2.Rodrigues(g[0])[0].ravel() for g in gt]); t = np.array([g[1] for g in gt])
    head = np.array([0.7, 0.01, -0.02, np.log(1.03)])
    full = np.r_[head, np.c_[rv, t].ravel()]
    assert np.array_equal(ro.Cams("ref", nf).full(full), full)
    Cr = ro.Cams("rot", nf, rv=rv)
    assert np.allclose(rb.residuals(Cr.full(np.r_[head, t.ravel()]), data, nf, ro.PRI), rb.residuals(full, data, nf, ro.PRI), atol=0, rtol=0)
    tg = t / 3.0
    Cc = ro.Cams("cam", nf, rv=rv, tgt=tg)
    assert np.allclose(Cc.full(np.r_[head, np.log(3.0)]), full, atol=1e-12)
    K = 9; hk = np.r_[np.linspace(0.1, 0.9, K), head[1:]]
    fullk = np.r_[hk, np.c_[rv, t].ravel()]
    assert np.array_equal(ro._res_reg(np.r_[hk, t.ravel()], Cr, data, rids, nf, K, ro.PRI), rb.residuals_regions(fullk, data, rids, nf, K, ro.PRI))
    x0 = np.r_[1.0, 0, 0, 0, np.c_[rv * 0.9, t * 1.1].ravel()]
    a, b = ro.solve_c(ro.Cams("ref", nf), data, nf, x0, max_nfev=60), rb.solve(data, nf, x0, ro.PRI, max_nfev=60)
    assert np.array_equal(a.x, b.x) and a.cost == b.cost
    print("1 parametrisations: ok")


def test_known_rotation_null():
    data, pts, gt, _, _ = synth(0.0, s=0.0)
    e0 = [ro.rot_null(p0, q, F0, C0, g[0]) for (p0, q), g in zip(pts, gt)]
    assert max(e0) < 0.2, e0
    data, pts, gt, _, _ = synth(0.0, s=0.02)
    e2 = [ro.rot_null(p0, q, F0, C0, g[0]) for (p0, q), g in zip(pts, gt)]
    assert max(e2) > 0.8, e2
    unit = np.array([[0.3, 0.0, 1.0]] * 3)                                 # mostly about the optical axis: no focal can absorb it
    data, pts, gt, _, _ = synth(0.0, s=0.0)
    Rg = ro.gyro_rotations([g[0] for g in gt], unit, 0.2)
    eg = [ro.rot_null(p0, q, F0, C0, Rk) for (p0, q), Rk in zip(pts, Rg)]
    assert max(eg) > 0.3 and max(eg) > 3 * max(e0), eg
    data, pts, gt, _, _ = synth(0.0, s=0.0, fs=1.6, rot_deg=6.0)           # model focal 37 % too short: outside refine_ba's bounds
    ef = [ro.rot_null(p0, q, F0, C0, g[0]) for (p0, q), g in zip(pts, gt)]
    assert max(ef) < 0.2, ef
    print(f"2 known-rotation null: t=0 {max(e0):.3f}px, s=0.02 {max(e2):.2f}px, gyro 0.2deg alone {max(eg):.2f}px, "
          f"focal x1.6 at 6deg {max(ef):.3f}px: ok")


def test_gyro_draw():
    Rgt = [cv2.Rodrigues(np.array([[0.01], [0.02], [0.0]]))[0]] * 3
    unit = np.random.default_rng(1).normal(size=(3, 3))
    assert all(np.allclose(a, b) for a, b in zip(ro.gyro_rotations(Rgt, unit, 0.0), Rgt))
    ang = lambda Ra, Rb: np.degrees(np.linalg.norm(cv2.Rodrigues(Ra @ Rb.T)[0]))
    a1 = [ang(Rk, R0) for Rk, R0 in zip(ro.gyro_rotations(Rgt, unit, 0.05), Rgt)]
    a2 = [ang(Rk, R0) for Rk, R0 in zip(ro.gyro_rotations(Rgt, unit, 0.2), Rgt)]
    assert np.allclose(np.array(a2) / np.array(a1), 4.0, rtol=1e-6) and np.allclose(a1, 0.05 * np.linalg.norm(unit, axis=1), rtol=1e-6)
    print("3 gyro draw: ok")


def test_gyro_box():
    data, pts, gt, rids, _ = synth(0.0, s=0.0, seed=5)
    nf = 3
    Rgt = [g[0] for g in gt]
    unit = np.array([[0, 1.0, 0], [0.3, -1.0, 0.2], [0, 1.0, -0.5]])
    Rg = ro.gyro_rotations(Rgt, unit, 0.2)
    rv = np.array([cv2.Rodrigues(Rk)[0].ravel() for Rk in Rg]); t = np.zeros((nf, 3))
    head = np.array([0.4, 0.0, 0.0, 0.0])
    Cb = ro.Cams("rotb", nf, Rg=Rg, sd=np.radians(0.2))
    assert np.allclose(Cb.full(np.r_[head, np.zeros(3 * nf), t.ravel()]), ro.Cams("rot", nf, rv=rv).full(np.r_[head, t.ravel()]), atol=1e-12)
    assert np.allclose(Cb.hi[:3 * nf], 3 * np.radians(0.2)) and np.isinf(Cb.hi[3 * nf:]).all()
    # the gyro-box null absorbs a 0.2 deg gyro error (inside its 3-sigma box) that the exact-gyro null reads as motion,
    # equals the exact-gyro null as sd -> 0, and still sees a 2 % baseline that a free rotation would mostly absorb
    e_fix = [ro.rot_null(p0, q, F0, C0, Rk) for (p0, q), Rk in zip(pts, Rg)]
    e_box = [ro.rot_null(p0, q, F0, C0, Rk, box=3 * np.radians(0.2)) for (p0, q), Rk in zip(pts, Rg)]
    e_tiny = [ro.rot_null(p0, q, F0, C0, Rk, box=3 * np.radians(1e-5)) for (p0, q), Rk in zip(pts, Rg)]
    assert max(e_box) < 0.3 < max(e_fix) and np.allclose(e_tiny, e_fix, atol=0.02), (e_box, e_fix, e_tiny)
    data, pts, gt, rids, _ = synth(0.0, s=0.02, seed=5)
    Rg = ro.gyro_rotations([g[0] for g in gt], unit, 0.05)
    e_box2 = [ro.rot_null(p0, q, F0, C0, Rk, box=3 * np.radians(0.05)) for (p0, q), Rk in zip(pts, Rg)]
    from refine_ra import rotation_free_focal
    e_free = [rotation_free_focal(p0, q, F0, C0)[0] for p0, q in pts]
    assert max(e_box2) > 0.8 and max(e_box2) > 2 * max(e_free), (e_box2, e_free)
    print(f"3b gyro box: s=0 exact-gyro null {max(e_fix):.2f}px, box null {max(e_box):.2f}px; s=0.02 box(0.05) {max(e_box2):.2f}px vs free rotation {max(e_free):.2f}px: ok")


def test_oracles_small_s():
    for lam_true in (0.0, 1.0):
        data, pts, gt, rids, _ = synth(lam_true, s=0.01, rot_deg=1.5, seed=3)
        nf = 3
        rv = np.array([cv2.Rodrigues(g[0])[0].ravel() for g in gt]); tg = np.array([g[1] for g in gt])
        e_known = [ro.rot_null(p0, q, F0, C0, g[0]) for (p0, q), g in zip(pts, gt)]
        t_init = np.tile([-0.01, 0.0, 0.0], nf)                         # a weak translation guess (not GT)
        rr = ro.run_variant(ro.Cams("rot", nf, rv=rv), data, rids, nf, e_known, t_init, gt)
        rc = ro.run_variant(ro.Cams("cam", nf, rv=rv, tgt=tg), data, rids, nf, e_known, np.array([np.log(0.5)]), gt)
        for nm, r in (("rot0", rr), ("cam", rc)):
            assert r["ok"] and r["gate"], (nm, r)
            if lam_true == 0.0:
                assert abs(r["lam"]) < 0.15 and r["lr0"] > 0 and r["rmax"] < 0.3, (nm, r["lam"], r["lr0"], r["rmax"])
            else:
                assert abs(r["lam"] - 1) < 0.15 and r["lr0"] < 0, (nm, r["lam"], r["lr0"])
        print(f"4 lam_true={lam_true:g} s=0.01: rot0 lam {rr['lam']:.3f} LR0 {rr['lr0']:.0f} switch {rr['switch']} | "
              f"cam lam {rc['lam']:.3f} LR0 {rc['lr0']:.0f} alpha {rc['alpha']:.3f} switch {rc['switch']}: ok")


def test_load_corr_roundtrip():
    rng = np.random.default_rng(0)
    n = [900, 1000, 1100]; ih = iw = RES; f0 = 512.3; c = np.array([(iw - 1) / 2, (ih - 1) / 2])
    D0 = (2 + rng.random((ih, iw))).astype(np.float32)
    rho0 = 1.0 / np.maximum(D0.astype(np.float64), 1e-6)
    yy, xx = np.mgrid[0:ih, 0:iw]; U, V = (xx - c[0]) / f0, (yy - c[1]) / f0
    pc = np.array([0.01, -0.02, 0.4])
    P, FL, DP, ref = [], [], [], []
    for m in n:
        p0 = np.c_[rng.integers(0, iw, m), rng.integers(0, ih, m)].astype(np.float64)
        fl = rng.normal(0, 3, (ih, iw, 2)).astype(np.float32)
        xi, yi = p0[:, 0].astype(int), p0[:, 1].astype(int)
        q = p0 + fl[yi, xi].astype(np.float64); u, v = U[yi, xi], V[yi, xi]
        ref.append((u, v, rho0[yi, xi], pc[0] * u + pc[1] * v + pc[2], q))
        P.append(p0.astype(np.int16)); FL.append(fl[yi, xi]); DP.append(D0[yi, xi])
    with tempfile.TemporaryDirectory() as td:
        f = os.path.join(td, "x.npz")
        np.savez(f, seq_dir="/a/traj/print/s0.0100/tum-x_0001", key="k", f0=f0, c=c, hw=np.array([ih, iw]), pc=pc,
                 cam_model=np.zeros((3, 6)), n=np.array(n), p0=np.concatenate(P), fl=np.concatenate(FL), d0=np.concatenate(DP))
        _, _, f0b, cb, _, data, rids, pts = ro.load_corr(f)
    for (u, v, r0, pi, q), d in zip(ref, data):
        for a_, b_ in zip((u, v, r0, pi, q), d[:5]):
            assert np.array_equal(a_, b_)
    print("5 load_corr round trip: ok")


if __name__ == "__main__":
    test_parametrisations(); test_known_rotation_null(); test_gyro_draw(); test_gyro_box(); test_oracles_small_s(); test_load_corr_roundtrip()
    print("all tests passed")
