"""Unit tests for e1g_phone.py and e1g_fit.py (numpy/cv2/scipy, no GPU, no video; run: python test_e1g.py).

1. Axis maps: 24 proper signed permutations, the expected landscape map among them.
2. Gyro rotation convention: a positive rate about device x moves the image centre to the right (+u) under the expected map
   (= rotation about +y_cam); gyro_R (integ_rot) and the calibration's FastGyro agree; the clock offset shifts the interval.
3. Motion window: a bump over tremor is found, a short dip inside it is bridged, the tremor stays outside.
4. Calibration pieces: calib_cost recovers the focal from tracks of known rotations; fit_focal_visual recovers it from the
   images alone (rotations about two axes); fit_rot_visual recovers a rotation.
5. s estimators: rigid scene (known R): s = |t| / median depth within 1 %; plane: |t| / d within 2 %.
6. e1g_fit.outcome equals n3_gyro.sw on random records; fit_variants on a synthetic print at s = 0.02 (test_rba_oracle.synth)
   with the GT rotation as the gyro reading: gate open, free lam ~0, LR0 gyro > LR0 ref > 0, exact gyro flattens (at 1,200
   synthetic points LR0 stays below tau* = 5e4, so the gyro mode keeps); on a scene no variant flattens and LR0 < 0.
"""
import numpy as np
import cv2
from scipy.spatial.transform import Rotation as Rot
import e1g_phone as E
import e1g_fit as Fm


def test_axis_maps():
    M = E.axis_maps()
    assert len(M) == 24 and all(abs(np.linalg.det(m) - 1) < 1e-12 for m in M)
    assert len({m.tobytes() for m in M}) == 24 and any(np.array_equal(m, E.R_CD_EXPECTED) for m in M)
    print("1 axis maps: ok")


def _rec(w_dev, T=1.0, rate=100.0):
    t = np.arange(0, T + 1e-9, 1 / rate)
    return {"gt": t, "gw": np.tile(w_dev, (len(t), 1)), "ft": np.array([0.2, 0.7])}


def test_gyro_convention():
    rec = _rec([0.2, 0.0, 0.0])                                          # rad/s about device x
    R = E.gyro_R(rec, 0, 1, 0.0, E.R_CD_EXPECTED)
    rv = Rot.from_matrix(R).as_rotvec()
    assert np.allclose(rv, [0, 0.2 * 0.5, 0], atol=1e-9), rv           # +y_cam by 0.1 rad
    c = np.array([959.5, 539.5]); p = E.project_rot(c[None], R, 1300.0, c)[0]
    assert p[0] > c[0] + 100 and abs(p[1] - c[1]) < 1e-6, p            # image content moves right
    rec2 = _rec([0.05, -0.1, 0.03])
    rec2["gw"] = rec2["gw"] * (1 + np.sin(np.arange(len(rec2["gt"])) / 7.0))[:, None]
    fg = E.FastGyro(rec2["gt"], rec2["gw"])
    for d in (0.0, 0.013):
        Ra = E.gyro_R(rec2, 0, 1, d, E.R_CD_EXPECTED)
        Rb = E.R_CD_EXPECTED @ fg.D(0.2 + d, 0.7 + d)[0].T @ E.R_CD_EXPECTED.T
        assert np.degrees(Rot.from_matrix(Ra @ Rb.T).magnitude()) < 0.01
    print("2 gyro convention: ok")


def test_motion_window():
    rng = np.random.default_rng(0)
    v = np.abs(rng.normal(1.0, 0.3, 150))
    v[60:90] += 6.0; v[72:76] = 1.0                                     # motion with a 4-frame dip
    a, b, info = E.motion_window(v, 30.0)
    assert 56 <= a <= 61 and 88 <= b <= 93, (a, b)
    assert info["thr_px"] < 3.0
    print(f"3 motion window: frames {a}-{b} (true 60-90): ok")


def _tracks(f, c, Rs, n=300, seed=0):
    rng = np.random.default_rng(seed); out = []
    for R in Rs:
        p0 = np.c_[rng.uniform(100, 1820, n), rng.uniform(100, 980, n)]
        out.append((p0, E.project_rot(p0, R, f, c) + rng.normal(0, 0.2, (n, 2))))
    return out


def test_calibration_pieces():
    c = np.array([959.5, 539.5]); f = 1290.0
    Rs = [Rot.from_rotvec(np.radians([0.5 * k, 3.0 * k, 0.3 * k])).as_matrix() for k in (1, 2, 3)]
    tr = _tracks(f, c, Rs)
    fg, cost = E.calib_cost(tr, Rs, c)
    assert abs(fg - f) / f < 0.003, fg
    fv, Rv = E.fit_focal_visual(tr, c, 1400.0)
    assert abs(fv - f) / f < 0.02, fv
    Rr = E.fit_rot_visual(tr[2][0], tr[2][1], f, c)
    assert np.degrees(Rot.from_matrix(Rr @ Rs[2].T).magnitude()) < 0.01
    print(f"4 calibration pieces: f gyro {fg:.1f}, f visual {fv:.1f} (true {f}): ok")


def test_s_estimators():
    rng = np.random.default_rng(1); c = np.array([479.5, 269.5]); f = 640.0; n = 3000
    R = Rot.from_rotvec(np.radians([0.4, 2.0, -0.3])).as_matrix(); t = np.array([0.06, 0.01, 0.005])
    p0 = np.c_[rng.uniform(0, 960, n), rng.uniform(0, 540, n)]
    Z = rng.uniform(2.0, 6.0, n)
    X = np.c_[(p0 - c) / f, np.ones(n)] * Z[:, None]
    Xk = X @ R.T + t; p1 = Xk[:, :2] / Xk[:, 2:3] * f + c + rng.normal(0, 0.1, (n, 2))
    s, td = E.s_real(p0, p1, R, f, c)
    s_true = np.linalg.norm(t) / np.median(Z)
    assert abs(s - s_true) / s_true < 0.01 and td @ t > 0, (s, s_true)
    nrm = np.array([0.15, -0.05, 1.0]); nrm /= np.linalg.norm(nrm); d = 0.3
    x = np.c_[(p0 - c) / f, np.ones(n)]; Xp = x * (d / (x @ nrm))[:, None]
    tp = np.array([0.012, 0.002, 0.001])                                # 1.2 cm at 30 cm: s = 0.041
    Xk = Xp @ R.T + tp
    p1 = Xk[:, :2] / Xk[:, 2:3] * f + c + rng.normal(0, 0.1, (n, 2))
    sp, _ = E.s_plane(p0, p1, R, f, c)
    sp_true = np.linalg.norm(tp) / d
    assert abs(sp - sp_true) / sp_true < 0.02, (sp, sp_true)
    print(f"5 s estimators: rigid {s:.4f} (true {s_true:.4f}), plane {sp:.4f} (true {sp_true:.4f}): ok")


def test_fit_rule():
    import n3_gyro as G
    rng = np.random.default_rng(2)
    for _ in range(500):
        x = {"ok": True, "gate": bool(rng.random() < 0.7), "lr0": float(rng.normal(3e4, 4e4)), "lrm": float(rng.normal(1e4, 3e4)),
             "rmax": float(rng.choice([np.nan, rng.uniform(-0.5, 1.0)])), "evid": [bool(rng.random() < 0.5)] * 3}
        for tau in (5000.0, 5e4):
            assert (Fm.outcome(x, tau) == "switch") == G.sw({"var": {"v": x}}, "v", tau)
    from test_rba_oracle import synth, F0, C0
    for lam_true, want in ((0.0, True), (1.0, False)):
        data, pts, gt, rids, _ = synth(lam_true, s=0.02, rot_deg=1.5, seed=3)
        cam_model = np.array([np.r_[cv2.Rodrigues(g[0])[0].ravel() * 0.8, -0.005, 0.0, 0.0] for g in gt])   # a rough model camera
        var, dec, mvg = Fm.fit_variants(F0, C0, cam_model, data, rids, pts, [g[0] for g in gt])
        info = (lam_true, dec, {v: (var[v]["gate"], var[v]["lr0"], var[v]["rmax"]) for v in var})
        assert all(dec[v] == Fm.outcome(var[v], tau) for v, tau in Fm.VARIANTS.items())
        if want:                                                         # print: the gyro opens the gate and favours the plane
            assert var["gyro"]["gate"] and var["gyro_exact"]["gate"] and dec["gyro_exact"] == "switch", info
            assert abs(var["gyro"]["lam"]) < 0.15 and var["gyro"]["lr0"] > var["ref"]["lr0"] > 0, info
        else:                                                            # scene: nothing flattens
            assert all(d != "switch" for d in dec.values()) and var["gyro"]["lr0"] < 0, info
        print(f"6 lam_true={lam_true:g} s=0.02: {dec}; LR0 gyro {var['gyro']['lr0']:.0f}, exact {var['gyro_exact']['lr0']:.0f}, ref {var['ref']['lr0']:.0f}: ok")


if __name__ == "__main__":
    test_axis_maps(); test_gyro_convention(); test_motion_window(); test_calibration_pieces(); test_s_estimators(); test_fit_rule()
    print("test_e1g: 6 tests passed")
