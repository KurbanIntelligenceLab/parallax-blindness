"""Unit tests for the N1/N2 metrics (exact synthetic geometry): multi-view consistency and the RAFT residual are 0 for a
consistent model output, the implied motion is resolution-independent, Umeyama recovers a Sim(3), the dispersion of a
similarity-transformed copy is 0, and the scale-free camera motion matches the GT definition. Run: python test_n1.py"""
import numpy as np
from scipy.spatial.transform import Rotation
from n1_infer import umeyama, dispersion
from n1_signals import mv_consistency, implied_518, residual_summary, model_motion


def scene(res=518, S=4, seed=0):
    """Slanted plane with a bump seen by S cameras; returns a run_models-format dict and the GT projector."""
    rng = np.random.default_rng(seed)
    f = 1.1 * res; c = (res - 1) / 2
    ys, xs = np.mgrid[0:res, 0:res].astype(np.float64)
    u, v = (xs - c) / f, (ys - c) / f
    rho = 0.5 + 0.1 * u + 0.05 * v + 0.15 * np.exp(-(u ** 2 + v ** 2) / 0.02)          # inverse depth of frame 0
    D0 = 1 / rho
    Rs = [np.eye(3)] + [Rotation.from_rotvec(rng.normal(0, 0.02, 3)).as_matrix() for _ in range(S - 1)]
    Cs = [np.zeros(3)] + [rng.normal(0, 0.05, 3) for _ in range(S - 1)]
    X = np.stack([u * D0, v * D0, D0], -1).reshape(-1, 3)                             # world = camera 0
    D = [D0]
    for k in range(1, S):
        Xk = (X - Cs[k]) @ Rs[k]
        xk = f * Xk[:, :2] / Xk[:, 2:3] + c
        Dk = np.full((res, res), np.nan)                                               # z-buffer splat of the surface
        ij = np.round(xk).astype(int); ok = (ij[:, 0] >= 0) & (ij[:, 0] < res) & (ij[:, 1] >= 0) & (ij[:, 1] < res)
        Dk[ij[ok, 1], ij[ok, 0]] = Xk[ok, 2]
        D.append(Dk)
    z = {"depth_z": np.stack(D).astype(np.float32), "conf": np.ones((S, res, res), np.float32),
         "cam_trans": np.stack(Cs).astype(np.float32), "cam_quats": np.stack([Rotation.from_matrix(R).as_quat() for R in Rs]).astype(np.float32),
         "focal_px": np.full(S, f)}
    return z, (X, Rs, Cs, f, c)


def test_mv_zero():
    z, _ = scene(res=128, S=2)
    z["depth_z"][1] = scene_dense(z)                                                   # dense, hole-free frame-1 depth
    assert mv_consistency(z) < 2e-3, mv_consistency(z)


def scene_dense(z):
    """Frame-1 depth by inverse warping the frame-0 plane-with-bump (fine sampling, nearest z)."""
    res = z["depth_z"].shape[1]
    from scipy.interpolate import griddata
    f = float(z["focal_px"][0]); c = (res - 1) / 2
    D0 = z["depth_z"][0].astype(np.float64)
    ys, xs = np.mgrid[0:res, 0:res].astype(np.float64)
    X = np.stack([(xs - c) / f * D0, (ys - c) / f * D0, D0], -1).reshape(-1, 3)
    R = Rotation.from_quat(z["cam_quats"][1]).as_matrix(); C = z["cam_trans"][1].astype(np.float64)
    Xk = (X - C) @ R; xk = f * Xk[:, :2] / Xk[:, 2:3] + c
    return griddata(xk, Xk[:, 2], (xs, ys), method="linear").astype(np.float32)


def test_residual_zero_and_resolution():
    for res in (518, 504):
        z, (X, Rs, Cs, f, c) = scene(res=res)
        sc = res / 518
        p0 = np.random.default_rng(1).uniform(20, 498, (300, 2))
        m = []
        for k in range(1, 4):
            xm = (p0 + 0.5) * sc - 0.5
            D0 = z["depth_z"][0].astype(np.float64)
            from p2_common import bilinear
            d = bilinear(D0, xm)
            Xc = np.c_[(xm - c) / f, np.ones(len(xm))] * d[:, None]
            Xk = (Xc - Cs[k]) @ Rs[k]; xk = f * Xk[:, :2] / Xk[:, 2:3] + c
            m.append((p0, (xk + 0.5) / sc - 0.5))
            assert np.nanmax(np.abs(implied_518(z, p0, k) - m[-1][1])) < 1e-6
        r, rr = residual_summary(z, m)
        assert r < 1e-6 and rr < 1e-6, (r, rr)
        # a one-pixel shift of every match gives a 1 px residual
        r1, _ = residual_summary(z, [(p, q + [1.0, 0.0]) for p, q in m])
        assert abs(r1 - 1) < 1e-6, r1


def test_umeyama_and_dispersion():
    z, _ = scene(res=128)
    rng = np.random.default_rng(3)
    A = rng.normal(size=(500, 3)); Rt = Rotation.from_rotvec([0.3, -0.2, 0.1]).as_matrix(); s, t = 2.5, np.array([1, -2, 0.5])
    s2, R2, t2 = umeyama(A, s * A @ Rt.T + t)
    assert abs(s2 - s) < 1e-9 and np.allclose(R2, Rt) and np.allclose(t2, t)
    # a similarity-transformed copy of the run (cameras moved, depth scaled) has zero dispersion
    o = {k: v.copy() for k, v in z.items()}
    o["depth_z"] = z["depth_z"] * 0.5
    Rw = Rotation.from_rotvec([0.1, 0.2, -0.3]); tw = np.array([0.3, 0.1, -0.2])
    o["cam_trans"] = (0.5 * z["cam_trans"].astype(np.float64) @ Rw.as_matrix().T + tw).astype(np.float32)
    o["cam_quats"] = np.stack([(Rw * Rotation.from_quat(q)).as_quat() for q in z["cam_quats"]]).astype(np.float32)
    d = dispersion(z, [o, o])
    assert d["dstd"] < 1e-5 and d["cdisp"] < 1e-5 and d["rdisp"] < 1e-2, d
    assert np.allclose(d["scales"], 2.0, rtol=1e-4), d["scales"]
    # a depth perturbation shows up
    o2 = {k: v.copy() for k, v in z.items()}; o2["depth_z"] = z["depth_z"] * np.exp(rng.normal(0, 0.05, z["depth_z"].shape)).astype(np.float32)
    assert dispersion(z, [o2])["dstd"] > 0.01


def test_model_motion():
    z, (X, Rs, Cs, f, c) = scene(res=128)
    t, rot = model_motion(z)
    D0 = z["depth_z"][0]; zmed = np.median(D0[np.isfinite(D0)])
    assert np.allclose(t, [np.linalg.norm(C) / zmed for C in Cs[1:]], rtol=1e-5)
    assert np.allclose(rot, [np.degrees(Rotation.from_matrix(R).magnitude()) for R in Rs[1:]], atol=1e-3)
    # scale-free: scaling depth and cameras together leaves t unchanged
    z2 = dict(z); z2["depth_z"] = z["depth_z"] * 3; z2["cam_trans"] = z["cam_trans"] * 3
    assert np.allclose(model_motion(z2)[0], t, rtol=1e-5)


if __name__ == "__main__":
    for n, fn in list(globals().items()):
        if n.startswith("test_"):
            fn(); print("ok", n)
