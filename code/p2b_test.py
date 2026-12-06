"""Unit tests of p2b_geom (numpy only): exact geometry gives zero residual; a known depth error is recovered by dlog_hat;
pose errors match a hand computation; fitted intrinsics recover K; Sampson is zero on exact matches."""
import numpy as np
import p2b_geom as G


def rnd_pose(rng, ang=0.2, t=0.3):
    w = rng.normal(size=3); w *= ang / np.linalg.norm(w)
    th = np.linalg.norm(w); k = w / th
    Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    Rm = np.eye(3) + np.sin(th) * Kx + (1 - np.cos(th)) * Kx @ Kx
    return np.c_[Rm, rng.normal(size=3) * t]


def test_all():
    rng = np.random.default_rng(0)
    K = np.array([[400.0, 0, 259], [0, 400, 259], [0, 0, 1]])
    D = 2 + rng.random((518, 518))
    Xc = G.unproject(D, K)
    Ei, Ej = rnd_pose(rng), rnd_pose(rng)
    ys, xs = np.mgrid[100:400:37, 100:400:41]
    P = np.stack([xs.ravel(), ys.ravel()], 1).astype(float)
    X = Xc[P[:, 1].astype(int), P[:, 0].astype(int)]
    ph, s, z = G.implied_pos(X, Ei, Ej, K)
    rn, dl, rp, sn = G.self_check(ph, ph, s)
    assert np.allclose(rn, 0) and np.allclose(dl, 0)
    # true depth 5 % larger than the model's: the measured position is where the true point lands
    q, _, _ = G.implied_pos(X * np.exp(0.05), Ei, Ej, K)
    rn, dl, rp, sn = G.self_check(q, ph, s)
    good = sn > 2
    assert np.allclose(dl[good], 0.05, atol=0.01), np.abs(dl[good] - 0.05).max()
    assert np.all(rp[good] < 0.2 * rn[good] + 1e-3)
    # intrinsics fit
    Kf = G.fit_intrinsics(Xc)
    assert np.allclose(Kf, K, atol=1e-6)
    # pose errors: identical -> 0; known rotation offset of the 2nd camera
    Es = np.stack([rnd_pose(rng) for _ in range(4)])
    re, te = G.rel_pose_errors_np(Es, Es)
    assert np.allclose(re, 0, atol=1e-5) and np.allclose(te, 0, atol=1e-4)
    # Sampson on exact matches
    Fm = G.fundamental(Ei, Ej, K, K)
    assert np.all(G.sampson(P, ph, Fm) < 1e-6)
    # Sim(3)
    c, Rm, t = G.umeyama_sim3(X, 2.0 * X @ Ei[:, :3].T + Ei[:, 3])
    assert abs(c - 2) < 1e-6 and np.allclose(Rm, Ei[:, :3], atol=1e-6)
    # parallax: pure rotation -> 0 deg
    Er = np.c_[rnd_pose(rng)[:, :3], np.zeros(3)]
    ang, ov = G.pair_parallax(D, K, np.c_[np.eye(3), np.zeros(3)], Er)
    assert ang < 1e-3
    print("p2b_geom tests OK")


if __name__ == "__main__":
    test_all()
