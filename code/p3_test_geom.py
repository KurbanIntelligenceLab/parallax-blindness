"""Unit tests for p3_episteer geometry and bias (CPU): GT matches lie on their epipolar segments, pure rotation collapses
the segment to the H_inf point, the bias layout leaves same-view and special-token entries at zero, and the pi3
intrinsics fit recovers a known K."""
import numpy as np
import torch
from p3_episteer import seg_dist, match_dist, build_bias, intrinsics_from_local_points, umeyama_scale, PATCH, N_SPECIAL


def rot(ax, deg):
    a = np.deg2rad(deg); c, s = np.cos(a), np.sin(a)
    return {"x": np.array([[1, 0, 0], [0, c, -s], [0, s, c]]), "y": np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])}[ax]


def main():
    torch.manual_seed(0); rng = np.random.default_rng(0)
    gh, gw = 6, 8; P = gh * gw
    K = np.array([[60.0, 0, gw * PATCH / 2 - 0.5], [0, 60.0, gh * PATCH / 2 - 0.5], [0, 0, 1]])
    w2c = []
    for k in range(3):
        R = rot("y", 8 * k) @ rot("x", -4 * k)
        C = np.array([0.3 * k, 0.05 * k, -0.1 * k])
        w2c.append(np.r_[np.c_[R, -R @ C], [[0, 0, 0, 1]]])
    w2c = np.stack(w2c); Ks = np.stack([K] * 3)
    Kt, Et = torch.tensor(Ks), torch.tensor(w2c)
    D = torch.tensor(rng.uniform(2, 6, size=(3, P)))
    d_epi = seg_dist(Kt, Et, gh, gw, off=6.5)
    d_m = match_dist(Kt, Et, D, gh, gw, off=6.5)
    # the key patch nearest to the GT match must be within 0.71 patch of the epipolar segment
    for i in range(3):
        for j in range(3):
            if i == j:
                continue
            q = d_m[i, :, j].argmin(-1)                       # nearest key patch to the match
            vis = d_m[i, :, j].min(-1).values < 0.71
            e = d_epi[i, torch.arange(P), j, q][vis]
            assert vis.sum() > 5 and (e <= d_m[i, torch.arange(P), j, q][vis] + 1e-4).all(), (i, j, e.max())
    # pure rotation: segment = point H_inf x
    Er = Et.clone(); Er[:, :3, 3] = 0
    d_r = seg_dist(Kt, Er, gh, gw, off=6.5)
    xy = torch.stack(torch.meshgrid(torch.arange(gh), torch.arange(gw), indexing="ij"), -1).reshape(-1, 2).flip(-1).double() * PATCH + 6.5
    Hinf = Kt[1] @ Er[1, :3, :3] @ Er[0, :3, :3].T @ torch.linalg.inv(Kt[0])
    p = torch.cat([xy, torch.ones(P, 1, dtype=torch.float64)], 1) @ Hinf.T; p = p[:, :2] / p[:, 2:]
    ref = (p[:, None] - xy[None]).norm(dim=-1) / PATCH
    assert torch.allclose(d_r[0, :, 1].double(), ref.clamp_max(64), atol=1e-3), (d_r[0, :, 1] - ref).abs().max()
    # bias layout
    b = build_bias(d_epi, 2.0, torch.float32)[0, 0]
    T = N_SPECIAL + P
    assert b.shape == (3 * T, 3 * T) and b.stride(0) % 16 == 0
    for i in range(3):
        assert (b[i * T:(i + 1) * T, i * T:(i + 1) * T] == 0).all()
        assert (b[i * T:i * T + N_SPECIAL] == 0).all() and (b[:, i * T:i * T + N_SPECIAL] == 0).all()
    ref = -(d_epi[0, 3, 1, 5] ** 2) / 8
    assert abs(b[N_SPECIAL + 3, T + N_SPECIAL + 5] - ref) < 1e-5
    assert (build_bias(d_epi, 1e9, torch.bfloat16).abs() < 1e-12).all()
    # intrinsics fit
    H, W = 30, 40
    v, u = torch.meshgrid(torch.arange(H, dtype=torch.float64), torch.arange(W, dtype=torch.float64), indexing="ij")
    Z = 1 + torch.rand(H, W, dtype=torch.float64)
    lp = torch.stack([(u - 19.3) / 33.0 * Z, (v - 14.1) / 35.0 * Z, Z], -1)[None]
    Kf = intrinsics_from_local_points(lp)[0]
    assert torch.allclose(Kf, torch.tensor([[33.0, 0, 19.3], [0, 35.0, 14.1], [0, 0, 1]], dtype=torch.float64), atol=1e-6), Kf
    C = rng.normal(size=(4, 3)); assert abs(umeyama_scale(C, 2.5 * C + 1) - 2.5) < 1e-9
    print("p3_test_geom: all tests passed")


if __name__ == "__main__":
    main()
