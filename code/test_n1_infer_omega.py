"""Unit tests for n1_infer_omega.py: (1) the output conversion gives the camera centre and the cam2world rotation of a known
camera-from-world pose, and focal = mean(fx, fy), identical to run_vggt_omega.py's own lines; (2) the re-ordering maps the
outputs of a permuted run back to the original frame order (an order-equivariant fake model gives zero re-ordering
dispersion); (3) the identity-norm input noise is deterministic per seed, 8-bit quantised and of size ~ sigma.
Run: python test_n1_infer_omega.py"""
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from n1_infer_omega import convert, reorder_runs
from n1_infer import dispersion, noisy, SIGMA
from refine_mc import quat_to_R


def poses(S=4, seed=0):
    rng = np.random.default_rng(seed)
    Rw = [Rotation.from_rotvec(rng.normal(0, 0.1, 3)).as_matrix() for _ in range(S)]       # camera-from-world rotations
    C = rng.normal(0, 0.3, (S, 3))                                                         # camera centres
    ext = np.stack([np.c_[R, -R @ c] for R, c in zip(Rw, C)])
    K = np.stack([np.array([[500.0 + i, 0, 255.5], [0, 502.0 + i, 255.5], [0, 0, 1]]) for i in range(S)])
    return Rw, C, ext, K


def test_convert():
    Rw, C, ext, K = poses()
    S = len(Rw); depth = np.random.default_rng(1).uniform(1, 3, (S, 8, 8)); conf = np.ones((S, 8, 8))
    o = convert(depth, conf, ext, K)
    assert np.allclose(o["cam_trans"], C, atol=1e-5)
    for i in range(S):
        assert np.allclose(quat_to_R(o["cam_quats"][i].astype(np.float64)), Rw[i].T, atol=1e-5)
    assert np.allclose(o["focal_px"], 0.5 * (K[:, 0, 0] + K[:, 1, 1]))
    assert o["depth_z"].dtype == np.float32 and o["cam_quats"].shape == (S, 4)


def fake_run(views):
    """Order-equivariant fake model: frame i's outputs depend only on frame i's image (its first pixel value)."""
    S = len(views); res = views[0]["img"].shape[-1]
    ids = [float(v["img"][0, 0, 0, 0]) for v in views]
    Rw, C, ext, K = poses(S=4, seed=0)
    ext = np.stack([poses(S=4, seed=0)[2][int(round(i))] for i in ids]); K = np.stack([K[int(round(i))] for i in ids])
    yy, xx = np.mgrid[0:res, 0:res]
    depth = np.stack([2.0 + 0.1 * i + 0.001 * (xx + yy) for i in ids]); conf = np.ones_like(depth)
    return convert(depth, conf, ext, K)


def test_reorder_maps_back():
    views = [{"img": torch.full((1, 3, 32, 32), float(i))} for i in range(4)]
    base = fake_run(views)
    runs = reorder_runs(fake_run, views)
    assert len(runs) == 3
    for r in runs:
        for k in base:
            assert np.allclose(r[k], base[k]), k
    d = dispersion(base, runs)
    assert d["dstd"] < 1e-6 and d["cdisp"] < 1e-6 and d["rdisp"] < 1e-3, d


def test_noise_identity():
    img = torch.rand(1, 3, 64, 64)
    a = noisy([{"img": img}], "identity", 123)[0]["img"]; b = noisy([{"img": img}], "identity", 123)[0]["img"]
    c = noisy([{"img": img}], "identity", 124)[0]["img"]
    assert torch.equal(a, b) and not torch.equal(a, c)
    assert torch.allclose(a * 255, torch.round(a * 255), atol=1e-4)
    assert abs(float((a - img).std()) - SIGMA) < 0.5 * SIGMA


if __name__ == "__main__":
    for t in (test_convert, test_reorder_maps_back, test_noise_identity):
        t(); print(t.__name__, "ok")
    print("all passed")
