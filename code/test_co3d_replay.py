"""Unit tests for fetch_co3d_train_replay.py (synthetic, CPU). Run: python test_co3d_replay.py

1. ndc_isotropic_to_K + convert_pt3d_RT_to_opencv reproduce PyTorch3D's screen projection
   (x_ndc = f X/Z + p on PyTorch3D view coordinates X = X_world R + T; u = W/2 - s x_ndc, v = H/2 - s y_ndc,
   s = min(W,H)/2) for portrait and landscape images.
2. virtual_K: the centred square view lies inside every frame.
3. warp_depth on a synthetic plane seen by a camera with its own K: unprojecting the warped depth with
   the virtual K gives points on the plane (z unchanged, rays consistent), for zoom in both directions.
4. warp_rgb maps a marked source pixel to the virtual pixel predicted by the homography.
"""
import os, sys, traceback
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fetch_co3d_train_replay as T                                               # noqa: E402
from fetch_co3d_subset import convert_pt3d_RT_to_opencv                          # noqa: E402


def rand_rot(rng):
    q = rng.normal(size=4); q /= np.linalg.norm(q)
    w, x, y, z = q
    return np.array([[1 - 2 * y * y - 2 * z * z, 2 * x * y - 2 * w * z, 2 * x * z + 2 * w * y],
                     [2 * x * y + 2 * w * z, 1 - 2 * x * x - 2 * z * z, 2 * y * z - 2 * w * x],
                     [2 * x * z - 2 * w * y, 2 * y * z + 2 * w * x, 1 - 2 * x * x - 2 * y * y]])


def test_ndc_to_pixels_matches_pytorch3d():
    rng = np.random.default_rng(0)
    for W, H in [(529, 942), (2000, 900), (467, 350)]:
        R, T_ = rand_rot(rng), np.array([0.1, -0.2, 8.0])
        f_ndc, p_ndc = np.array([3.2, 3.25]), np.array([0.012, -0.02])
        Xw = rng.normal(size=(50, 3))
        Xv = Xw @ R + T_                                       # PyTorch3D view coordinates
        x_ndc = f_ndc[0] * Xv[:, 0] / Xv[:, 2] + p_ndc[0]
        y_ndc = f_ndc[1] * Xv[:, 1] / Xv[:, 2] + p_ndc[1]
        s = min(W, H) / 2
        u_ref, v_ref = W / 2 - s * x_ndc, H / 2 - s * y_ndc
        K = T.ndc_isotropic_to_K(f_ndc, p_ndc, W, H)
        E = convert_pt3d_RT_to_opencv(R, T_)
        Xc = Xw @ E[:, :3].T + E[:, 3]
        u = K[0, 0] * Xc[:, 0] / Xc[:, 2] + K[0, 2]
        v = K[1, 1] * Xc[:, 1] / Xc[:, 2] + K[1, 2]
        assert np.allclose(u, u_ref, atol=1e-9) and np.allclose(v, v_ref, atol=1e-9)


def test_virtual_K_inside_all_frames():
    Ks = [np.array([[600.0, 0, 270], [0, 600.0, 470], [0, 0, 1]]), np.array([[640.0, 0, 262], [0, 641.0, 474], [0, 0, 1]])]
    sizes = [(529, 942), (529, 942)]
    Kv = T.virtual_K(Ks, sizes)
    lo, hi = [], []
    for K, (W, H) in zip(Ks, sizes):                   # source coordinates of the virtual image edges
        ex = K[0, 0] * (np.array([0.0, 518.0]) - Kv[0, 2]) / Kv[0, 0] + K[0, 2]
        ey = K[1, 1] * (np.array([0.0, 518.0]) - Kv[1, 2]) / Kv[1, 1] + K[1, 2]
        assert ex[0] >= 0.5 - 1e-9 and ex[1] <= W - 0.5 + 1e-9 and ey[0] >= 0.5 - 1e-9 and ey[1] <= H - 0.5 + 1e-9
        lo.append(min(ex[0] - 0.5, W - 0.5 - ex[1], ey[0] - 0.5, H - 0.5 - ey[1]))
    assert min(lo) < 1e-6                              # the binding frame touches the margin (largest view)


def plane_depth(K, W, H, n, d):
    """z-depth of the plane n.X = d (camera frame) for every pixel centre."""
    v, u = np.mgrid[0:H, 0:W].astype(np.float64)
    r = np.stack([(u + 0.5 - K[0, 2]) / K[0, 0], (v + 0.5 - K[1, 2]) / K[1, 1], np.ones_like(u)], -1)
    return (d / (r @ n)).astype(np.float32)


def test_warp_depth_plane():
    n, d = np.array([0.2, -0.1, 1.0]), 5.0
    for f_src in (700.0, 400.0):                       # virtual zooms in / out relative to the source
        W, H = 900, 1200
        K = np.array([[f_src, 0, 452.3], [0, f_src * 1.002, 597.1], [0, 0, 1]])
        dep = plane_depth(K, W, H, n, d)
        Kv = T.virtual_K([K], [(W, H)])
        dv = T.warp_depth(dep, K, Kv)
        assert (dv > 0).all()
        v, u = np.mgrid[0:518, 0:518].astype(np.float64)
        X = np.stack([(u + 0.5 - Kv[0, 2]) / Kv[0, 0], (v + 0.5 - Kv[1, 2]) / Kv[1, 1], np.ones_like(u)], -1) * dv[..., None]
        res = np.abs(X @ n - d) / d                    # nearest sampling: error ~ one source pixel of slope
        assert np.median(res) < 2e-3 and res.max() < 1e-2, (np.median(res), res.max())


def test_warp_rgb_marker():
    W, H = 600, 800
    K = np.array([[500.0, 0, 301.0], [0, 500.0, 398.0], [0, 0, 1]])
    img = np.zeros((H, W, 3), np.uint8)
    img[300:304, 350:354] = 255                        # 4x4 marker, centre at (352, 302) continuous
    Kv = T.virtual_K([K], [(W, H)])
    out = T.warp_rgb(img, K, Kv)
    ys, xs = np.nonzero(out[..., 0] > 60)
    c = np.array([xs.mean() + 0.5, ys.mean() + 0.5])
    want = np.array([(352 - K[0, 2]) / K[0, 0] * Kv[0, 0] + Kv[0, 2], (302 - K[1, 2]) / K[1, 1] * Kv[1, 1] + Kv[1, 2]])
    assert np.abs(c - want).max() < 0.6, (c, want)


if __name__ == "__main__":
    fails = 0
    for name, fn in [(k, v) for k, v in list(globals().items()) if k.startswith("test_")]:
        try:
            fn(); print(f"PASS {name}", flush=True)
        except Exception:
            fails += 1; print(f"FAIL {name}\n{traceback.format_exc()}", flush=True)
    print(f"{fails} failures")
    sys.exit(1 if fails else 0)
