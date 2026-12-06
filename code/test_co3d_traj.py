"""Unit tests for co3d_to_traj.py (synthetic, CPU). Run: python test_co3d_traj.py

1. shared_K: with frame-to-frame focal changes the virtual view lies inside every kept frame, no kept frame is
   enlarged by more than max_zoom against its plain crop, and a frame with a 2x focal length is dropped.
2. convert_sequence on a synthetic sequence (6 frames of a textured plane Z = 6 seen by cameras with different
   poses, focal lengths, off-centre principal points, portrait images, stored as CO3D files: JPEG, float16-bit
   16-bit PNG depth, mask PNG, PyTorch3D (R, T)): the stored z equals the analytic plane depth for the stored
   K and pose, the stored RGB equals the texture ray-cast with that K and pose, and the layout is what
   gen_twins.good_frames reads (cams.json keys, valid_frac, z_med).
3. reproject_stats: the depth of frame 0 moved into the other frames with the stored GT poses agrees with their
   depth (plane: >= 99% within 5%).
"""
import io, json, os, sys, tempfile, traceback
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import co3d_to_traj as T                                                          # noqa: E402


def opencv_to_pt3d(R_cw, t_cw):
    """Inverse of fetch_co3d_subset.convert_pt3d_RT_to_opencv."""
    rot = np.array(R_cw, float).T.copy(); rot[:, :2] *= -1
    tr = np.array(t_cw, float).copy(); tr[:2] *= -1
    return rot, tr


def rot_y(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def plane_z(K, S, R_cw, t_cw, zp=6.0):
    """Analytic planar z of the plane Z = zp (world) for a camera (pixel-centre rays at resolution S)."""
    v, u = np.mgrid[0:S, 0:S].astype(np.float64)
    r = np.stack([(u + 0.5 - K[0, 2]) / K[0, 0], (v + 0.5 - K[1, 2]) / K[1, 1], np.ones_like(u)], -1)
    Rr = r @ R_cw                                    # R_cw^T r
    return (zp + (R_cw.T @ t_cw)[2]) / Rr[..., 2], Rr


def texture(Xw, Yw):
    return 0.5 + 0.4 * np.sin(1.1 * Xw) * np.sin(0.9 * Yw)


def make_seq(f_scale, W=600, H=800, n=6, zp=6.0):
    """CO3D-like frames + files of a textured plane. Returns (frames, files, cams)."""
    from PIL import Image
    frames, files, cams = [], {}, []
    for k in range(n):
        R = rot_y(np.radians(2.0 * k - 5.0))
        C = np.array([0.35 * k - 0.8, 0.05 * k, 0.0])
        t = -R @ C
        f = 640.0 * f_scale[k]
        cx, cy = W / 2 + 7.0 - 3.0 * k, H / 2 - 11.0 + 2.0 * k
        K = np.array([[f, 0, cx], [0, f * 1.001, cy], [0, 0, 1.0]])
        v, u = np.mgrid[0:H, 0:W].astype(np.float64)
        r = np.stack([(u + 0.5 - cx) / K[0, 0], (v + 0.5 - cy) / K[1, 1], np.ones_like(u)], -1)
        Rr = r @ R
        z = (zp + (R.T @ t)[2]) / Rr[..., 2]
        Xw = Rr * z[..., None] - R.T @ t
        img = (np.clip(texture(Xw[..., 0], Xw[..., 1]), 0, 1)[..., None] * np.array([255, 200, 120])).astype(np.uint8)
        b = io.BytesIO(); Image.fromarray(img).save(b, "JPEG", quality=98); files[f"seq/images/{k}.jpg"] = b.getvalue()
        b = io.BytesIO(); Image.fromarray(z.astype(np.float16).view(np.uint16)).save(b, "PNG"); files[f"seq/depths/{k}.png"] = b.getvalue()
        m = np.zeros((H, W), np.uint8); m[60:-60, 40:-40] = 255
        b = io.BytesIO(); Image.fromarray(m).save(b, "PNG"); files[f"seq/masks/{k}.png"] = b.getvalue()
        s = min(W, H) / 2
        rot, tr = opencv_to_pt3d(R, t)
        frames.append({"frame_number": k, "image": {"path": f"seq/images/{k}.jpg", "size": [H, W]},
                       "depth": {"path": f"seq/depths/{k}.png", "mask_path": f"seq/masks/{k}.png", "scale_adjustment": 1.0},
                       "viewpoint": {"R": rot.tolist(), "T": tr.tolist(), "focal_length": [K[0, 0] / s, K[1, 1] / s],
                                     "principal_point": [(W / 2 - cx) / s, (H / 2 - cy) / s], "intrinsics_format": "ndc_isotropic"}})
        cams.append((R, t))
    return frames, files, cams


def test_shared_K_inside_and_zoom():
    sizes = [(600, 800)] * 8
    Ks = [np.array([[f, 0, 300 + 6 * k], [0, f, 400 - 4 * k], [0, 0, 1.0]]) for k, f in enumerate([620, 640, 660, 680, 700, 640, 1400, 650])]
    Kv, S, keep, zoom = T.shared_K(Ks, sizes, max_zoom=1.25)
    assert not keep[6] and keep.sum() == 7, keep                   # the 2x focal frame needs a 2x zoom: dropped
    a_v = (S / 2) / Kv[0, 0]
    for K, (W, H), k in zip(Ks, sizes, keep):
        if not k:
            continue
        ex = K[0, 0] * np.array([-a_v, a_v]) + K[0, 2]; ey = K[1, 1] * np.array([-a_v, a_v]) + K[1, 2]
        assert ex[0] >= 0.5 - 1e-9 and ex[1] <= W - 0.5 + 1e-9 and ey[0] >= 0.5 - 1e-9 and ey[1] <= H - 0.5 + 1e-9
    assert zoom[keep].max() <= 1.25 + 1e-9 and zoom[keep].min() >= 1 - 1e-9
    assert S <= 720 and S % 2 == 0


def test_convert_plane_sequence():
    from PIL import Image
    f_scale = [1.0, 1.02, 0.97, 1.05, 0.99, 2.2]                     # the last frame is far outside the zoom limit
    frames, files, cams = make_seq(f_scale)
    with tempfile.TemporaryDirectory() as td:
        d = os.path.join(td, "co3d-test-seq")
        row = T.convert_sequence(frames, files.__getitem__, d, "co3d-test-seq", "synthetic", max_zoom=1.25, res_max=512)
        assert row["n_kept"] == 5 and row["n_dropped_zoom_or_view"] == 1, row
        c = json.load(open(os.path.join(d, "cams.json")))
        K, S = np.asarray(c["K"]), c["res"]
        assert S == 512 and sorted(c["frames"]) == ["0", "1", "2", "3", "4"] and c["scene"] == "co3d-test-seq"
        for fid, fr in c["frames"].items():                          # keys gen_twins.good_frames reads
            assert {"R_cw", "t_cw", "valid_frac", "rgb_mean", "rgb_std", "z_med"} <= set(fr)
            R, t = np.asarray(fr["R_cw"]), np.asarray(fr["t_cw"])
            k = int(fr["src_frame_number"])
            assert np.allclose(R, cams[k][0], atol=1e-9) and np.allclose(t, cams[k][1], atol=1e-9)    # pose conversion
            z = np.load(os.path.join(d, f"frame.{int(fid):04d}.z.npy"))
            assert z.dtype == np.float16 and z.shape == (S, S)
            zt, Rr = plane_z(K, S, R, t)
            ok = np.isfinite(z)
            assert 0.5 < ok.mean() < 0.95 and abs(fr["valid_frac"] - ok.mean()) < 1e-9     # the mask cuts the view edges
            err = np.abs(z[ok].astype(np.float64) / zt[ok] - 1)
            assert np.median(err) < 2e-3 and err.max() < 1e-2, (np.median(err), err.max())   # float16 + nearest sampling
            assert abs(fr["z_med"] - np.median(zt[ok])) / fr["z_med"] < 5e-3
            im = np.array(Image.open(os.path.join(d, f"frame.{int(fid):04d}.jpg")).convert("RGB")).astype(np.float64) / 255
            Xw = Rr * zt[..., None] - R.T @ t
            want = np.clip(texture(Xw[..., 0], Xw[..., 1]), 0, 1)[..., None] * np.array([255, 200, 120]) / 255
            e = np.abs(im - want)[4:-4, 4:-4].mean()                 # RGB: same camera, resampled + JPEG
            assert e < 0.02, e
        st = T.reproject_stats(d, 0, offsets=(1, 2, 4))
        assert len(st) == 3 and all(r["frac_within_5pct"] >= 0.99 and r["n_compared"] > 1000 for r in st), st
        assert st[0]["baseline_rel"] > 0


def test_good_frames_reads_layout():
    import gen_twins
    frames, files, cams = make_seq([1.0] * 6)
    with tempfile.TemporaryDirectory() as td:
        d = os.path.join(td, "co3d-test-seq")
        T.convert_sequence(frames, files.__getitem__, d, "co3d-test-seq", "synthetic", res_max=512)
        c, good = gen_twins.good_frames(d, set(), min_valid=0.3)
        assert sorted(good) == list(range(6)), sorted(good)
        rgb, z, raw = gen_twins.load_src(d, 2, with_raw=True)
        assert rgb.shape == (512, 512, 3) and z.shape == (512, 512) and np.isfinite(z).all() and np.isnan(raw).any()


if __name__ == "__main__":
    fails = 0
    for name, fn in [(k, v) for k, v in list(globals().items()) if k.startswith("test_")]:
        try:
            fn(); print(f"PASS {name}", flush=True)
        except Exception:
            fails += 1; print(f"FAIL {name}\n{traceback.format_exc()}", flush=True)
    print(f"{fails} failures")
    sys.exit(1 if fails else 0)
