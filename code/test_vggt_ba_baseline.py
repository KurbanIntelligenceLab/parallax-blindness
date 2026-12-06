"""Unit tests for vggt_ba_baseline.py (run: python test_vggt_ba_baseline.py; the pycolmap test runs only where pycolmap 3.10.0
and the vggt package import, i.e. on the cluster with PYTHONPATH=$S/envs/overlay_ba).

1. sparse_relief on every pixel of the central mask equals analyze_all.plane_resid exactly (same statistic, scattered points).
2. A plane in inverse depth has relief 0; noise sigma on a flat plane gives relief ~ sigma / mean(inv); a curved surface has
   the relief of the dense map.
3. Filters: points outside the central 80% mask or with z <= 0 are dropped; fewer than 50 left -> NaN (counted as "too few").
4. Robust relief: gross outliers inflate the harness std but not the robust measure.
5. to_original inverts the padding / resizing of load_and_preprocess_images_square for square and non-square frames.
6. project_cam0 equals an explicit rotation + pinhole projection.
7. select_items: every recording represented, cap per recording, items exist at every level, evenly spaced, deterministic.
8. boot_paired: identical indicators -> diff 0 and CI [0, 0]; a known shift is recovered; resamples contain whole clusters.
9. point_geometry: exact reprojection error and triangulation angle on a known two-camera geometry (angle = 2 atan(b / 2Z)),
   NaN-aware for unobserved cameras, and the "behind the camera" flag.
10. sites_stats: points on every mask pixel reproduce the dense harness statistics exactly; at a biased subset of sites the
    matched ratio is 1 for exact points while the all-pixel denominator under-states it; invalid pixels are excluded.
11. (cluster) extract_recon on a real pycolmap reconstruction built with the official batch_np_matrix_to_pycolmap + BA from a
   synthetic planar and curved scene: point-for-point pairing with the initial points, pixel positions of frame 0 equal the
   track observations, planar scene relief ~ 0, curved scene relief = true relief.
"""
import numpy as np
import analyze_all as aa
import vggt_ba_baseline as B


def test_matches_plane_resid():
    rng = np.random.default_rng(0)
    h, w = 90, 120
    inv = 1.0 / (2.0 + 0.4 * rng.random((h, w)) + np.linspace(0, 0.5, w)[None])
    m = aa.central_mask(h, w)
    yy, xx = np.mgrid[0:h, 0:w]
    r_dense = aa.plane_resid(inv, m)
    r_sparse, _, n = B.sparse_relief(xx[m], yy[m], 1.0 / inv[m], h, w)
    assert n == m.sum() and abs(r_dense - r_sparse) < 1e-12, (r_dense, r_sparse)
    # a subset in a different order gives the same statistic (permutation invariance)
    idx = rng.permutation(m.sum())
    r2, _, _ = B.sparse_relief(xx[m][idx], yy[m][idx], 1.0 / inv[m][idx], h, w)
    assert abs(r2 - r_sparse) < 1e-12


def test_relief_values():
    rng = np.random.default_rng(1)
    h = w = 200
    n = 3000
    u, v = rng.uniform(25, 175, n), rng.uniform(25, 175, n)
    inv = 0.5 + 0.002 * u - 0.001 * v                          # plane in inverse depth (a flat surface, tilted)
    r0, _, _ = B.sparse_relief(u, v, 1 / inv, h, w)
    assert r0 < 1e-12, r0
    sig = 0.01
    noisy = inv + rng.normal(0, sig, n)
    r1, _, _ = B.sparse_relief(u, v, 1 / noisy, h, w)
    assert abs(r1 - sig / noisy.mean()) < 0.1 * sig / noisy.mean(), (r1, sig / noisy.mean())
    bump = inv + 0.1 * np.exp(-((u - 100) ** 2 + (v - 100) ** 2) / 2000)    # curved surface
    r2, _, _ = B.sparse_relief(u, v, 1 / bump, h, w)
    assert r2 > 0.03, r2


def test_filters():
    rng = np.random.default_rng(2)
    h = w = 100
    u, v = rng.uniform(0, 100, 400), rng.uniform(0, 100, 400)
    z = 2 + rng.random(400)
    x0, x1, y0, y1 = B.central_bounds(h, w)
    m = aa.central_mask(h, w)                                   # the bounds are exactly those of the dense mask
    assert m[y0:y1, x0:x1].all() and m.sum() == (y1 - y0) * (x1 - x0)
    inside = (u >= x0) & (u < x1) & (v >= y0) & (v < y1)
    r, rr, n = B.sparse_relief(u, v, z, h, w)
    assert n == inside.sum()
    z2 = z.copy(); z2[:50] = -1.0
    _, _, n2 = B.sparse_relief(u, v, z2, h, w)
    assert n2 == (inside & (z2 > 0)).sum()
    r3, rr3, n3 = B.sparse_relief(u[:60], v[:60], z[:60], h, w)     # fewer than 50 inside
    assert n3 < B.MIN_PTS and np.isnan(r3) and np.isnan(rr3)
    assert np.isnan(B.sparse_relief([], [], [], h, w)[0])


def test_robust():
    rng = np.random.default_rng(3)
    h = w = 200
    n = 2000
    u, v = rng.uniform(25, 175, n), rng.uniform(25, 175, n)
    inv = 0.5 + 0.002 * u + rng.normal(0, 0.002, n)
    bad = rng.random(n) < 0.08
    inv_bad = inv.copy(); inv_bad[bad] *= rng.uniform(0.3, 3.0, bad.sum())
    r, rr, _ = B.sparse_relief(u, v, 1 / inv_bad, h, w)
    r_clean, rr_clean, _ = B.sparse_relief(u, v, 1 / inv, h, w)
    assert r > 5 * r_clean and rr < 2 * rr_clean, (r, rr, r_clean, rr_clean)


def test_sites_stats():
    rng = np.random.default_rng(8)
    h = w = 120
    yy, xx = np.mgrid[0:h, 0:w]
    gt = 2.0 + 0.5 * np.sin(xx / 15.0) + 0.3 * np.cos(yy / 20.0)                  # GT depth map with relief
    dense = gt * (1 + 0.05 * rng.random((h, w)))                                   # a dense prediction
    m = aa.central_mask(h, w) & (gt > 0) & (dense > 0)
    # points on EVERY pixel of the mask: the matched statistics are exactly the dense harness ones
    u, v = xx[m].astype(float), yy[m].astype(float)
    st = B.sites_stats(u, v, dense[m], h, w, gt, dense)
    assert st["n"] == m.sum()
    assert abs(st["r"] - aa.plane_resid(1 / dense, m)) < 1e-12 and abs(st["rg"] - aa.plane_resid(1 / gt, m)) < 1e-12
    assert abs(st["rd"] - st["r"]) < 1e-12                                          # points == dense map -> same relief
    # exact points at a biased subset of sites (only the low-relief left strip): q matched ~ 1, q against the all-pixel GT << 1
    sel = (xx[m] < 40)
    st2 = B.sites_stats(u[sel], v[sel], gt[m][sel], h, w, gt, dense)
    q_matched = st2["r"] / st2["rg"]
    q_dense_gt = st2["r"] / aa.plane_resid(1 / gt, m)
    assert abs(q_matched - 1.0) < 1e-9 and q_dense_gt < 0.9 * q_matched, (q_matched, q_dense_gt)
    # invalid GT / dense pixels are excluded, too few points -> NaN
    gt2 = gt.copy(); gt2[:, :60] = 0
    st3 = B.sites_stats(u, v, dense[m], h, w, gt2, dense)
    assert st3["n"] == (m & (gt2 > 0)).sum()
    assert np.isnan(B.sites_stats(u[:30], v[:30], dense[m][:30], h, w, gt, dense)["r"])


def square_geometry(W, H, size=1024):
    """x1, y1 of load_and_preprocess_images_square for a W x H image."""
    m = max(W, H); left = (m - W) // 2; top = (m - H) // 2; sc = size / m
    return np.array([left * sc, top * sc, (left + W) * sc, (top + H) * sc, W, H], float), sc, left, top


def test_to_original():
    for W, H in [(518, 518), (518, 350), (640, 480), (350, 518)]:
        coords, sc, left, top = square_geometry(W, H)
        pts = np.array([[0.0, 0.0], [W / 2, H / 2], [W - 1.0, H - 1.0], [123.4, 56.7]])
        sq = np.stack([(pts[:, 0] + left) * sc, (pts[:, 1] + top) * sc], -1)
        back = B.to_original(sq, coords)
        assert np.allclose(back, pts, atol=1e-9), (W, H, back, pts)


def test_project():
    rng = np.random.default_rng(4)
    a = 0.3
    Rm = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    t = np.array([0.1, -0.2, 0.3])
    M0 = np.c_[Rm, t]
    X = rng.uniform(-1, 1, (20, 3)) + np.array([0, 0, 4.0])
    f, cx, cy = 900.0, 500.0, 480.0
    u, v, z = B.project_cam0(X, M0, f, cx, cy)
    for k in range(len(X)):
        pc = Rm @ X[k] + t
        assert abs(z[k] - pc[2]) < 1e-12
        assert abs(u[k] - (f * pc[0] / pc[2] + cx)) < 1e-9 and abs(v[k] - (f * pc[1] / pc[2] + cy)) < 1e-9


def test_point_geometry():
    f, cx, cy = 1000.0, 500.0, 500.0
    b, Z = 0.2, 4.0
    Mc = np.stack([np.c_[np.eye(3), [0, 0, 0]], np.c_[np.eye(3), [-b, 0, 0]], np.c_[np.eye(3), [-2 * b, 0, 0]]])    # centres at x = 0, b, 2b
    K = np.array([[f, cx, cy]] * 3)
    X = np.array([[0.0, 0.0, Z], [0.3, -0.2, Z + 1], [0.1, 0.1, 3.0], [0.0, 0.0, -2.0]])
    obs = np.full((4, 3, 2), np.nan)
    for c in range(3):
        pc = X @ Mc[c][:, :3].T + Mc[c][:, 3]
        obs[:, c, 0] = f * pc[:, 0] / pc[:, 2] + cx; obs[:, c, 1] = f * pc[:, 1] / pc[:, 2] + cy
    obs[1, 2] = np.nan                                           # point 1 is seen by two cameras only
    obs[2, 1] = np.nan; obs[2, 2] = np.nan; obs[2, 0] += [3.0, 4.0]       # point 2: one view, 5 px off
    err, tri, behind = B.point_geometry(X, Mc, K, obs)
    assert err[0] < 1e-9 and err[1] < 1e-9 and abs(err[2] - 5.0) < 1e-9
    assert abs(tri[0] - np.degrees(2 * np.arctan2(b, Z)) * 1.0) < 0.1 * 2     # widest pair (0, 2): baseline 2b
    # exact: angle between rays from (0,0,0) and (2b... centres at x = 0, b, 2b -> pair (0, 2) has baseline 2b
    c0, c2 = np.array([0.0, 0.0, 0.0]), np.array([2 * b, 0.0, 0.0])
    r0, r2 = X[0] - c0, X[0] - c2
    exact = np.degrees(np.arccos(r0 @ r2 / np.linalg.norm(r0) / np.linalg.norm(r2)))
    assert abs(tri[0] - exact) < 1e-9, (tri[0], exact)
    assert tri[2] == 0.0                                          # a single observation has no angle
    assert behind[3] and not behind[0]


def synth_report(n_rec_tum=6, n_rec_eth=9, per_rec=20, drop=0.2, seed=0):
    rng = np.random.default_rng(seed)
    rep = {}
    for st, pre, nrec in (("oodtum", "tum-fr1-r", n_rec_tum), ("oodeth", "eth-r", n_rec_eth)):
        rows = {}
        for r in range(nrec):
            for k in range(per_rec):
                it = f"{pre}{r}_{k * 7 + 3:04d}"
                d = {}
                for s in ("0.0", "0.04", "0.08", "0.16"):
                    if s != "0.0" and rng.random() < drop and r != 0:
                        continue                                # item lacks this level
                    d[s] = {"print": 0.5, "scene": 1.0}
                rows[it] = d
        rep[f"f1_{st}_rows"] = rows
    return rep


def test_select():
    rep = synth_report()
    items = B.select_items(rep, caps={"oodtum": 5, "oodeth": 4}, seed=0)
    items2 = B.select_items(rep, caps={"oodtum": 5, "oodeth": 4}, seed=0)
    assert items == items2
    for st, cap in (("oodtum", 5), ("oodeth", 4)):
        sub = [i for i in items if i["set"] == st]
        recs = {}
        for i in sub:
            recs.setdefault(i["rec"], []).append(i["item"])
        pool_recs = {it.rsplit("_", 1)[0] for it, d in rep[f"f1_{st}_rows"].items() if all(k in d for k in ("0.04", "0.08", "0.16"))}
        assert set(recs) == pool_recs, "every recording with candidates is represented"
        for rec, its in recs.items():
            assert len(its) <= cap and len(set(its)) == len(its)
            for it in its:
                d = rep[f"f1_{st}_rows"][it]
                assert all(k in d for k in ("0.04", "0.08", "0.16"))
            n_pool = sum(1 for it, d in rep[f"f1_{st}_rows"].items() if it.rsplit("_", 1)[0] == rec and all(k in d for k in ("0.04", "0.08", "0.16")))
            assert len(its) == min(cap, n_pool)
            if len(its) >= 2:                                    # evenly spread in frame index: no two neighbours in the sorted pool
                frames = sorted(int(x.rsplit("_", 1)[1]) for x in its)
                assert frames[-1] - frames[0] >= (len(its) - 1) * 7
    assert all(i["scene"] for i in items)


def test_boot_paired():
    rng = np.random.default_rng(5)
    C = 12
    per = rng.integers(3, 9, C)
    cid = np.repeat(np.arange(C), per)
    n = len(cid)
    draws = rng.integers(0, C, size=(2000, C))
    a = rng.random(n) < 0.6
    m = np.ones(n, bool); valid = np.ones(n, bool)
    t = B.boot_paired(cid, C, m, a, a, valid, draws)
    assert t["diff"] == 0 and t["ci"] == [0.0, 0.0] and t["n"] == n
    b = a.copy()
    flip = np.where(a)[0][: max(1, a.sum() // 2)]
    b[flip] = False                                              # b lower than a by a known amount
    t2 = B.boot_paired(cid, C, m, a, b, valid, draws)
    assert abs(t2["diff"] - (a.mean() - b.mean())) < 1e-12 and t2["ci"][0] <= t2["diff"] <= t2["ci"][1] and t2["ci"][0] > 0
    # a draw that picks one cluster C times reproduces that cluster's own difference
    one = np.full((1, C), 3)
    t3 = B.boot_paired(cid, C, m, a, b, valid, one)
    k = cid == 3
    assert abs(t3["ci"][0] - (a[k].mean() - b[k].mean())) < 1e-12
    # invalid items are excluded
    valid2 = valid.copy(); valid2[:10] = False
    t4 = B.boot_paired(cid, C, m, a, b, valid2, draws)
    assert t4["n"] == n - 10


def test_summarize_shapes():
    rng = np.random.default_rng(6)
    res = []
    for st, pre in (("oodtum", "tum-fr1-r"), ("oodeth", "eth-r")):
        for r in range(4):
            for k in range(6):
                item = f"{pre}{r}_{k:04d}"
                for s in B.LEVELS:
                    for c in ("print", "scene"):
                        ok = rng.random() > 0.1
                        row = {"set": st, "item": item, "s": s, "cls": c, "rg": 0.05, "q_base": 0.9 if c == "scene" else 0.8,
                               "status": "ok" if ok else "fail"}
                        if ok:
                            row.update(q_dense=0.8, q_ba=0.2 if c == "print" else 0.9, q_init=0.8, q_ba_rob=0.1, q_init_rob=0.8,
                                       q_ba_obs0=0.2, q_init_obs0=0.8, n_ba=200, n_init=200, n_ba_obs0=200, n_init_obs0=200,
                                       q_ba_filt=0.3, q_init_filt=0.8, n_ba_filt=120, n_pts=300,
                                       q_ba_sg=0.25, q_ba_sg_rob=0.2, n_ba_sg=190, q_init_sg=0.8, n_init_sg=190, q_dsites_ba=0.85,
                                       q_ba_filt_sg=0.3, n_ba_filt_sg=110, frac_keep=0.5, tri_med=2.0, frac_tracks_kept=0.7)
                        row["q_rba"] = 0.0 if c == "print" else row["q_base"]
                        res.append(row)
    import tempfile, os
    out = B.summarize(res, os.path.join(tempfile.mkdtemp(), "o.json"), n_boot=200)
    for st in ("oodtum", "oodeth"):
        t = out["sets"][st]["paired"]["print_s0.08_ba_minus_base"]
        assert abs(t["diff"] - (0.0 - 1.0)) < 1e-12 and t["ci"][1] < 0
        cell = out["sets"][st]["per_s"]["print_s0.08"]
        assert cell["p3d_ba"] == 0.0 and cell["p3d_base_on_ba"] == 1.0 and 0 <= cell["fail"] < 0.5
        assert cell["p3d_ba_filt"] == 0.0 and cell["p3d_init"] == 1.0 and cell["p3d_dense_all"] == 1.0
        assert cell["p3d_ba_sg"] == 0.0 and cell["p3d_dsites"] == 1.0 and cell["p3d_init_sg"] == 1.0 and cell["p3d_rba"] == 0.0
        t3 = out["sets"][st]["paired"]["print_s0.08_ba_sg_minus_rba"]
        assert t3["diff"] == 0.0 and t3["ci"] == [0.0, 0.0]                                # both flat on every print
        t2 = out["sets"][st]["paired"]["scene_pooled_ba_minus_base"]
        assert abs(t2["diff"] - (1.0 - 1.0)) < 1e-12 and t2["ci"] == [0.0, 0.0]            # scene twins: q_ba 0.9, q_base 0.9


def test_extract_recon_pycolmap():
    try:
        import pycolmap
        from vggt.dependency.np_to_pycolmap import batch_np_matrix_to_pycolmap
    except Exception as e:                                       # pragma: no cover
        print("  (skipped: pycolmap / vggt not importable here:", type(e).__name__, ")")
        return
    assert pycolmap.__version__ == "3.10.0", pycolmap.__version__
    rng = np.random.default_rng(7)
    size = 1024; f = 2200.0; cx = cy = 512.0
    K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.0]])
    def rot(ax, a):
        c, s = np.cos(a), np.sin(a)
        return {0: np.array([[1, 0, 0], [0, c, -s], [0, s, c]]), 1: np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]),
                2: np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])}[ax]
    ext = []
    for k, (a, tx, ty) in enumerate([(0.0, 0.0, 0.0), (0.02, 0.15, 0.02), (0.05, 0.3, -0.03), (-0.03, 0.45, 0.05)]):
        ext.append(np.c_[rot(1, a), np.array([-tx, ty, 0.01 * k])])
    ext = np.stack(ext); Ks = np.stack([K] * 4)
    P = 3000
    out = {}
    for name, bump in (("flat", 0.0), ("curved", 0.25)):
        # surface seen from camera 0: inverse depth affine in (u, v) (plane) plus a smooth bump
        u, v = rng.uniform(150, 870, P), rng.uniform(150, 870, P)
        inv = 0.2 + 0.0001 * (u - 512) + 0.00005 * (v - 512) + bump * 0.2 * np.exp(-((u - 512) ** 2 + (v - 512) ** 2) / (2 * 150.0 ** 2))
        z = 1.0 / inv
        X0 = np.stack([(u - cx) / f * z, (v - cy) / f * z, z], -1)            # camera 0 = world
        tracks = []
        for k in range(4):
            pc = X0 @ ext[k][:, :3].T + ext[k][:, 3]
            uv = np.stack([f * pc[:, 0] / pc[:, 2] + cx, f * pc[:, 1] / pc[:, 2] + cy], -1)
            tracks.append(uv + rng.normal(0, 0.3, uv.shape))
        tracks = np.stack(tracks)
        init = X0 * (1 + rng.normal(0, 0.03, (P, 1)))                         # noisy depth init (like a feed-forward model)
        masks = np.ones((4, P), bool)
        rec, valid = batch_np_matrix_to_pycolmap(init, ext, Ks, tracks, np.array([size, size]), masks=masks, max_reproj_error=8.0,
                                                 shared_camera=False, camera_type="SIMPLE_PINHOLE")
        assert rec is not None
        pycolmap.bundle_adjustment(rec, pycolmap.BundleAdjustmentOptions())
        valid_idx = np.nonzero(valid)[0]
        coords = np.tile(np.array([0, 0, size, size, size, size], float), (4, 1))
        ex = B.extract_recon(rec, valid_idx, init, coords, (f, cx, cy), size=size)
        n = ex["n_ids"]
        assert n > 0.9 * valid.sum()
        # pairing: the initial points of the output are the provided ones, in the id order
        ids = ex["ids"]
        assert np.all(np.diff(ids) > 0) and set(ids) == {i for i, p3 in rec.points3D.items() if len(p3.track.elements) >= 2}
        ref_uv = np.stack([f * init[valid_idx[ids - 1], 0] / init[valid_idx[ids - 1], 2] + cx,
                           f * init[valid_idx[ids - 1], 1] / init[valid_idx[ids - 1], 2] + cy], -1)
        assert np.abs(ex["init"][:, :2] - ref_uv).max() < 1e-3
        assert np.allclose(ex["init"][:, 2], init[valid_idx[ids - 1], 2], rtol=1e-5)
        # frame-0 pixel of a BA point = the track observation in image 0 (within the track noise + BA residual)
        ob = ex["obs2d"][:, 0]; has = np.isfinite(ob[:, 0])
        assert has.mean() > 0.9 and ex["obs2d"].shape == (n, 4, 2)
        assert np.abs(ex["ba"][has, :2] - ob[has]).max() < 2.0, np.abs(ex["ba"][has, :2] - ob[has]).max()
        # every stored observation is one of the input track positions of that point, and BA points reproject close to them
        k_all = valid_idx[ids - 1]
        for fi in range(4):
            sel = np.isfinite(ex["obs2d"][:, fi, 0])
            assert np.abs(ex["obs2d"][sel, fi] - tracks[fi][k_all[sel]]).max() < 1e-3
        err, tri, behind = B.point_geometry(ex["xyz_ba"], ex["cams_M"], ex["cams_K"], ex["obs2d"])
        assert np.nanmedian(err) < 1.0 and not behind.any() and np.median(tri) > 1.0, (np.nanmedian(err), np.median(tri))
        rb, rbr, nb = B.sparse_relief(*ex["ba"].T, size, size)
        ri, rir, ni = B.sparse_relief(*ex["init"].T, size, size)
        rt, _, _ = B.sparse_relief(*np.c_[u, v, z].T, size, size)
        out[name] = (rb, rbr, ri, rt)
        print(f"  {name}: n={n} central={nb}  relief BA {rb:.4f} (robust {rbr:.4f})  init {ri:.4f}  truth {rt:.4f}")
    # planar scene: BA output flat to within the depth noise of the triangulation; init carries the 3% depth noise
    assert out["flat"][0] < 0.02 and out["flat"][2] > 0.02
    assert abs(out["curved"][0] - out["curved"][3]) < 0.25 * out["curved"][3] + 0.01


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
