"""Unit tests for the non-regression metrics and data selection (eval_nonreg.py, fetch_co3d_subset.py,
prep_eth3d.py). CPU only, synthetic data. Run: python test_eval_nonreg.py  (prints one line per test).

Covered: pose AUC on perfect / globally similarity-transformed / known-perturbed poses (analytic AUC),
translation sign ambiguity, category aggregation and bootstrap; PyTorch3D->OpenCV camera conversion;
the CO3D fast_eval random stream against a literal transcription of test_co3d.py; Umeyama recovers a
known Sim(3); nearest-neighbour Accuracy/Completeness = 0 on identical clouds and = d for a small shift;
point-map metrics (Umeyama and Umeyama+ICP) = 0 for a Sim(3)-transformed GT; median-scaled depth metrics;
ETH3D eval-resolution resize vs pi3's resize_image_depth_and_intrinsic; zero-distortion undistortion.
"""
import gzip, json, os, random, sys, tempfile, traceback
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eval_nonreg as E                                                              # noqa: E402
import fetch_co3d_subset as F                                                        # noqa: E402


def rand_rot(rng):
    q = rng.normal(size=4); q /= np.linalg.norm(q)
    w, x, y, z = q
    return np.array([[1 - 2 * y * y - 2 * z * z, 2 * x * y - 2 * w * z, 2 * x * z + 2 * w * y],
                     [2 * x * y + 2 * w * z, 1 - 2 * x * x - 2 * z * z, 2 * y * z - 2 * w * x],
                     [2 * x * z - 2 * w * y, 2 * y * z + 2 * w * x, 1 - 2 * x * x - 2 * y * y]])


def axis_angle(axis, deg):
    a = np.asarray(axis, float); a /= np.linalg.norm(a)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    th = np.deg2rad(deg)
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def rand_w2c(rng, n=10):
    out = np.zeros((n, 4, 4)); out[:, 3, 3] = 1
    for i in range(n):
        out[i, :3, :3] = rand_rot(rng); out[i, :3, 3] = rng.normal(size=3) * 2
    return out


def test_auc_perfect():
    g = rand_w2c(np.random.default_rng(0))
    r, t = E.rel_pose_errors(g, g)
    assert len(r) == 45 and r.max() < 1e-4 and t.max() < 1e-4, (r.max(), t.max())
    assert abs(E.auc_np(r, t, 30) - 1.0) < 1e-12


def test_auc_similarity_invariant():
    rng = np.random.default_rng(1)
    g = rand_w2c(rng)
    R0, t0, s = rand_rot(rng), rng.normal(size=3), 3.7
    p = np.zeros_like(g)
    for i in range(len(g)):
        c2w = np.linalg.inv(g[i])
        c2 = np.eye(4); c2[:3, :3] = R0 @ c2w[:3, :3]; c2[:3, 3] = s * R0 @ c2w[:3, 3] + t0
        p[i] = np.linalg.inv(c2)
    r, t = E.rel_pose_errors(p[:, :3], g[:, :3])
    assert r.max() < 1e-4 and t.max() < 1e-3, (r.max(), t.max())


def test_auc_known_rotation_error():
    rng = np.random.default_rng(2)
    g = rand_w2c(rng)
    p = g.copy()
    Q = np.eye(4); Q[:3, :3] = axis_angle([0.3, -1, 0.5], 12.5)
    p[0] = Q @ g[0]                                         # camera 0 rotated about its centre by 12.5 deg
    r, t = E.rel_pose_errors(p, g)
    m = np.maximum(r, t)
    assert np.allclose(np.sort(r)[-9:], 12.5, atol=1e-6) and np.sort(m)[:36].max() < 1e-4
    want = (36 * 30 / 30 + 9 * (30 - 12) / 30) / 45     # pair error 12.5 counts from bin 12 on
    assert abs(E.auc_np(r, t, 30) - want) < 1e-12, (E.auc_np(r, t, 30), want)
    assert abs(E.auc_np(r, t, 5) - 36 / 45) < 1e-12


def test_translation_sign_ambiguity():
    rng = np.random.default_rng(3)
    g = rand_w2c(rng, 2)
    p = g.copy()
    rel = g[0] @ np.linalg.inv(g[1])
    rel_f = rel.copy(); rel_f[:3, 3] *= -1                  # flipped translation direction
    p[0] = rel_f @ g[1]
    r, t = E.rel_pose_errors(p, g)
    assert r.max() < 1e-4 and t.max() < 1e-4, (r, t)


def test_co3d_aggregation_and_bootstrap():
    rng = np.random.default_rng(4)
    rows = []
    for c in ["a", "b", "c"]:
        for k in range(4 + (c == "b")):
            r, t = rng.uniform(0, 40, 45), rng.uniform(0, 40, 45)
            row = {"category": c, "seq": f"{c}{k}", "r_err": r.tolist(), "t_err": t.tolist()}
            row.update({k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in E.pair_counts(r, t).items()})
            rows.append(row)
    m = E.co3d_metrics(rows)
    want = np.mean([E.auc_np(np.concatenate([x["r_err"] for x in rows if x["category"] == c]),
                             np.concatenate([x["t_err"] for x in rows if x["category"] == c]), 30) for c in "abc"]) * 100
    assert abs(m["auc30"][0] - want) < 1e-9, (m["auc30"], want)
    s = E.summarize_co3d(rows, B=500)
    lo, hi = s["auc30"]["ci95"]
    assert lo <= s["auc30"]["mean"] <= hi and s["n_sequences"] == 13 and s["n_categories"] == 3
    # identical rows -> paired relative change exactly 0
    with tempfile.TemporaryDirectory() as d:
        for n in "ab":
            json.dump({"bench": "co3d", "rows": [dict(r, ids=[0]) for r in rows]}, open(f"{d}/{n}.json", "w"))
        res = E.compare(f"{d}/a.json", f"{d}/b.json", B=200)
        assert res["metrics"]["auc30"]["rel_change"] == 0 and res["max_abs_row_diff_deg"] == 0


def test_co3d_one_sequence_per_category_ci():
    """val-CO3D layout: one sequence per category -> bootstrap over categories, non-degenerate CI;
    identical runs -> paired change exactly 0."""
    rng = np.random.default_rng(15)
    rows = []
    for c in range(12):
        r, t = rng.uniform(0, 40 * rng.uniform(0.2, 1.5), 45), rng.uniform(0, 30, 45)
        row = {"category": f"c{c:02d}", "seq": "s", "ids": [0], "r_err": r.tolist(), "t_err": t.tolist()}
        row.update({k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in E.pair_counts(r, t).items()})
        rows.append(row)
    s = E.summarize_co3d(rows, B=500)
    lo, hi = s["auc30"]["ci95"]
    assert "categories resampled" in s["bootstrap"] and hi - lo > 1 and lo <= s["auc30"]["mean"] <= hi, s["auc30"]
    want = np.mean([E.auc_np(np.asarray(r["r_err"]), np.asarray(r["t_err"]), 30) for r in rows]) * 100
    assert abs(s["auc30"]["mean"] - want) < 1e-9
    with tempfile.TemporaryDirectory() as d:
        for n in "ab":
            json.dump({"bench": "co3d_val", "rows": rows}, open(f"{d}/{n}.json", "w"))
        res = E.compare(f"{d}/a.json", f"{d}/b.json", B=200)
        assert res["metrics"]["auc30"]["rel_change"] == 0 and res["metrics"]["auc30"]["rel_ci95"] == [0.0, 0.0]


def test_pt3d_to_opencv():
    rng = np.random.default_rng(5)
    R, T = rand_rot(rng), rng.normal(size=3)
    X = rng.normal(size=(20, 3))
    x_pt3d = X @ R + T                                     # PyTorch3D: row-vector world -> view
    E3 = F.convert_pt3d_RT_to_opencv(R, T)
    x_cv = X @ E3[:, :3].T + E3[:, 3]
    assert np.allclose(x_cv, x_pt3d * np.array([-1, -1, 1]), atol=1e-12)


def official_fast_eval_stream(annos, seed=0):
    """Literal transcription of the sampling part of test_co3d.py main()/process_sequence()."""
    random.seed(seed); np.random.seed(seed)
    picked = []
    for category in F.SEEN_CATEGORIES:
        annotation = annos[category]
        seq_names = sorted(list(annotation.keys()))
        if len(seq_names) >= 10:
            seq_names = random.sample(seq_names, 10)
        seq_names = sorted(seq_names)
        for seq_name in seq_names:
            seq_data = annotation[seq_name]
            if len(seq_data) < 50:
                continue
            bad = False
            for data in seq_data:
                if data["T"][0] + data["T"][1] + data["T"][2] > 1e5:
                    bad = True
                    break
            if bad:
                continue
            ids = np.random.choice(len(seq_data), 10, replace=False)
            picked.append((category, seq_name, [int(i) for i in ids]))
    return picked


def test_select_subset_matches_official_stream():
    rng = np.random.default_rng(6)
    annos = {}
    for ci, c in enumerate(F.SEEN_CATEGORIES):
        n_seq = [3, 9, 10, 25][ci % 4]
        annos[c] = {}
        for k in range(n_seq):
            n = int(rng.choice([20, 49, 50, 80, 202]))
            T = [0.0, 0.0, 2e5] if (ci + k) % 17 == 0 else [0.1, 0.2, 3.0]
            annos[c][f"{k:03d}_{ci}"] = [{"filepath": f"{c}/{k}/images/frame{j:06d}.jpg", "R": np.eye(3).tolist(), "T": T}
                                         for j in range(n)]
    rows, skipped = F.select_subset(annos, seed=0)
    want = official_fast_eval_stream(annos, seed=0)
    got = [(r["category"], r["seq"], r["ids"]) for r in rows]
    assert got == want, (got[:3], want[:3])
    assert any("1e5" in s["reason"] for s in skipped) and any("< 50" in s["reason"] for s in skipped)


def test_build_test_annotation():
    set_lists = {"train": [["s1", 0, "c/s1/images/frame000001.jpg"]],
                 "test": [["s2", 3, "c/s2/images/frame000004.jpg"], ["s2", 1, "c/s2/images/frame000002.jpg"],
                          ["s3", 0, "c/s3/images/frame000001.jpg"]]}
    seq = [{"sequence_name": "s2", "viewpoint_quality_score": 0.9}, {"sequence_name": "s3", "viewpoint_quality_score": 0.4}]
    vp = lambda k: {"R": np.eye(3).tolist(), "T": [k, 0, 0], "focal_length": [1, 1], "principal_point": [0, 0]}
    frames = [{"sequence_name": "s2", "frame_number": 3, "viewpoint": vp(3)},
              {"sequence_name": "s2", "frame_number": 1, "viewpoint": vp(1)},
              {"sequence_name": "s3", "frame_number": 0, "viewpoint": vp(0)}]
    a = F.build_test_annotation(set_lists, seq, frames)
    assert list(a) == ["s2"] and [d["T"][0] for d in a["s2"]] == [3, 1]   # quality filter, set-list order kept


def test_umeyama_recovers_sim3():
    rng = np.random.default_rng(7)
    X = rng.normal(size=(3, 500))
    R, c, t = rand_rot(rng), 2.3, rng.normal(size=(3, 1))
    Y = c * R @ X + t
    c2, R2, t2 = E.umeyama(X, Y)
    assert abs(c2 - c) < 1e-10 and np.allclose(R2, R, atol=1e-10) and np.allclose(t2, t, atol=1e-10)


def test_nn_dist():
    rng = np.random.default_rng(8)
    A = rng.uniform(0, 10, size=(5000, 3))
    d, _ = E.nn_dist(A, A)
    assert d.max() == 0
    g = np.stack(np.meshgrid(*[np.arange(20.0)] * 3, indexing="ij"), -1).reshape(-1, 3)
    d, _ = E.nn_dist(g + np.array([0.05, 0, 0]), g)
    assert np.allclose(d, 0.05)


def synthetic_scene(rng, S=3, H=24, W=32):
    K = np.array([[30.0, 0, W / 2], [0, 30.0, H / 2], [0, 0, 1]])
    ext = np.zeros((S, 3, 4))
    for i in range(S):
        ext[i, :3, :3] = axis_angle([0, 1, 0], 5 * i); ext[i, :3, 3] = [0.3 * i, 0, 0]
    yy, xx = np.mgrid[0:H, 0:W]
    depth = np.stack([4 + np.sin(xx / 5.0 + i) + 0.3 * np.cos(yy / 4.0) for i in range(S)]).astype(np.float64)
    depth[:, :2, :3] = -1                                   # invalid pixels
    from vggt.utils.geometry import unproject_depth_map_to_point_map
    pts = unproject_depth_map_to_point_map(depth[..., None], ext, np.repeat(K[None], S, 0))
    return depth, pts, depth > 1e-4


def test_pointmap_metrics_sim3_gt():
    rng = np.random.default_rng(9)
    depth, gt, valid = synthetic_scene(rng)
    R, c, t = rand_rot(rng), 0.37, rng.normal(size=3)
    pred = (gt - t) @ R / c                                 # inverse Sim(3) of the GT
    m = E.pointmap_metrics(pred, gt, valid, icp=False)
    assert m["acc"] < 1e-9 and m["comp"] < 1e-9 and abs(m["umeyama_scale"] - c) < 1e-9, m
    m = E.pointmap_metrics(pred, gt, valid, icp=True)
    assert m["icp_acc"] < 1e-6 and m["icp_comp"] < 1e-6 and m["icp_nc"] > 0.999, m
    noisy = pred + rng.normal(scale=0.01 / c, size=pred.shape)  # 1 cm noise after alignment
    m = E.pointmap_metrics(noisy, gt, valid, icp=True)
    assert 0.003 < m["icp_acc"] < 0.03 and 0.003 < m["acc"] < 0.03, m


def test_icp_recovers_small_rigid_motion():
    rng = np.random.default_rng(13)
    depth, gt, valid = synthetic_scene(rng, S=4, H=48, W=64)
    G = gt[valid]
    R, t = axis_angle([1, 2, -1], 1.5), np.array([0.02, -0.015, 0.01])
    P = (G - G.mean(0)) @ R.T + G.mean(0) + t               # no correspondences used by ICP
    X, T, fit, rmse = E.icp_point_to_point(P, G, thr=0.1)
    assert np.abs(X - G).max() < 2e-3 and fit > 0.999, (np.abs(X - G).max(), fit)


def test_normals():
    rng = np.random.default_rng(14)
    xy = rng.uniform(-1, 1, size=(3000, 2))
    plane = np.c_[xy, np.zeros(3000)]
    n = E.estimate_normals(plane)
    assert np.allclose(np.abs(n[:, 2]), 1, atol=1e-6)
    v = rng.normal(size=(20000, 3)); v /= np.linalg.norm(v, axis=1, keepdims=True)
    n = E.estimate_normals(v)
    assert np.median(np.abs(np.sum(n * v, 1))) > 0.99


def test_depth_metrics():
    rng = np.random.default_rng(10)
    gt = rng.uniform(1, 10, size=(4, 16, 16))
    valid = np.ones_like(gt, bool); valid[0, :4] = False
    m = E.depth_metrics(0.5 * gt, gt, valid)
    assert abs(m["depth_scale"] - 2) < 1e-12 and m["absrel"] < 1e-12 and m["d125"] == 1 and m["d103"] == 1
    pred = gt.copy(); pred[:, :, :8] *= 1.1                 # half of every view 10% too far; median scale stays 1
    pred[:, :, 8:] *= 1.0
    m = E.depth_metrics(pred, gt, valid)
    s = m["depth_scale"]
    assert abs(s - 1) < 0.1 and m["d125"] == 1 and m["n_views"] == 4


def test_eth3d_resize_matches_pi3():
    import cv2
    import prep_eth3d as P

    def pi3_resize(depth_map, intrinsic, output_width, pixel_center=True):   # pi3 cropping.py (depth/K part)
        input_resolution = np.array(depth_map.shape[::-1], dtype=np.float32)
        output_resolution = np.array([output_width, round(input_resolution[1] * (output_width / input_resolution[0]) / 14) * 14])
        depth_map = cv2.resize(depth_map, output_resolution, interpolation=cv2.INTER_NEAREST)
        intrinsic = np.copy(intrinsic)
        if pixel_center:
            intrinsic[0, 2] = intrinsic[0, 2] + 0.5; intrinsic[1, 2] = intrinsic[1, 2] + 0.5
        resize_scale = np.max(output_resolution / input_resolution)
        intrinsic[:2, :] = intrinsic[:2, :] * resize_scale
        if pixel_center:
            intrinsic[0, 2] = intrinsic[0, 2] - 0.5; intrinsic[1, 2] = intrinsic[1, 2] - 0.5
        return depth_map, intrinsic
    rng = np.random.default_rng(11)
    d = rng.uniform(1, 5, size=(4032 // 4, 6048 // 4)).astype(np.float32)
    K = np.array([[850.0, 0, 755.2], [0, 851.0, 503.9], [0, 0, 1]], np.float32)
    d1, K1 = P.resize_depth_and_K(d, K)
    d2, K2 = pi3_resize(d, K, 518)
    assert d1.shape == (350, 518) and np.array_equal(d1, d2) and np.allclose(K1, K2)


def test_undistort_equidistant():
    """D = 0 in the fisheye model is the equidistant projection: a distorted pixel at normalised radius
    r_d (= theta) lands at the pinhole radius tan(theta); depth (z) is carried over unchanged."""
    import prep_eth3d as P
    h, w = 60, 90
    K = np.array([[80.0, 0, 45.0], [0, 80.0, 30.0], [0, 0, 1]], np.float32)
    rgb = np.zeros((h, w, 3), np.uint8)
    depth = np.full((h, w), 2.0, np.float32); depth[30, 70] = 3.0; depth[5, 7] = np.inf
    rgb_u, du = P.undistort_one(rgb, depth, K, np.zeros(4), {})
    u_want = int(np.round(45 + 80 * np.tan((70 - 45) / 80)))      # 70.84 -> 71
    assert du[30, u_want] == 3.0 and np.sum(du == 3.0) == 1, (np.argwhere(du == 3.0), u_want)
    assert set(np.unique(du)) <= {0.0, 2.0, 3.0}


def test_kf5_frames():
    for sc, n in E.PI3_KF5_N.items():
        assert len(E.eth3d_frames(5 * n - 2, "pi3_kf5", 0, 0, 0)) == n
    a = E.eth3d_frames(30, "vggt_rand10", 1, 4, 0)
    assert a == E.eth3d_frames(30, "vggt_rand10", 1, 4, 0) and len(set(a)) == 10
    assert a != E.eth3d_frames(30, "vggt_rand10", 2, 4, 0)


if __name__ == "__main__":
    fails = 0
    for name, fn in [(k, v) for k, v in list(globals().items()) if k.startswith("test_")]:
        try:
            fn(); print(f"PASS {name}", flush=True)
        except Exception:
            fails += 1; print(f"FAIL {name}\n{traceback.format_exc()}", flush=True)
    print(f"{fails} failures")
    sys.exit(1 if fails else 0)
