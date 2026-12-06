"""Reviewer baseline: VGGT + its OFFICIAL bundle adjustment (BA) on the real-image print/scene twins.

Question: does standard BA (VGGT repo demo_colmap.py --use_ba: VGGSfM tracker + pycolmap BA) already make VGGT see a flat
print as flat?  Same score as the harness: q = relief of the predicted frame-0 inverse depth / GT relief of the scene twin
(relief = std of the residual of an affine plane fit of inverse depth / mean, central 80% mask; analyze_all.plane_resid and
central_mask); an item counts as 3D when q > 0.5.

Pipeline per 4-frame sequence = demo_fn(--use_ba) step by step (same defaults: 1024 px load, 518 px VGGT, aliked+sp, 4096
query points, fine tracking, vis_thresh 0.2, max_reproj_error 8, SIMPLE_PINHOLE, one camera per image, seed 42,
pycolmap.bundle_adjustment with default options), with three mechanical differences that do not change the computation:
frames are sorted by name (demo: glob order), models are built once per process (monkey-patched constructors; the demo
rebuilds tracker / DINO / extractors per call), and the result is read from memory instead of a written COLMAP folder.
Versions: pycolmap 3.10.0 and LightGlue (jytime fork) as pinned in the VGGT requirements_demo.txt, installed into a scratch
overlay.

Output per sequence (npz): BA 3D points (every point with >= 2 observations) with their pixel position in frame 0, the same
points BEFORE BA (VGGT depth at the keypoints; point-for-point pairing), the dense VGGT frame-0 depth of the same run, and
whether each point is observed in frame 0.  q is computed in the eval step from these arrays (relief of the BA points that
project inside the central mask of frame 0; GT relief from the base harness report).

Subcommands:
  select  --report R.json --out_prefix P      stratified subset (every recording; same items at every s) -> P.json, P.txt
  smoke   --scene_dir D --seq_dir SD           the unmodified demo_colmap.demo_fn on one sequence (feasibility), then our extraction
  run     --seq_list L --out_root O --shard k --n_shards N [--skip_existing]
  eval    --out_root O --report R.json --out F.json   (CPU) q_BA, P(3D), failure share, paired bootstrap over scenes
"""
import argparse, glob, json, os, sys, time, traceback
import numpy as np

S = "<scratch_root>"
R = "<project_root>"
STIM = f"{R}/stimuli/f1_ood_v2_rn/traj"
LEVELS = [0.04, 0.08, 0.16]
VGGT_DIR = f"{R}/code/third_party/vggt"
MIN_PTS = 50          # fewer BA points inside the central mask: relief undefined, counted as "too few"
FILT_ERR, FILT_TRI = 4.0, 1.5   # COLMAP mapper point filters (max reprojection error in px of the 1024 frame, min triangulation angle in deg)
LOAD_RES, VGGT_RES = 1024, 518   # demo_colmap.py: images loaded at 1024, VGGT run at 518


# ----------------------------------------------------------------------------- metric (numpy only)

def central_bounds(h, w, frac=0.8):
    """Pixel ranges [x0, x1) x [y0, y1) of analyze_all.central_mask(h, w, frac)."""
    y0, x0 = int(h * (1 - frac) / 2), int(w * (1 - frac) / 2)
    return x0, w - x0, y0, h - y0


def plane_relief(u, v, inv):
    """analyze_all.plane_resid for scattered points: affine plane fit of inv / mean(inv) on (u, v, 1), std of the residual."""
    A = np.c_[u, v, np.ones(len(u))]
    d = inv / np.mean(inv)
    coef, *_ = np.linalg.lstsq(A, d, rcond=None)
    return float(np.std(d - A @ coef))


def plane_relief_robust(u, v, inv, k=3.0):
    """Sensitivity measure: inv / median(inv); plane fit; drop points beyond k robust sigmas (1.4826 MAD) of the first fit;
    refit; std of the residual over the kept points. Not the harness statistic (outliers of triangulated points inflate the
    std there); reported next to it."""
    A = np.c_[u, v, np.ones(len(u))]
    d = inv / np.median(inv)
    coef, *_ = np.linalg.lstsq(A, d, rcond=None)
    r = d - A @ coef
    sig = 1.4826 * np.median(np.abs(r - np.median(r)))
    keep = np.abs(r - np.median(r)) <= k * max(sig, 1e-12)
    if keep.sum() < max(10, 0.5 * len(d)):
        keep = np.ones(len(d), bool)
    coef, *_ = np.linalg.lstsq(A[keep], d[keep], rcond=None)
    return float(np.std((d - A @ coef)[keep]))


def sparse_relief(u, v, z, h, w, min_pts=MIN_PTS, frac=0.8):
    """Relief of scattered points of one frame: keep z > 0 with (u, v) inside the central mask of the (h, w) frame.
    Returns (relief, relief_robust, n_used); NaN when fewer than min_pts points are left."""
    u, v, z = (np.asarray(a, float) for a in (u, v, z))
    x0, x1, y0, y1 = central_bounds(h, w, frac)
    ok = np.isfinite(u) & np.isfinite(v) & np.isfinite(z) & (z > 0) & (u >= x0) & (u < x1) & (v >= y0) & (v < y1)
    n = int(ok.sum())
    if n < min_pts:
        return float("nan"), float("nan"), n
    inv = 1.0 / z[ok]
    return plane_relief(u[ok], v[ok], inv), plane_relief_robust(u[ok], v[ok], inv), n


def sites_stats(u, v, z, h, w, gtf, dense=None):
    """Sampling-matched statistics of scattered points of frame 0: relief of the points, of the GT inverse depth and (optionally)
    of a dense depth map, all at the SAME pixels (nearest pixel; points inside the central mask with z > 0 and a valid GT, and
    a valid dense depth, there). Dividing the points' relief by the GT relief at the same sites removes the effect of WHERE the
    keypoints sit (they favour textured, mid-depth regions; the harness GT relief is over every pixel). NaN below MIN_PTS."""
    u, v, z = (np.asarray(a, float) for a in (u, v, z))
    x0, x1, y0, y1 = central_bounds(h, w)
    ok = np.isfinite(u) & np.isfinite(v) & np.isfinite(z) & (z > 0) & (u >= x0) & (u < x1) & (v >= y0) & (v < y1)
    iu = np.clip(np.round(u[ok]).astype(int), 0, w - 1); iv = np.clip(np.round(v[ok]).astype(int), 0, h - 1)
    g = gtf[iv, iu]
    good = g > 0
    if dense is not None:
        d = dense[iv, iu]
        good &= d > 0
    n = int(good.sum())
    nan = float("nan")
    if n < MIN_PTS:
        return {"r": nan, "rob": nan, "rg": nan, "rd": nan, "n": n}
    uu, vv, zz, gg = u[ok][good], v[ok][good], z[ok][good], g[good]
    return {"r": plane_relief(uu, vv, 1 / zz), "rob": plane_relief_robust(uu, vv, 1 / zz), "rg": plane_relief(uu, vv, 1 / gg),
            "rd": plane_relief(uu, vv, 1 / d[good]) if dense is not None else nan, "n": n}


def to_original(uv_sq, coords, size=LOAD_RES):
    """Pixel coordinates in the square padded frame (load_and_preprocess_images_square, side `size`) -> original frame.
    coords = [x1, y1, x2, y2, W, H] of that frame (position of the original pixels inside the square)."""
    x1, y1, W, H = coords[0], coords[1], coords[4], coords[5]
    ratio = max(W, H) / size
    uv = np.asarray(uv_sq, float)
    return np.stack([(uv[..., 0] - x1) * ratio, (uv[..., 1] - y1) * ratio], -1)


def project_cam0(xyz, M0, f, cx, cy):
    """World points -> camera of image 0 (cam_from_world M0 = [R|t], 3x4) -> pixels (SIMPLE_PINHOLE). Returns u, v, z."""
    xyz = np.asarray(xyz, float)
    pc = xyz @ M0[:, :3].T + M0[:, 3]
    z = pc[:, 2]
    zs = np.where(np.abs(z) > 1e-12, z, 1e-12)
    return f * pc[:, 0] / zs + cx, f * pc[:, 1] / zs + cy, z


def point_geometry(xyz, cams_M, cams_K, obs2d):
    """Per 3D point of a multi-view reconstruction: mean reprojection error (pixels of the frame the observations and cams_K
    are expressed in) and largest triangulation angle (deg) between the rays of the cameras that observe it; also whether
    any observing camera sees it behind the image plane. xyz (N, 3) world; cams_M (C, 3, 4) cam_from_world; cams_K (C, 3)
    = f, cx, cy; obs2d (N, C, 2), NaN where the point is not observed. These are COLMAP's own point filters (mapper
    defaults: reprojection error <= 4 px, triangulation angle >= 1.5 deg)."""
    xyz = np.asarray(xyz, float); obs2d = np.asarray(obs2d, float)
    N, C = obs2d.shape[:2]
    seen = np.isfinite(obs2d[..., 0])
    Rm, tm = cams_M[:, :, :3].astype(float), cams_M[:, :, 3].astype(float)
    cen = -np.einsum("cij,ci->cj", Rm, tm)                                    # camera centres: -R^T t
    err = np.full((N, C), np.nan); behind = np.zeros(N, bool)
    rays = np.zeros((N, C, 3))
    for c in range(C):
        pc = xyz @ Rm[c].T + tm[c]
        z = pc[:, 2]
        zs = np.where(np.abs(z) > 1e-12, z, 1e-12)
        u = cams_K[c, 0] * pc[:, 0] / zs + cams_K[c, 1]; v = cams_K[c, 0] * pc[:, 1] / zs + cams_K[c, 2]
        err[:, c] = np.hypot(u - obs2d[:, c, 0], v - obs2d[:, c, 1])
        behind |= seen[:, c] & (z <= 0)
        d = xyz - cen[c]
        rays[:, c] = d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-12)
    err = np.where(seen, err, np.nan)
    with np.errstate(invalid="ignore"):
        err_mean = np.nanmean(err, axis=1)
    tri = np.zeros(N)
    for i in range(C):
        for j in range(i + 1, C):
            ok = seen[:, i] & seen[:, j]
            ang = np.degrees(np.arccos(np.clip((rays[:, i] * rays[:, j]).sum(1), -1.0, 1.0)))
            tri = np.where(ok, np.maximum(tri, ang), tri)
    return err_mean, tri, behind


# ----------------------------------------------------------------------------- subset selection

def select_items(rep, caps=None, seed=0, levels=LEVELS):
    """Stratified subset: per set, items that exist (print and scene) at EVERY level in `levels`; per recording at most
    caps[set] items, chosen systematically (evenly spaced in frame index, random offset), so that every recording is
    represented and all levels use the same source frames. Returns a list of dicts."""
    from ood_scenes import ood_scene
    caps = caps or {"oodtum": 5, "oodeth": 4}
    rng = np.random.default_rng(seed)
    need = [str(s) for s in levels]
    out = []
    for st in ["oodtum", "oodeth"]:
        rows = rep[f"f1_{st}_rows"]
        pool = sorted(it for it, d in rows.items() if all(k in d and "print" in d[k] and "scene" in d[k] for k in need))
        by_rec = {}
        for it in pool:
            by_rec.setdefault(it.rsplit("_", 1)[0], []).append(it)
        for rec, its in sorted(by_rec.items()):
            its = sorted(its, key=lambda x: int(x.rsplit("_", 1)[1]))
            k = min(caps[st], len(its))
            pos = np.floor((np.arange(k) + rng.random()) * len(its) / k).astype(int)
            for p in pos:
                out.append({"set": st, "item": its[p], "rec": rec, "scene": ood_scene(rec)})
    return out


def seq_dir(item, s, cls):
    return f"{STIM}/{cls}/s{s:.4f}/{item}"


def cmd_select(a):
    rep = json.load(open(a.report))
    items = select_items(rep, seed=a.seed)
    missing = [seq_dir(i["item"], s, c) for i in items for s in LEVELS for c in ("print", "scene")
               if not os.path.isdir(seq_dir(i["item"], s, c))]
    assert not missing, f"missing sequence dirs, e.g. {missing[:3]}"
    json.dump({"levels": LEVELS, "seed": a.seed, "items": items}, open(a.out_prefix + ".json", "w"), indent=1)
    lines = [seq_dir(i["item"], s, c) for i in sorted(items, key=lambda x: x["item"]) for s in LEVELS for c in ("print", "scene")]
    open(a.out_prefix + ".txt", "w").write("\n".join(lines) + "\n")
    for st in ("oodtum", "oodeth"):
        sub = [i for i in items if i["set"] == st]
        print(st, "items", len(sub), "recordings", len({i["rec"] for i in sub}), "scenes", len({i["scene"] for i in sub}))
    print("sequences", len(lines))


# ----------------------------------------------------------------------------- BA pipeline (needs torch, vggt, pycolmap)

def setup_env():
    """Import the official demo module and make its constructors build-once. Returns the demo module."""
    sys.path.insert(0, VGGT_DIR)
    import torch
    import demo_colmap as dc                       # official demo: run_VGGT, demo_fn
    import vggt.dependency.track_predict as tp
    import vggt.dependency.vggsfm_utils as vu
    cache = {}

    orig_build = vu.build_vggsfm_tracker
    def build_cached(model_path=None):
        if "tracker" not in cache:
            cache["tracker"] = orig_build(model_path)
        return cache["tracker"]
    tp.build_vggsfm_tracker = build_cached

    orig_init = vu.initialize_feature_extractors
    def init_cached(*args, **kw):
        key = ("ext", args, tuple(sorted(kw.items())))
        if key not in cache:
            cache[key] = orig_init(*args, **kw)
        return cache[key]
    tp.initialize_feature_extractors = init_cached

    orig_hub_load = torch.hub.load
    def hub_load_cached(repo, name=None, *args, **kw):
        if isinstance(repo, str) and repo.startswith("facebookresearch/dinov2"):
            key = ("dino", repo, name)
            if key not in cache:
                cache[key] = orig_hub_load(repo, name, *args, **kw)
            return cache[key]
        return orig_hub_load(repo, name, *args, **kw)
    torch.hub.load = hub_load_cached
    return dc


def vggt_weights():
    return glob.glob(f"{R}/hf_cache/hub/models--facebook--VGGT-1B/snapshots/*/model.pt")[0]


def load_vggt(device):
    from vggt.models.vggt import VGGT
    import torch
    model = VGGT()
    model.load_state_dict(torch.load(vggt_weights(), map_location="cpu"))
    return model.eval().to(device)


def seed_all(seed):
    import random, torch
    np.random.seed(seed); torch.manual_seed(seed); random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def extract_recon(rec, valid_idx, init_pts, orig_coords, K0_init, size=LOAD_RES):
    """Arrays of a BA output. Points with >= 2 observations only (tracks with fewer have no constraint). For every point (sorted
    by id): BA xyz, initial xyz (VGGT depth; same point before BA), the observations in every image (original-frame pixels,
    NaN if none) and the pixel position / depth in image 0 ("ba" and "init": u, v, z). Pixel positions of the BA points come
    from the refined camera of image 0, those of the initial points from the camera of image 0 before BA (K0_init: f, cx, cy
    at `size` px); both are in original-frame pixels. orig_coords (C, 6): [x1, y1, x2, y2, W, H] of every image."""
    img_ids = sorted(rec.images.keys())
    img0 = rec.images[img_ids[0]]
    cam0 = rec.cameras[img0.camera_id]
    p = np.asarray(cam0.params, float)            # SIMPLE_PINHOLE: f, cx, cy at `size` px
    M0 = np.asarray(img0.cam_from_world.matrix(), float)
    obs = {}
    for fi, iid in enumerate(img_ids):
        for p2 in rec.images[iid].points2D:
            if p2.has_point3D():
                obs.setdefault(p2.point3D_id, {})[fi] = np.asarray(p2.xy, float)
    ids, xyz, ntr = [], [], []
    for pid, p3 in rec.points3D.items():
        n = len(p3.track.elements)
        if n >= 2:
            ids.append(pid); xyz.append(np.asarray(p3.xyz, float)); ntr.append(n)
    order = np.argsort(ids)                         # point-map iteration order is arbitrary: sort by id
    ids = np.asarray(ids, np.int64)[order]; xyz = np.asarray(xyz, float).reshape(-1, 3)[order]; ntr = np.asarray(ntr, np.int32)[order]
    init = np.asarray(init_pts)[valid_idx[ids - 1]].astype(float) if len(ids) else np.zeros((0, 3))
    out = {"n_ids": len(ids), "ids": ids, "n_track": ntr, "f0": float(p[0]), "M0": M0, "xyz_ba": xyz.astype(np.float32),
           "xyz_init": init.astype(np.float32)}
    for name, pts, kk in (("ba", xyz, p), ("init", init, K0_init)):
        u, v, z = project_cam0(pts, M0, kk[0], kk[1], kk[2]) if len(pts) else (np.zeros(0),) * 3
        uv = to_original(np.stack([u, v], -1), orig_coords[0], size) if len(pts) else np.zeros((0, 2))
        out[name] = np.c_[uv, z].astype(np.float32)
    ob = np.full((len(ids), len(img_ids), 2), np.nan)
    for k, pid in enumerate(ids):
        for fi, xy in obs.get(pid, {}).items():
            ob[k, fi] = to_original(xy, orig_coords[fi], size)
    out["obs2d"] = ob.astype(np.float32)
    out["obs0"] = out["obs2d"][:, 0]
    cams_M, cams_K = [], []
    for fi, iid in enumerate(img_ids):
        im = rec.images[iid]; c = rec.cameras[im.camera_id]; pr = np.asarray(c.params, float)
        ratio = max(orig_coords[fi][4], orig_coords[fi][5]) / size
        cams_M.append(np.asarray(im.cam_from_world.matrix(), float))
        cams_K.append([pr[0] * ratio, (pr[1] - orig_coords[fi][0]) * ratio, (pr[2] - orig_coords[fi][1]) * ratio])
    out["cams_M"] = np.stack(cams_M).astype(np.float32)
    out["cams_K"] = np.asarray(cams_K, np.float32)      # f, cx, cy in ORIGINAL-frame pixels (after BA)
    return out


def run_sequence(sd, dc, model, device, dtype, seed=42):
    """One sequence = demo_fn(--use_ba) step by step. Returns (arrays, info). The dense VGGT stage is kept even when tracking
    or BA fails (info["status"] = "fail", info["reason"]); a failure of the dense stage itself raises."""
    import torch, pycolmap
    from vggt.utils.load_fn import load_and_preprocess_images_square
    from vggt.utils.geometry import unproject_depth_map_to_point_map
    from vggt.dependency.track_predict import predict_tracks
    from vggt.dependency.np_to_pycolmap import batch_np_matrix_to_pycolmap
    info = {}
    t0 = time.time()
    seed_all(seed)
    paths = sorted(glob.glob(os.path.join(sd, "[0-9][0-9].png")))
    assert len(paths) == 4, f"expected 4 frames in {sd}, found {len(paths)}"
    images, coords = load_and_preprocess_images_square(paths, LOAD_RES)
    images = images.to(device)
    coords = coords.numpy().astype(float)
    extrinsic, intrinsic, depth_map, depth_conf = dc.run_VGGT(model, images, dtype, VGGT_RES)
    points_3d = unproject_depth_map_to_point_map(depth_map, extrinsic, intrinsic)
    info["t_vggt"] = time.time() - t0
    h, w = int(coords[0][5]), int(coords[0][4])
    info.update(h=h, w=w)
    arrays = {"dense0": depth_map[0, :, :, 0].astype(np.float16), "conf0": depth_conf[0].astype(np.float16),
              "coords0": coords[0].astype(np.float32), "extr_init": extrinsic.astype(np.float32)}
    try:
        image_size = np.array(images.shape[-2:])
        scale = LOAD_RES / VGGT_RES
        t1 = time.time()
        with torch.cuda.amp.autocast(dtype=dtype):
            pred_tracks, pred_vis, pred_confs, pts3d_t, points_rgb = predict_tracks(
                images, conf=depth_conf, points_3d=points_3d, masks=None, max_query_pts=4096, query_frame_num=8,
                keypoint_extractor="aliked+sp", fine_tracking=True)
            torch.cuda.empty_cache()
        info["t_tracks"] = time.time() - t1
        info["n_tracks"] = int(pred_tracks.shape[1])
        intrinsic = intrinsic.copy(); intrinsic[:, :2, :] *= scale
        track_mask = pred_vis > 0.2
        t2 = time.time()
        rec, valid = batch_np_matrix_to_pycolmap(pts3d_t, extrinsic, intrinsic, pred_tracks, image_size, masks=track_mask,
                                                 max_reproj_error=8.0, shared_camera=False, camera_type="SIMPLE_PINHOLE",
                                                 points_rgb=points_rgb)
        if rec is None:
            raise ValueError("No reconstruction can be built with BA (fewer than 64 inlier tracks in some frame)")
        info["n_valid_tracks"] = int(valid.sum())
        t3 = time.time()
        pycolmap.bundle_adjustment(rec, pycolmap.BundleAdjustmentOptions())
        info["t_convert"], info["t_ba"] = t3 - t2, time.time() - t3
        valid_idx = np.nonzero(valid)[0]
        K0 = intrinsic[0]
        ex = extract_recon(rec, valid_idx, pts3d_t, coords, (0.5 * (K0[0, 0] + K0[1, 1]), K0[0, 2], K0[1, 2]))
        info["n_pts_ba"] = int(ex["n_ids"])
        arrays.update({"ba": ex["ba"], "init": ex["init"], "obs2d": ex["obs2d"], "n_track": ex["n_track"], "ids": ex["ids"],
                       "xyz_ba": ex["xyz_ba"], "xyz_init": ex["xyz_init"], "M0": ex["M0"].astype(np.float32),
                       "cams_M": ex["cams_M"], "cams_K": ex["cams_K"]})
        rb, rbr, nb = sparse_relief(*ex["ba"][:, [0, 1, 2]].T, h, w)
        ri, rir, ni = sparse_relief(*ex["init"][:, [0, 1, 2]].T, h, w)
        info.update(relief_ba=rb, relief_ba_rob=rbr, n_central_ba=nb, relief_init=ri, relief_init_rob=rir, n_central_init=ni)
        info["status"] = "ok"
    except Exception as e:                                        # tracking / BA failure is a result, not a crash
        info["status"] = "fail"; info["reason"] = f"{type(e).__name__}: {str(e)[:200]}"
        if "out of memory" in str(e).lower():
            torch.cuda.empty_cache()
    info["t_total"] = time.time() - t0
    return arrays, info


def cmd_run(a):
    import torch
    dc = setup_env()
    device = "cuda"
    dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    model = load_vggt(device)
    seqs = [l.strip() for l in open(a.seq_list) if l.strip()]
    order = np.random.default_rng(a.order_seed).permutation(len(seqs))      # same order in every shard: each shard is a mix
    seqs = [seqs[i] for i in order][a.shard::a.n_shards]
    if a.limit:
        seqs = seqs[:a.limit]
    os.makedirs(a.out_root, exist_ok=True)
    jl = open(os.path.join(a.out_root, f"summary_shard{a.shard:03d}of{a.n_shards:03d}.jsonl"), "a")
    print(f"[ba] shard {a.shard}/{a.n_shards}: {len(seqs)} sequences, gpu={torch.cuda.get_device_name(0)}, dtype={dtype}", flush=True)
    t_start = time.time(); n_ok = n_fail = 0
    for i, sd in enumerate(seqs):
        key = sd.rstrip("/").replace("/", "__")[-180:]
        of = os.path.join(a.out_root, key + ".npz")
        if a.skip_existing and os.path.exists(of):
            continue
        meta = json.load(open(os.path.join(sd, "meta.json")))
        rec = {"seq_dir": sd, "item": os.path.basename(sd), "s": meta["s"], "cls": meta["cls"]}
        rng = np.random.default_rng(a.shard)
        for attempt in range(6):                                  # CUDA OOM = another process on the GPU peaked: wait and retry
            try:
                with torch.no_grad():
                    arrays, info = run_sequence(sd, dc, model, device, dtype, seed=a.seed)
                err = info.get("reason", "") if info["status"] == "fail" else ""
            except Exception as e:                                # the dense stage itself failed
                arrays, info, err = None, {"status": "fail", "reason": f"dense stage {type(e).__name__}: {str(e)[:200]}"}, str(e)
            if "out of memory" in err.lower() and attempt < 5:
                torch.cuda.empty_cache(); time.sleep(3 + 6 * rng.random())
                continue
            break
        rec["n_retry"] = attempt
        if arrays is not None:
            np.savez_compressed(of, **arrays, seq_dir=sd)
        rec.update(info)
        if info["status"] == "ok":
            n_ok += 1
        else:
            n_fail += 1
            print(f"[ba] FAIL {sd}: {info['reason']}", flush=True)
        jl.write(json.dumps(rec) + "\n"); jl.flush()
        if i % a.log_every == 0:
            el = time.time() - t_start
            print(f"[ba] {i + 1}/{len(seqs)} ok={n_ok} fail={n_fail} {el / (i + 1):.1f}s/seq last={rec.get('t_total', 0):.1f}s "
                  f"mem={torch.cuda.max_memory_allocated() / 2**30:.1f}GB", flush=True)
    print(f"[ba] done ok={n_ok} fail={n_fail} in {time.time() - t_start:.0f}s", flush=True)


def cmd_smoke(a):
    """Feasibility: the UNMODIFIED demo_colmap.demo_fn(--use_ba) on one sequence; only the weight lookup is local."""
    import torch
    dc = setup_env()
    pt = vggt_weights()
    orig = torch.hub.load_state_dict_from_url
    def patched(url, *aa, **kk):
        if url.endswith("VGGT-1B/resolve/main/model.pt"):
            return torch.load(pt, map_location="cpu")
        return orig(url, *aa, **kk)
    torch.hub.load_state_dict_from_url = patched
    og = dc.glob.glob
    dc.glob.glob = lambda p: sorted(og(p))                   # keep frame order (demo: arbitrary glob order)
    os.makedirs(os.path.join(a.scene_dir, "images"), exist_ok=True)
    for f in sorted(glob.glob(os.path.join(a.seq_dir, "[0-9][0-9].png"))):
        dst = os.path.join(a.scene_dir, "images", os.path.basename(f))
        if not os.path.exists(dst):
            os.symlink(f, dst)
    sys.argv = ["demo_colmap.py", "--scene_dir", a.scene_dir, "--use_ba"]
    args = dc.parse_args()
    t0 = time.time()
    with torch.no_grad():
        dc.demo_fn(args)
    print(f"[smoke] demo_fn finished in {time.time() - t0:.1f}s", flush=True)
    import pycolmap
    rec = pycolmap.Reconstruction(os.path.join(a.scene_dir, "sparse"))
    print("[smoke] reconstruction:", rec.summary(), flush=True)
    # same extraction on the written reconstruction (cameras were rescaled to the original image size by the demo)
    img0 = rec.images[1]; cam0 = rec.cameras[img0.camera_id]
    p = np.asarray(cam0.params, float); M0 = np.asarray(img0.cam_from_world.matrix(), float)
    xyz = np.array([q.xyz for q in rec.points3D.values() if len(q.track.elements) >= 2]).reshape(-1, 3)
    u, v, z = project_cam0(xyz, M0, p[0], p[1], p[2])
    h, w = int(cam0.height), int(cam0.width)
    rb, rbr, nb = sparse_relief(u, v, z, h, w)
    print(f"[smoke] demo reconstruction: {len(xyz)} points, central {nb}, relief {rb:.5f} robust {rbr:.5f}", flush=True)


# ----------------------------------------------------------------------------- eval (CPU)

def load_run(out_root):
    """summary records of every shard, last record per sequence wins."""
    recs = {}
    for f in sorted(glob.glob(os.path.join(out_root, "summary_shard*.jsonl"))):
        for l in open(f):
            if l.strip():
                r = json.loads(l); recs[r["seq_dir"]] = r
    return recs


def gt_depth_scene(sd):
    return np.load(os.path.join(sd.replace("/print/", "/scene/"), "gt_depth.npz"))["depth"][0].astype(np.float32)


def seq_metrics(sd, rec, rep_rows, rep_rel):
    """All q variants of one sequence from the saved arrays. rg = GT relief of the scene twin (base report)."""
    from analyze_all import plane_resid, central_mask, resize_to
    item = os.path.basename(sd)
    st = "oodtum" if item.startswith("tum-") else "oodeth"
    key = next(k for k in rep_rows[st][item] if abs(float(k) - rec["s"]) < 1e-9)
    rg = float(rep_rel[st][item][key]); qb = float(rep_rows[st][item][key][rec["cls"]])
    out = {"set": st, "item": item, "s": float(rec["s"]), "cls": rec["cls"], "rg": rg, "q_base": qb, "status": rec["status"],
           "reason": rec.get("reason", "")}
    fn = os.path.join(rec["out_root"], rec["seq_dir"].rstrip("/").replace("/", "__")[-180:] + ".npz")
    if not os.path.exists(fn):
        return out
    z = np.load(fn)
    h, w = rec["h"], rec["w"]
    dense = z["dense0"].astype(np.float32)
    gt = resize_to(gt_depth_scene(sd), *dense.shape)
    m = central_mask(*dense.shape) & (gt > 0) & (dense > 0)
    out["q_dense"] = plane_resid(1 / dense, m) / max(rg, 1e-9)
    if rec["status"] != "ok":
        return out
    ob = z["obs2d"][:, 0]; has = np.isfinite(ob[:, 0])          # observation in frame 0 (pixel position = the observation)
    for name in ("ba", "init"):
        a_ = z[name]
        r_, rr_, n_ = sparse_relief(a_[:, 0], a_[:, 1], a_[:, 2], h, w)
        out[f"q_{name}"], out[f"q_{name}_rob"], out[f"n_{name}"] = r_ / max(rg, 1e-9), rr_ / max(rg, 1e-9), n_
        r0, rr0, n0 = sparse_relief(ob[has, 0], ob[has, 1], a_[has, 2], h, w)
        out[f"q_{name}_obs0"], out[f"n_{name}_obs0"] = r0 / max(rg, 1e-9), n0
    # SfM-standard point filters on the BA points (COLMAP mapper defaults: reprojection error <= 4 px of the 1024 frame,
    # triangulation angle >= 1.5 deg, positive depth); the initial points are cut with the same mask (same points)
    err, tri, behind = point_geometry(z["xyz_ba"], z["cams_M"], z["cams_K"], z["obs2d"])
    ratio = max(h, w) / LOAD_RES
    keep = np.isfinite(err) & (err <= FILT_ERR * ratio) & (tri >= FILT_TRI) & ~behind
    for name in ("ba", "init"):
        a_ = z[name]
        r_, _, n_ = sparse_relief(a_[keep, 0], a_[keep, 1], a_[keep, 2], h, w)
        out[f"q_{name}_filt"], out[f"n_{name}_filt"] = r_ / max(rg, 1e-9), n_
    out["n_pts"] = int(len(err)); out["frac_keep"] = float(keep.mean()) if len(err) else 0.0
    out["tri_med"] = float(np.median(tri)) if len(tri) else float("nan")
    fin = np.isfinite(err)
    out["err_med_1024"] = float(np.median(err[fin]) / ratio) if fin.any() else float("nan")
    out["frac_tracks_kept"] = float(rec["n_valid_tracks"] / max(rec["n_tracks"], 1)) if "n_tracks" in rec else float("nan")
    # sampling-matched variants: points' relief / GT relief at the SAME pixels; dense VGGT depth sampled at those pixels
    gtf = resize_to(gt_depth_scene(sd), h, w)
    dense_hw = dense if dense.shape == (h, w) else resize_to(dense, h, w)
    for name, pts in (("ba", z["ba"]), ("init", z["init"]), ("ba_filt", z["ba"][keep]), ("init_filt", z["init"][keep])):
        st_ = sites_stats(pts[:, 0], pts[:, 1], pts[:, 2], h, w, gtf, dense_hw)
        den = max(st_["rg"], 1e-9) if st_["rg"] == st_["rg"] else float("nan")
        out[f"q_{name}_sg"], out[f"q_{name}_sg_rob"], out[f"n_{name}_sg"] = st_["r"] / den, st_["rob"] / den, st_["n"]
        out[f"q_dsites_{name}"] = st_["rd"] / den
    out["n_track_mean"] = float(np.mean(z["n_track"])) if len(z["n_track"]) else 0.0
    return out


def boot_paired(cid, C, mask, a_ind, b_ind, valid, draws):
    """Paired cluster bootstrap of mean(a) - mean(b) over the items in `mask` with `valid`; clusters resampled together."""
    mk = mask & valid
    if not mk.any():
        return None
    n_c = np.bincount(cid[mk], minlength=C).astype(float)
    sa = np.bincount(cid[mk], weights=a_ind[mk].astype(float), minlength=C)
    sb = np.bincount(cid[mk], weights=b_ind[mk].astype(float), minlength=C)
    N = n_c[draws].sum(1)
    D = (sa[draws].sum(1) - sb[draws].sum(1)) / np.maximum(N, 1)
    lo, hi = np.percentile(D[N > 0], [2.5, 97.5])
    return {"a": float(a_ind[mk].mean()), "b": float(b_ind[mk].mean()), "diff": float(a_ind[mk].mean() - b_ind[mk].mean()),
            "ci": [float(lo), float(hi)], "n": int(mk.sum()), "n_scenes": int((n_c > 0).sum())}


def cmd_eval(a):
    from ood_scenes import ood_scene
    rep = json.load(open(a.report))
    rows = {st: rep[f"f1_{st}_rows"] for st in ("oodtum", "oodeth")}
    rel = {st: rep[f"f1_{st}_relief"] for st in ("oodtum", "oodeth")}
    recs = load_run(a.out_root)
    for r in recs.values():
        r["out_root"] = a.out_root
    from multiprocessing import Pool
    global _EV
    _EV = (rows, rel)
    items = list(recs.items())
    with Pool(int(os.environ.get("SLURM_CPUS_PER_TASK", "4"))) as pool:
        res = pool.map(_ev_one, items, chunksize=16)
    if a.rba_recs and os.path.exists(a.rba_recs):
        # frozen RBA-select rule (ops/LOG.md 23 Oct 03:30; rba_test_eval.py "final"): a switched item has q = 0 (exact plane),
        # otherwise the base q stays -> same items, same scenes, head-to-head with BA
        sw = {}
        for r in json.load(open(a.rba_recs)):
            if r["set"] in ("oodtum", "oodeth"):
                on = bool(r["gate"] and r["lr0"] > 5000 and r["lr0"] >= r["lrm"] and (r["rmax"] == r["rmax"]) and r["rmax"] < 0.3)
                sw[(r["set"], r["item"], round(float(r["s"]), 6), r["cls"])] = (on, float(r["q"]))
        n_att = 0
        for r in res:
            k = (r["set"], r["item"], round(r["s"], 6), r["cls"])
            if k in sw:
                assert abs(sw[k][1] - r["q_base"]) < 1e-6, (k, sw[k], r["q_base"])      # same base q as the harness report
                r["rba_switched"] = sw[k][0]; r["q_rba"] = 0.0 if sw[k][0] else r["q_base"]; n_att += 1
        print(f"[eval] RBA-select decisions attached to {n_att} of {len(res)} sequences", flush=True)
    json.dump(res, open(a.out + ".rows.json", "w"))
    print_tables(summarize(res, a.out, a.n_boot))


_EV = None


def _ev_one(kv):
    sd, rec = kv
    return seq_metrics(sd, rec, *_EV)


VARIANTS = {            # name: (q key, count key); every variant is valid where BA ran and >= MIN_PTS points are in the central mask
    "ba": ("q_ba", "n_ba"), "ba_filt": ("q_ba_filt", "n_ba_filt"), "ba_rob": ("q_ba_rob", "n_ba"),
    "ba_obs0": ("q_ba_obs0", "n_ba_obs0"), "init": ("q_init", "n_init"),
    # sampling-matched (GT relief at the same pixels): BA, BA + COLMAP filters, same points before BA, dense VGGT at the same pixels
    "ba_sg": ("q_ba_sg", "n_ba_sg"), "ba_filt_sg": ("q_ba_filt_sg", "n_ba_filt_sg"), "ba_sg_rob": ("q_ba_sg_rob", "n_ba_sg"),
    "init_sg": ("q_init_sg", "n_init_sg"), "dsites": ("q_dsites_ba", "n_ba_sg")}


def summarize(res, out_path, n_boot=2000, seed=0):
    """P(3D) = P(q > 0.5) per set / s / twin class, failure shares, and paired bootstrap over physical scenes (the same resampled
    scenes for every method). Cells: prints per s; scenes (GT relief >= 0.02, the OOD-real near-planar rule) per s and pooled."""
    from ood_scenes import ood_scene
    out = {"n_sequences": len(res), "n_boot": n_boot, "variants": {k: v[0] for k, v in VARIANTS.items()}, "sets": {}}
    rng = np.random.default_rng(seed)
    for st in ("oodtum", "oodeth"):
        R_ = [r for r in res if r["set"] == st]
        if not R_:
            continue
        scene_of = lambda r: ood_scene(r["item"].rsplit("_", 1)[0])
        scenes = sorted({scene_of(r) for r in R_}); C = len(scenes)
        cid = np.array([scenes.index(scene_of(r)) for r in R_])
        draws = rng.integers(0, C, size=(n_boot, C))
        arr = lambda key, d=np.nan: np.array([r.get(key, d) for r in R_], float)
        cls = np.array([r["cls"] for r in R_]); s_ = arr("s"); rg = arr("rg")
        levels = sorted({float(x) for x in s_})
        ok = np.array([r["status"] == "ok" for r in R_])
        q = {k: arr(k) for k in ["q_base", "q_dense", "q_ba_filt", "q_ba_sg_rob", "q_rba"] + [v[0] for v in VARIANTS.values()]}
        ind = {k: np.where(np.isfinite(v), v > 0.5, False) for k, v in q.items()}
        valid = {n: ok & np.isfinite(q[qk]) & (arr(ck, 0) >= MIN_PTS) for n, (qk, ck) in VARIANTS.items()}
        has_dense = np.isfinite(q["q_dense"])
        sc_ok = rg >= 0.02
        res_st = {"n": len(R_), "n_scenes": C, "per_s": {}, "paired": {}}

        def cell(c, mask):
            row = {"n": int(mask.sum()), "n_ran_ok": int((mask & ok).sum()),
                   "fail": float((mask & ~ok).sum() / mask.sum()),
                   "few": float((mask & ok & ~valid["ba"]).sum() / mask.sum()),
                   "fail_or_few": float((mask & ~valid["ba"]).sum() / mask.sum()),
                   "few_total": float((mask & ok & (arr("n_pts", 0) < MIN_PTS)).sum() / mask.sum()),   # < 50 BA points in total
                   "p3d_base_all": float(ind["q_base"][mask].mean()),
                   "p3d_dense_all": float(ind["q_dense"][mask & has_dense].mean()) if (mask & has_dense).any() else None,
                   "n_dense": int((mask & has_dense).sum())}
            has_r = mask & np.isfinite(q["q_rba"])
            row["p3d_rba"] = float(ind["q_rba"][has_r].mean()) if has_r.any() else None
            row["n_rba"] = int(has_r.sum())
            mv0 = mask & valid["ba"]                                  # median q over the items where BA gave a relief
            for k in ("q_base", "q_dense", "q_ba", "q_ba_filt", "q_init", "q_ba_sg", "q_init_sg", "q_dsites_ba"):
                row[f"med_{k}"] = float(np.nanmedian(q[k][mv0])) if mv0.any() else None
            for n, (qk, ck) in VARIANTS.items():
                mv = mask & valid[n]
                row[f"n_valid_{n}"] = int(mv.sum())
                row[f"p3d_{n}"] = float(ind[qk][mv].mean()) if mv.any() else None
                row[f"p3d_base_on_{n}"] = float(ind["q_base"][mv].mean()) if mv.any() else None
                row[f"p3d_dense_on_{n}"] = float(ind["q_dense"][mv & has_dense].mean()) if (mv & has_dense).any() else None
            return row

        for s in levels:
            for c in ("print", "scene"):
                m = (s_ == s) & (cls == c) & (sc_ok if c == "scene" else True)
                if m.any():
                    res_st["per_s"][f"{c}_s{s}"] = cell(c, m)
        m = (cls == "scene") & sc_ok
        if m.any():
            res_st["per_s"]["scene_pooled"] = cell("scene", m)
        m = (cls == "print")
        if m.any():
            res_st["per_s"]["print_pooled"] = cell("print", m)

        def paired(name, a_key, b_key, mask, valid_mask):
            t = boot_paired(cid, C, mask, ind[a_key], ind[b_key], valid_mask, draws)
            if t:
                res_st["paired"][name] = t

        for n in ("ba", "ba_filt", "ba_rob", "ba_obs0", "init", "ba_sg", "ba_filt_sg", "ba_sg_rob", "init_sg", "dsites"):
            qk = VARIANTS[n][0]
            for s in levels:
                paired(f"print_s{s}_{n}_minus_base", qk, "q_base", (s_ == s) & (cls == "print"), valid[n])
                paired(f"scene_s{s}_{n}_minus_base", qk, "q_base", (s_ == s) & (cls == "scene") & sc_ok, valid[n])
            paired(f"print_pooled_{n}_minus_base", qk, "q_base", cls == "print", valid[n])
            paired(f"scene_pooled_{n}_minus_base", qk, "q_base", (cls == "scene") & sc_ok, valid[n])
        for s in levels:                                                      # BA vs the same points before BA (pure BA effect)
            paired(f"print_s{s}_ba_minus_init", "q_ba", "q_init", (s_ == s) & (cls == "print"), valid["ba"] & valid["init"])
            paired(f"print_s{s}_ba_sg_minus_init_sg", "q_ba_sg", "q_init_sg", (s_ == s) & (cls == "print"), valid["ba_sg"] & valid["init_sg"])
            paired(f"print_s{s}_ba_sg_minus_dsites", "q_ba_sg", "q_dsites_ba", (s_ == s) & (cls == "print"), valid["ba_sg"] & valid["dsites"])
        for c_, m_ in (("print", cls == "print"), ("scene", (cls == "scene") & sc_ok)):
            paired(f"{c_}_pooled_ba_minus_init", "q_ba", "q_init", m_, valid["ba"] & valid["init"])
            paired(f"{c_}_pooled_ba_sg_minus_init_sg", "q_ba_sg", "q_init_sg", m_, valid["ba_sg"] & valid["init_sg"])
            paired(f"{c_}_pooled_ba_sg_minus_dsites", "q_ba_sg", "q_dsites_ba", m_, valid["ba_sg"] & valid["dsites"])
            paired(f"{c_}_pooled_init_sg_minus_dsites", "q_init_sg", "q_dsites_ba", m_, valid["init_sg"] & valid["dsites"])
        has_rba = np.isfinite(q["q_rba"])
        for s in levels:                                                      # RBA-select (frozen rule) on the same items
            paired(f"print_s{s}_rba_minus_base", "q_rba", "q_base", (s_ == s) & (cls == "print"), has_rba)
            paired(f"print_s{s}_ba_sg_minus_rba", "q_ba_sg", "q_rba", (s_ == s) & (cls == "print"), valid["ba_sg"] & has_rba)
            paired(f"print_s{s}_ba_minus_rba", "q_ba", "q_rba", (s_ == s) & (cls == "print"), valid["ba"] & has_rba)
        for c_, m_ in (("print", cls == "print"), ("scene", (cls == "scene") & sc_ok)):
            paired(f"{c_}_pooled_rba_minus_base", "q_rba", "q_base", m_, has_rba)
            paired(f"{c_}_pooled_ba_sg_minus_rba", "q_ba_sg", "q_rba", m_, valid["ba_sg"] & has_rba)
            paired(f"{c_}_pooled_ba_minus_rba", "q_ba", "q_rba", m_, valid["ba"] & has_rba)
        for s in levels:                                                      # BA vs the dense map of the same run
            paired(f"print_s{s}_ba_minus_dense", "q_ba", "q_dense", (s_ == s) & (cls == "print"), valid["ba"] & has_dense)
            paired(f"print_s{s}_dense_minus_base", "q_dense", "q_base", (s_ == s) & (cls == "print"), has_dense)
            paired(f"scene_s{s}_dense_minus_base", "q_dense", "q_base", (s_ == s) & (cls == "scene") & sc_ok, has_dense)
        paired("print_pooled_ba_minus_dense", "q_ba", "q_dense", cls == "print", valid["ba"] & has_dense)
        paired("scene_pooled_ba_minus_dense", "q_ba", "q_dense", (cls == "scene") & sc_ok, valid["ba"] & has_dense)
        paired("scene_pooled_dense_minus_base", "q_dense", "q_base", (cls == "scene") & sc_ok, has_dense)
        # failures: fallback keeps the dense answer; "fail is flat" counts a failed run as not-3D (BA - base over ALL items)
        fb = np.where(valid["ba"], ind["q_ba"], ind["q_base"]); nf = np.where(valid["ba"], ind["q_ba"], False)
        allv = np.ones(len(R_), bool)
        for nm, v in (("fallback", fb), ("failflat", nf)):
            ind[f"_{nm}"] = v
            for s in levels:
                paired(f"print_s{s}_{nm}_minus_base", f"_{nm}", "q_base", (s_ == s) & (cls == "print"), allv)
            paired(f"print_pooled_{nm}_minus_base", f"_{nm}", "q_base", cls == "print", allv)
            paired(f"scene_pooled_{nm}_minus_base", f"_{nm}", "q_base", (cls == "scene") & sc_ok, allv)
        # diagnostics: how much of VGGT's initial geometry survives (tracks that agree with it within 8 px), by twin class
        diag = {}
        for c in ("print", "scene"):
            mk = (cls == c) & ok
            diag[c] = {"frac_tracks_kept_med": float(np.nanmedian(arr("frac_tracks_kept")[mk])) if mk.any() else None,
                       "tri_med_deg": float(np.nanmedian(arr("tri_med")[mk])) if mk.any() else None,
                       "n_pts_med": float(np.nanmedian(arr("n_pts")[mk])) if mk.any() else None}
        res_st["diag"] = diag
        out["sets"][st] = res_st
    json.dump(out, open(out_path, "w"), indent=1)
    return out


def fmt(x, nd=2):
    return "-" if x is None else f"{x:.{nd}f}"


def print_tables(out):
    """Compact text tables of a summarize() result (what goes into the report). P(3D) = P(q > 0.5). Columns: base = harness
    VGGT (dense, all items of the cell); dsites = dense VGGT sampled at the BA pixels; init = the BA points before BA;
    BA = after BA (sg = relief / GT relief at the same pixels, spec = / harness GT relief); filt = COLMAP point filters."""
    for st, r in out["sets"].items():
        print(f"\n=== {st}: n={r['n']} sequences, {r['n_scenes']} scenes ===")
        print("cell                 n  fail  few | base  dens   RBA | dsites init_sg BA_sg BAfilt_sg | BA_spec BA_filt BA_rob | n_valid(sg)")
        for name, c in r["per_s"].items():
            print(f"{name:16s} {c['n']:5d}  {c['fail']:.2f}  {c['few']:.2f} | {fmt(c['p3d_base_all'])}  {fmt(c['p3d_dense_all'])}  {fmt(c.get('p3d_rba'))} |  "
                  f"{fmt(c['p3d_dsites'])}  {fmt(c['p3d_init_sg'])}   {fmt(c['p3d_ba_sg'])}  {fmt(c['p3d_ba_filt_sg'])}     |  "
                  f"{fmt(c['p3d_ba'])}   {fmt(c['p3d_ba_filt'])}   {fmt(c['p3d_ba_rob'])}  | {c['n_valid_ba']} ({c['n_valid_ba_sg']})")
        print("paired (a - b, 95% CI over scenes):")
        keep = [n for n in r["paired"] if (n.startswith("print_s") and n.endswith(("_ba_minus_base", "_ba_sg_minus_base", "_ba_sg_minus_dsites",
                                                                                   "_ba_sg_minus_init_sg", "_dense_minus_base", "_rba_minus_base", "_ba_sg_minus_rba")))
                or n in ("scene_pooled_ba_minus_base", "scene_pooled_ba_sg_minus_base", "scene_pooled_dense_minus_base",
                         "print_pooled_ba_minus_base", "print_pooled_ba_sg_minus_base", "print_pooled_ba_filt_sg_minus_base",
                         "scene_pooled_ba_filt_sg_minus_base", "print_pooled_ba_sg_rob_minus_base",
                         "print_pooled_failflat_minus_base", "print_pooled_fallback_minus_base",
                         "print_pooled_ba_sg_minus_init_sg", "scene_pooled_ba_sg_minus_init_sg",
                         "print_pooled_ba_sg_minus_dsites", "scene_pooled_ba_sg_minus_dsites",
                         "print_pooled_init_sg_minus_dsites", "scene_pooled_init_sg_minus_dsites",
                         "print_pooled_rba_minus_base", "scene_pooled_rba_minus_base", "print_pooled_ba_sg_minus_rba",
                         "scene_pooled_ba_sg_minus_rba", "print_pooled_ba_minus_rba", "scene_pooled_ba_minus_rba")]
        for name in keep:
            t = r["paired"][name]
            print(f"  {name:36s} {t['a']:.2f} - {t['b']:.2f} = {t['diff']:+.3f} [{t['ci'][0]:+.3f}, {t['ci'][1]:+.3f}]  n={t['n']} scenes={t['n_scenes']}")
        print("diag:", json.dumps(r["diag"]))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("select"); p.add_argument("--report", required=True); p.add_argument("--out_prefix", required=True)
    p.add_argument("--seed", type=int, default=0)
    p = sub.add_parser("smoke"); p.add_argument("--scene_dir", required=True); p.add_argument("--seq_dir", required=True)
    p = sub.add_parser("run"); p.add_argument("--seq_list", required=True); p.add_argument("--out_root", required=True)
    p.add_argument("--shard", type=int, default=0); p.add_argument("--n_shards", type=int, default=1)
    p.add_argument("--seed", type=int, default=42); p.add_argument("--limit", type=int, default=0)
    p.add_argument("--order_seed", type=int, default=0, help="seed of the fixed shuffle of the list before sharding")
    p.add_argument("--skip_existing", action="store_true"); p.add_argument("--log_every", type=int, default=20)
    p = sub.add_parser("eval"); p.add_argument("--out_root", required=True); p.add_argument("--report", required=True)
    p.add_argument("--out", required=True); p.add_argument("--n_boot", type=int, default=2000)
    p.add_argument("--rba_recs", default=f"{S}/outputs/harness/rba_final_offline/vggt_recs.json")
    a = ap.parse_args()
    {"select": cmd_select, "smoke": cmd_smoke, "run": cmd_run, "eval": cmd_eval}[a.cmd](a)


if __name__ == "__main__":
    main()
