"""T2: counterfactual twin dataset v1 (scene vs flat print, appearance-identical at frame 0).

Two twin types, one output format (same as F1: <root>/<type>/<cls>/<tag>/{00..03.png, gt_depth.npz,
meta.json}, cls in {scene, print}), plus <root>/<type>/index.jsonl with one line per pair.

(a) render twins (--type render, GPU): the F1 generator (stim_f1_print.make_sequence) on Hypersim
    frames from the train volumes, with discontinuity-spanning ('rubber sheet') triangles dropped
    in both classes (disc_thresh); dropped-triangle and uncovered-pixel fractions are stored.
(b) trajectory twins (--type traj, CPU): the scene is real Hypersim trajectory frames (true
    path-traced parallax); the print is reference frame i warped by the homography of the plane
    z = z_med (camera i) for the same relative poses. Both use the same intrinsics (the F1 crop,
    75% of the source FoV, 518x518) and the same validity mask (pixels whose print source falls
    outside frame i are grey in both classes and have no GT depth). s = |C_j3 - C_i| / z_med.
    s = 0 uses rotation-only views of frame i (identical in both classes).
Per pair: s (target and achieved), GT depth of both classes, cameras (frame 0 = identity, OpenCV
camera-from-world), and the classical homography-vs-fundamental statistic of both classes
(classical_baseline.stat_pair on frames 0 and N-1), which feeds the evidence gate.
Pixel noise sigma = 2/255 with shared seeds (as F1), so only geometry differs between classes.
"""
import argparse, csv, glob, json, os, time, zlib
import numpy as np
import cv2
from classical_baseline import stat_pair

RES = 518
LEVELS = [0.0, 0.01, 0.02, 0.04, 0.08, 0.16, 0.32, 0.64]


# ----------------------------------------------------------------------------- source frames

def good_frames(scene_dir, excluded, min_rgb_mean=20, min_rgb_std=10, min_zmed=0.5, min_valid=0.98):
    c = json.load(open(os.path.join(scene_dir, "cams.json")))
    sc = c["scene"]
    ok = {int(k): v for k, v in c["frames"].items()
          if v["rgb_mean"] > min_rgb_mean and v["rgb_std"] > min_rgb_std and v["z_med"] > min_zmed
          and v["valid_frac"] >= min_valid and (sc, int(k)) not in excluded}
    return c, ok


def load_excluded(split_csv):
    ex = set()
    for r in csv.DictReader(open(split_csv)):
        if r["camera_name"] == "cam_00" and (r["included_in_public_release"] != "True" or r["exclude_reason"]):
            ex.add((r["scene_name"], int(r["frame_id"])))
    return ex


def load_src(scene_dir, fid, with_raw=False):
    """rgb and planar z with invalid pixels filled by their nearest valid neighbour (for warping);
    with_raw also returns the unfilled z (NaN where the sensor gave no depth: real RGB-D)."""
    from scipy.ndimage import distance_transform_edt
    rgb = cv2.cvtColor(cv2.imread(os.path.join(scene_dir, f"frame.{fid:04d}.jpg")), cv2.COLOR_BGR2RGB)
    z = np.load(os.path.join(scene_dir, f"frame.{fid:04d}.z.npy")).astype(np.float32)
    bad = ~np.isfinite(z) | (z <= 0)
    raw = np.where(bad, np.nan, z)
    if bad.any():
        z = z[tuple(distance_transform_edt(bad, return_distances=False, return_indices=True))]
    return (rgb, z, raw) if with_raw else (rgb, z)


def crop_K(K0, h0, w0, fov_frac=0.75):
    """Same render intrinsics as stim_f1_print.make_sequence."""
    fov_src = 2 * np.arctan(min(h0, w0) / 2 / K0[0, 0])
    f_r = (RES / 2) / np.tan(fov_frac * fov_src / 2)
    return np.array([[f_r, 0, RES / 2], [0, f_r, RES / 2], [0, 0, 1.0]])


def rel(cam_k, cam_i):
    """Pose of camera k relative to camera i (camera i = world): X_k = R X_i + t."""
    Rk, tk = np.asarray(cam_k["R_cw"]), np.asarray(cam_k["t_cw"])
    Ri, ti = np.asarray(cam_i["R_cw"]), np.asarray(cam_i["t_cw"])
    R = Rk @ Ri.T
    return R, tk - R @ ti


def rot_deg(R):
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))


# ----------------------------------------------------------------------------- trajectory twins

WARP_SS = 1          # image supersampling of every warp (both classes); 1 = v1 behaviour, 2 = shortcut fix


def warp_view(src_rgb, src_z, K0, Kr, R_ki, t_ki, plane_d=None):
    """Image (and z-depth) seen by camera k (intrinsics Kr, pose R_ki, t_ki relative to the source
    camera i) of either the source frame itself (plane_d None, R=I, t=0: a pure crop/resample) or
    of the plane z = plane_d in camera i textured with the source frame (the print).
    Returns rgb float [0,1] (grey where invalid), depth (0 where invalid), valid mask."""
    h0, w0 = src_z.shape
    vv, uu = np.mgrid[0:RES, 0:RES].astype(np.float64)
    r = np.stack([(uu + 0.5 - Kr[0, 2]) / Kr[0, 0], (vv + 0.5 - Kr[1, 2]) / Kr[1, 1], np.ones_like(uu)], -1)
    R_ik = R_ki.T; t_ik = -R_ki.T @ t_ki                           # X_i = R_ik X_k + t_ik
    Rr = r @ R_ik.T                                                  # rotated rays in camera i
    if plane_d is None:
        assert np.allclose(t_ki, 0), "a non-planar source can only be resampled under pure rotation"
        X = Rr                                                       # direction; depth from the source
    else:
        lam = (plane_d - t_ik[2]) / Rr[..., 2]                       # ray parameter = z in camera k
        X = lam[..., None] * Rr + t_ik
    with np.errstate(divide="ignore", invalid="ignore"):
        u_s = K0[0, 0] * X[..., 0] / X[..., 2] + K0[0, 2] - 0.5
        v_s = K0[1, 1] * X[..., 1] / X[..., 2] + K0[1, 2] - 0.5
    valid = (X[..., 2] > 0) & (u_s >= 0) & (u_s <= w0 - 1) & (v_s >= 0) & (v_s <= h0 - 1)
    mx, my = np.where(valid, u_s, -10).astype(np.float32), np.where(valid, v_s, -10).astype(np.float32)
    img = cv2.remap(src_rgb.astype(np.float32) / 255.0, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0.5, 0.5, 0.5))
    if WARP_SS > 1:
        # shortcut fix (advisor D): sample the image on a WARP_SS x finer grid and area-average, for the scene
        # and the print alike, so neither class carries bilinear-interpolation blur of its own
        ss = WARP_SS
        vv2, uu2 = np.mgrid[0:RES * ss, 0:RES * ss].astype(np.float64)
        r2 = np.stack([(uu2 + 0.5) / ss / 1.0, (vv2 + 0.5) / ss, np.ones_like(uu2)], -1)
        r2 = np.stack([(r2[..., 0] - Kr[0, 2]) / Kr[0, 0], (r2[..., 1] - Kr[1, 2]) / Kr[1, 1], np.ones_like(uu2)], -1)
        Rr2 = r2 @ R_ik.T
        X2 = Rr2 if plane_d is None else ((plane_d - t_ik[2]) / Rr2[..., 2])[..., None] * Rr2 + t_ik
        with np.errstate(divide="ignore", invalid="ignore"):
            u2 = (K0[0, 0] * X2[..., 0] / X2[..., 2] + K0[0, 2] - 0.5).astype(np.float32)
            v2 = (K0[1, 1] * X2[..., 1] / X2[..., 2] + K0[1, 2] - 0.5).astype(np.float32)
        ok2 = (X2[..., 2] > 0) & (u2 >= 0) & (u2 <= w0 - 1) & (v2 >= 0) & (v2 <= h0 - 1)
        img2 = cv2.remap(src_rgb.astype(np.float32) / 255.0, np.where(ok2, u2, -10).astype(np.float32), np.where(ok2, v2, -10).astype(np.float32),
                         cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0.5, 0.5, 0.5))
        img = cv2.resize(img2, (RES, RES), interpolation=cv2.INTER_AREA)
    if plane_d is None:
        zs = cv2.remap(src_z, mx, my, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        depth = zs / np.maximum(Rr[..., 2], 1e-9)                    # z_k = z_i / (R_ik r)_z for a pure rotation
    else:
        depth = lam
    depth = np.where(valid & (depth > 0), depth, 0).astype(np.float32)
    return img, depth, valid & (depth > 0)


def scene_view(rgb_j, z_j, K0, Kr):
    """Camera j's own frame resampled to the shared crop intrinsics (no pose change)."""
    return warp_view(rgb_j, z_j, K0, Kr, np.eye(3), np.zeros(3), None)


def make_traj_pair(scene_dir, cams, good, i, s, rng, K0, n_frames=4, max_rot=20.0, tol=0.3,
                   min_cover=0.8, noise=2 / 255, seed=0, rot_deg_s0=1.5, real_depth=False, rot_total_deg=None):
    """One trajectory twin at target level s from reference frame i (None if no frames fit).
    real_depth (real RGB-D, D1b): sensor holes are filled only for warping; the scene GT depth keeps
    them as 0 (no GT) and z_med uses measured pixels only. Image masks depend on geometry only."""
    from stim_f1_print import euler
    rgb_i, z_i, raw_i = load_src(scene_dir, i, with_raw=True)
    h0, w0 = z_i.shape
    Kr = crop_K(K0, h0, w0)
    _, zc, vc = scene_view(rgb_i, z_i, K0, Kr)
    if real_depth:
        zr = scene_view(rgb_i, raw_i, K0, Kr)[1]
        z_med = float(np.median(zr[zr > 0]))
    else:
        z_med = float(np.median(zc[vc]))
    C = {k: -np.asarray(v["R_cw"]).T @ np.asarray(v["t_cw"]) for k, v in good.items()}
    views = [(i, np.eye(3), np.zeros(3))]
    if s == 0 and rot_total_deg is not None:
        # pure-rotation sequence from a real frame (advisor 07:53): total rotation rot_total_deg about one random
        # axis, exact for any scene (homography of the rotation); both classes identical
        from scipy.spatial.transform import Rotation as Rot_
        ax = rng.normal(size=3); ax /= np.linalg.norm(ax)
        for k in range(1, n_frames):
            views.append((i, Rot_.from_rotvec(ax * np.radians(rot_total_deg) * k / (n_frames - 1)).as_matrix(), np.zeros(3)))
    elif s == 0:
        for k in range(1, n_frames):
            J = euler(np.radians(rng.uniform(-rot_deg_s0, rot_deg_s0)), np.radians(rng.uniform(-rot_deg_s0, rot_deg_s0)))
            views.append((i, J, np.zeros(3)))
    else:
        used = {i}
        for k in range(1, n_frames):
            tgt = s * z_med * k / (n_frames - 1)
            best = None
            # candidates in order of distance error; the first that passes the rotation and coverage
            # tests is the best one (same choice as a full scan, far fewer warps for dense video)
            err = sorted((abs(float(np.linalg.norm(C[j] - C[i])) / tgt - 1), j) for j in good if j not in used)
            for e, j in err:
                if e > tol:
                    break
                R, t = rel(cams["frames"][str(j)], cams["frames"][str(i)])
                if rot_deg(R) > max_rot:
                    continue
                if warp_view(rgb_i, z_i, K0, Kr, R, t, z_med)[2].mean() < min_cover:
                    continue
                best = (e, j, R, t)
                break
            if best is None:
                return None
            used.add(best[1]); views.append((best[1], best[2], best[3]))
    out = {"scene": ([], []), "print": ([], [])}
    noise_rng = np.random.default_rng(seed + 99991)
    covers = []
    for k, (j, R, t) in enumerate(views):
        p_img, p_dep, p_ok = warp_view(rgb_i, z_i, K0, Kr, R, t, z_med)
        if j == i:                                                   # frame 0 or s = 0 rotation-only view
            s_img, s_dep, s_ok = warp_view(rgb_i, z_i, K0, Kr, R, t, None)
            if real_depth:
                s_dep = warp_view(rgb_i, raw_i, K0, Kr, R, t, None)[1]
        else:
            rgb_j, z_j, raw_j = load_src(scene_dir, j, with_raw=True)
            s_img, s_dep, s_ok = scene_view(rgb_j, z_j, K0, Kr)
            if real_depth:
                s_dep = scene_view(rgb_j, raw_j, K0, Kr)[1]
        m = p_ok & s_ok
        covers.append(float(m.mean()))
        nz = noise_rng.normal(0, noise, (RES, RES, 3)).astype(np.float32)
        for cls, img, dep in [("scene", s_img, s_dep), ("print", p_img, p_dep)]:
            img = np.where(m[..., None], img, 0.5)
            out[cls][0].append(np.clip(np.round((img + nz) * 255), 0, 255).astype(np.uint8))
            out[cls][1].append(np.where(m, dep, 0).astype(np.float16))
    C_last = -views[-1][1].T @ views[-1][2]
    meta = {"family": "twin_traj", "s": s, "s_achieved": float(np.linalg.norm(C_last) / z_med), "z_med": z_med, "rot_total_deg": rot_total_deg,
            "K": Kr.tolist(), "n_frames": n_frames, "src_scene": os.path.basename(scene_dir.rstrip("/")),
            "src_frames": [int(v[0]) for v in views], "rot_deg": [rot_deg(v[1]) for v in views],
            "cams": [{"R_cw": v[1].tolist(), "t_cw": v[2].tolist()} for v in views],
            "noise": noise, "seed": seed, "cover": covers}
    return out, meta


# ----------------------------------------------------------------------------- replay sequences

def overlap(z_i, K0, cam_i, cam_j, step=16):
    """Fraction of frame i's (subsampled) surface points that project inside frame j."""
    h0, w0 = z_i.shape
    vv, uu = np.mgrid[step // 2:h0:step, step // 2:w0:step]
    d = z_i[vv, uu]
    X = np.stack([(uu + 0.5 - K0[0, 2]) / K0[0, 0], (vv + 0.5 - K0[1, 2]) / K0[1, 1], np.ones_like(d)], -1) * d[..., None]
    R, t = rel(cam_j, cam_i)
    Xj = X.reshape(-1, 3) @ R.T + t
    u = K0[0, 0] * Xj[:, 0] / Xj[:, 2] + K0[0, 2]; v = K0[1, 1] * Xj[:, 1] / Xj[:, 2] + K0[1, 2]
    return float(((Xj[:, 2] > 0) & (u >= 0) & (u < w0) & (v >= 0) & (v < h0)).mean())


def make_replay_seq(scene_dir, cams, good, i, rng, K0, n_frames=4, max_rot=30.0, max_dist=1.0, min_overlap=0.5):
    """Ordinary multi-view sequence (no twin, no added noise): reference frame i and n_frames-1
    random good frames of the same trajectory that overlap it, all resampled to the shared crop."""
    rgb_i, z_i = load_src(scene_dir, i)
    h0, w0 = z_i.shape
    Kr = crop_K(K0, h0, w0)
    z_med = float(np.median(z_i))
    Ci = -np.asarray(cams["frames"][str(i)]["R_cw"]).T @ np.asarray(cams["frames"][str(i)]["t_cw"])
    cand = []
    for j in good:
        if j == i:
            continue
        R, t = rel(cams["frames"][str(j)], cams["frames"][str(i)])
        Cj = -np.asarray(cams["frames"][str(j)]["R_cw"]).T @ np.asarray(cams["frames"][str(j)]["t_cw"])
        if rot_deg(R) <= max_rot and np.linalg.norm(Cj - Ci) <= max_dist * z_med and \
                overlap(z_i, K0, cams["frames"][str(i)], cams["frames"][str(j)]) >= min_overlap:
            cand.append((j, R, t))
    if len(cand) < n_frames - 1:
        return None
    pick = [cand[k] for k in sorted(rng.choice(len(cand), n_frames - 1, replace=False))]
    views = [(i, np.eye(3), np.zeros(3))] + pick
    frames, depths = [], []
    for j, R, t in views:
        rgb_j, z_j = (rgb_i, z_i) if j == i else load_src(scene_dir, j)
        img, dep, ok = scene_view(rgb_j, z_j, K0, Kr)
        frames.append(np.clip(np.round(img * 255), 0, 255).astype(np.uint8))
        depths.append(np.where(ok, dep, 0).astype(np.float16))
    meta = {"family": "replay_hypersim", "z_med": z_med, "K": Kr.tolist(), "n_frames": n_frames,
            "src_scene": os.path.basename(scene_dir.rstrip("/")), "src_frames": [int(v[0]) for v in views],
            "rot_deg": [rot_deg(v[1]) for v in views], "baseline_rel": [float(np.linalg.norm(-v[1].T @ v[2]) / z_med) for v in views],
            "cams": [{"R_cw": v[1].tolist(), "t_cw": v[2].tolist()} for v in views], "cls": "scene"}
    return frames, depths, meta


def save_replay(frames, depths, meta, root, tag):
    d = os.path.join(root, tag)
    os.makedirs(d, exist_ok=True)
    for k, fr in enumerate(frames):
        cv2.imwrite(os.path.join(d, f"{k:02d}.png"), cv2.cvtColor(fr, cv2.COLOR_RGB2BGR))
    np.savez_compressed(os.path.join(d, "gt_depth.npz"), depth=np.stack(depths))
    json.dump(meta, open(os.path.join(d, "meta.json"), "w"))
    return d


# ----------------------------------------------------------------------------- shared

def save_pair(out, meta, root, tag):
    dirs = {}
    t = {}
    for cls, (frames, depths) in out.items():
        t[cls] = stat_pair(cv2.cvtColor(frames[0], cv2.COLOR_RGB2BGR), cv2.cvtColor(frames[-1], cv2.COLOR_RGB2BGR))[0]
    for cls, (frames, depths) in out.items():
        d = os.path.join(root, cls, tag)
        os.makedirs(d, exist_ok=True)
        for k, fr in enumerate(frames):
            cv2.imwrite(os.path.join(d, f"{k:02d}.png"), cv2.cvtColor(fr, cv2.COLOR_RGB2BGR))
        np.savez_compressed(os.path.join(d, "gt_depth.npz"), depth=np.stack(depths))
        json.dump({**meta, "cls": cls, "classical_t": t[cls], "classical_t_scene": t["scene"], "classical_t_print": t["print"]},
                  open(os.path.join(d, "meta.json"), "w"))
        dirs[cls] = d
    return {"tag": tag, "s": meta["s"], "s_achieved": meta.get("s_achieved", meta["s"]), "scene_dir": dirs["scene"],
            "print_dir": dirs["print"], "t_scene": t["scene"], "t_print": t["print"],
            "src_scene": meta["src_scene"], "volume": meta["src_scene"][3:6]}


def render_pair(renderer, scene_dir, fid, s, seed, disc_thresh, rot_only_deg=None, shared_mask=False, texture=False):
    from stim_f1_print import make_sequence
    rgb, z = load_src(scene_dir, fid)
    K0 = np.asarray(json.load(open(os.path.join(scene_dir, "cams.json")))["K"])
    out, meta = make_sequence(renderer, rgb, z, K0, s=s, seed=seed, disc_thresh=disc_thresh, rot_only_deg=rot_only_deg,
                              shared_mask=shared_mask, texture=texture)
    meta.update(family="twin_render", src_scene=os.path.basename(scene_dir.rstrip("/")), src_frames=[fid])
    return {c: (v[0], v[1]) for c, v in out.items()}, meta


# ----------------------------------------------------------------------------- unit tests

def h_residual(a, b):
    """Median transfer error (px) of the RANSAC homography, measured on the matches that are
    inliers of a RANSAC fundamental matrix (as classical_baseline.stat_pair does, so SIFT
    mismatches on repetitive texture do not count), between two uint8 RGB frames.
    Returns (median error, n matches, fraction of F-inliers within 1 px of the homography)."""
    sift = cv2.SIFT_create(4000)
    ka, da = sift.detectAndCompute(cv2.cvtColor(a, cv2.COLOR_RGB2GRAY), None)
    kb, db = sift.detectAndCompute(cv2.cvtColor(b, cv2.COLOR_RGB2GRAY), None)
    if da is None or db is None or len(ka) < 2 or len(kb) < 2:
        return float("nan"), 0, float("nan")
    m = [x[0] for x in cv2.BFMatcher().knnMatch(da, db, k=2) if len(x) == 2 and x[0].distance < 0.75 * x[1].distance]
    if len(m) < 8:                                                   # too few matches to fit H and F
        return float("nan"), len(m), float("nan")
    pa = np.float32([ka[g.queryIdx].pt for g in m]); pb = np.float32([kb[g.trainIdx].pt for g in m])
    H, _ = cv2.findHomography(pa, pb, cv2.RANSAC, 1.0)
    F, mf = cv2.findFundamentalMat(pa, pb, cv2.FM_RANSAC, 1.0, 0.999)
    if H is None or mf is None or mf.sum() == 0:
        return float("nan"), len(m), float("nan")
    inl = mf.ravel() > 0
    e = np.linalg.norm(cv2.perspectiveTransform(pa[inl][None], H)[0] - pb[inl], axis=1)
    return float(np.median(e)), len(m), float((e < 1.0).mean())


def unit_tests_traj(scene_dirs, excluded, out, min_valid=0.98, real_depth=False):
    res = {"pairs": []}
    rng = np.random.default_rng(0)
    for sd in scene_dirs:
        cams, good = good_frames(sd, excluded, min_valid=min_valid)
        if len(good) < 10:
            continue
        K0 = np.asarray(cams["K"])
        i = sorted(good)[len(good) // 2]
        for s in [0.0, 0.02, 0.08, 0.32]:
            r = make_traj_pair(sd, cams, good, i, s, rng, K0, noise=0.0, seed=1, real_depth=real_depth)
            if r is None:
                res["pairs"].append({"scene": os.path.basename(sd), "s": s, "made": False}); continue
            o, m = r
            sc, pr = o["scene"][0], o["print"][0]
            row = {"scene": os.path.basename(sd), "s": s, "made": True, "s_achieved": m["s_achieved"],
                   "frame0_maxabs_uint8": int(np.abs(sc[0].astype(int) - pr[0].astype(int)).max()),
                   "all_frames_maxabs_uint8": int(max(np.abs(a.astype(int) - b.astype(int)).max() for a, b in zip(sc, pr))),
                   "cover": m["cover"], "rot_deg": m["rot_deg"]}
            # print exactly planar: homography residual between print frames 0 and N-1 (vs scene)
            row["H_resid_print_px"], row["n_match_print"], row["H_inlier_print"] = h_residual(pr[0], pr[-1])
            row["H_resid_scene_px"], row["n_match_scene"], row["H_inlier_scene"] = h_residual(sc[0], sc[-1])
            # print GT: back-projected points of the last frame lie on z = z_med in camera 0
            Kr = np.asarray(m["K"]); R, t = np.asarray(m["cams"][-1]["R_cw"]), np.asarray(m["cams"][-1]["t_cw"])
            d = o["print"][1][-1].astype(np.float32); ok = d > 0
            vv, uu = np.nonzero(ok)
            Xk = np.stack([(uu + 0.5 - Kr[0, 2]) / Kr[0, 0], (vv + 0.5 - Kr[1, 2]) / Kr[1, 1], np.ones_like(uu, float)], -1) * d[ok][:, None]
            X0 = (Xk - t) @ R                                         # R^T (X_k - t)
            row["print_gt_plane_rel_err_max"] = float(np.abs(X0[:, 2] / m["z_med"] - 1).max())   # float16 storage ~1e-3
            # scene GT/pose consistency: reproject frame 0 depth into frame N-1, compare with its GT depth
            d0 = o["scene"][1][0].astype(np.float32); ok0 = d0 > 0
            vv, uu = np.nonzero(ok0)
            X0 = np.stack([(uu + 0.5 - Kr[0, 2]) / Kr[0, 0], (vv + 0.5 - Kr[1, 2]) / Kr[1, 1], np.ones_like(uu, float)], -1) * d0[ok0][:, None]
            Xk = X0 @ R.T + t
            u2 = Kr[0, 0] * Xk[:, 0] / Xk[:, 2] + Kr[0, 2] - 0.5; v2 = Kr[1, 1] * Xk[:, 1] / Xk[:, 2] + Kr[1, 2] - 0.5
            inb = (u2 >= 0) & (u2 < RES - 1) & (v2 >= 0) & (v2 < RES - 1) & (Xk[:, 2] > 0)
            dk = o["scene"][1][-1].astype(np.float32)[np.round(v2[inb]).astype(int), np.round(u2[inb]).astype(int)]
            rel_e = np.abs(dk / Xk[inb, 2] - 1)[dk > 0]
            row["scene_reproj_frac_within_2pct"] = float((rel_e < 0.02).mean()) if len(rel_e) else None
            # resampling blur: Laplacian variance ratio print/scene on frames 1..N-1 (1 = matched)
            lv = lambda x: float(cv2.Laplacian(cv2.cvtColor(x, cv2.COLOR_RGB2GRAY), cv2.CV_64F).var())
            row["laplacian_var_ratio_print_over_scene"] = [lv(b) / max(lv(a), 1e-9) for a, b in zip(sc[1:], pr[1:])]
            res["pairs"].append(row)
            if s == 0.32 and "sheet" not in res:
                sheet = np.concatenate([np.concatenate(sc, 1), np.concatenate(pr, 1)], 0)
                cv2.imwrite(os.path.join(out, "traj_unit_sheet.png"), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR)); res["sheet"] = True
    return res


def unit_tests_render(renderer, scene_dirs, excluded, out, disc_thresh, texture=False, shared_mask=False):
    from stim_f1_print import make_sequence
    res = {"pairs": []}
    for sd in scene_dirs:
        cams, good = good_frames(sd, excluded)
        if not good:
            continue
        fid = sorted(good)[0]
        rgb, z = load_src(sd, fid)
        K0 = np.asarray(cams["K"])
        for s in [0.0, 0.08, 0.32]:
            o, m = make_sequence(renderer, rgb, z, K0, s=s, seed=1, noise=0.0, disc_thresh=disc_thresh, texture=texture, shared_mask=shared_mask)
            sc, pr = o["scene"][2], o["print"][2]
            row = {"scene": os.path.basename(sd), "fid": fid, "s": s, "dropped_tri_frac": m["dropped_tri_frac"],
                   "depth_cover": m["depth_cover"],
                   "frame0_maxabs": float(np.abs(sc[0] - pr[0]).max()), "frame0_meanabs": float(np.abs(sc[0] - pr[0]).mean()),
                   "all_frames_meanabs": float(np.mean([np.abs(a - b).mean() for a, b in zip(sc, pr)]))}
            u8 = lambda x: (np.clip(x, 0, 1) * 255).astype(np.uint8)
            row["H_resid_print_px"], _, _ = h_residual(u8(pr[0]), u8(pr[-1]))
            row["H_resid_scene_px"], _, _ = h_residual(u8(sc[0]), u8(sc[-1]))
            res["pairs"].append(row)
            if s == 0.32 and "sheet" not in res:
                sheet = np.concatenate([np.concatenate([u8(x) for x in sc], 1), np.concatenate([u8(x) for x in pr], 1)], 0)
                cv2.imwrite(os.path.join(out, "render_unit_sheet.png"), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR)); res["sheet"] = True
    return res


# ----------------------------------------------------------------------------- main

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--type", required=True, choices=["render", "traj", "replay"])
    ap.add_argument("--traj_root", required=True, help="hypersim_fetch_traj.py output")
    ap.add_argument("--scenes", required=True, help="scene list (train volumes only)")
    ap.add_argument("--split_csv", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--n_ref", type=int, default=3, help="reference frames per scene")
    ap.add_argument("--levels", default=",".join(str(x) for x in LEVELS))
    ap.add_argument("--disc_thresh", type=float, default=0.05)
    ap.add_argument("--shard", default="0/1", help="k/n: process every n-th scene starting at k")
    ap.add_argument("--real_depth", action="store_true", help="real RGB-D source (rgbd_to_traj.py): keep sensor holes out of GT")
    ap.add_argument("--min_valid", type=float, default=0.98, help="min fraction of valid depth per source frame")
    ap.add_argument("--n_ref_min_good", type=int, default=10)
    ap.add_argument("--rot_only_max", type=float, default=None,
                    help="pure-rotation sequences (s = 0) with total rotation ~ U(0, max) deg about a random axis (render: D8; traj: real-frame warps)")
    ap.add_argument("--rot_per_frame", type=int, default=2, help="pure-rotation sequences per source frame")
    ap.add_argument("--shared_mask", action="store_true", help="render: grey no-surface pixels in both classes (proposed D3 fix)")
    ap.add_argument("--root_suffix", default="", help="output root = <out>/<type><suffix>")
    ap.add_argument("--texture", action="store_true", help="render: texture-mapped colours (shortcut fix)")
    ap.add_argument("--warp_ss", type=int, default=1, help="traj: image supersampling of every warp, both classes (shortcut fix: 2)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    WARP_SS = a.warp_ss
    excluded = load_excluded(a.split_csv)
    scenes = [l.strip() for l in open(a.scenes) if l.strip()]
    k_sh, n_sh = (int(x) for x in a.shard.split("/"))
    sdirs = [os.path.join(a.traj_root, s) for s in scenes[k_sh::n_sh] if os.path.exists(os.path.join(a.traj_root, s, "cams.json"))]
    renderer = None
    if a.type == "render":
        from stim_f1_print import Renderer
        renderer = Renderer()
    if a.test:
        res = unit_tests_traj(sdirs[:4], excluded, a.out, a.min_valid, a.real_depth) if a.type == "traj" else unit_tests_render(renderer, sdirs[:4], excluded, a.out, a.disc_thresh, a.texture, a.shared_mask)
        print(json.dumps(res, indent=1, default=float))
        json.dump(res, open(os.path.join(a.out, f"unit_tests_{a.type}.json"), "w"), indent=1, default=float)
        raise SystemExit
    levels = [float(x) for x in a.levels.split(",")]
    root = os.path.join(a.out, a.type + ("_rot" if a.rot_only_max is not None else "") + a.root_suffix)
    if a.type == "replay":                                             # n_ref sequences per scene, no levels
        os.makedirs(root, exist_ok=True)
        lst = open(os.path.join(root, f"list_{k_sh}of{n_sh}.txt"), "a"); t0 = time.time(); n = 0
        for sd in sdirs:
            cams, good = good_frames(sd, excluded)
            if len(good) < 10:
                continue
            name = os.path.basename(sd); rng = np.random.default_rng(zlib.crc32(("replay" + name).encode()))
            for fid in [int(x) for x in rng.choice(sorted(good), min(a.n_ref, len(good)), replace=False)]:
                if os.path.exists(os.path.join(root, f"{name}_{fid:04d}", "meta.json")):
                    continue
                r = make_replay_seq(sd, cams, good, fid, rng, np.asarray(cams["K"]))
                if r is None:
                    continue
                lst.write(save_replay(*r, root, f"{name}_{fid:04d}") + "\n"); lst.flush(); n += 1
            print(name, n, f"{time.time() - t0:.0f}s", flush=True)
        print(f"DONE replay={n}")
        raise SystemExit
    os.makedirs(root, exist_ok=True)
    idx_f = open(os.path.join(root, f"index_{k_sh}of{n_sh}.jsonl"), "a")
    t0 = time.time(); n_made = n_skip = 0
    for sd in sdirs:
        cams, good = good_frames(sd, excluded, min_valid=a.min_valid)
        if len(good) < (2 if a.type == "render" else a.n_ref_min_good):
            print("SKIP scene", sd, len(good), flush=True); continue
        name = os.path.basename(sd)
        rng = np.random.default_rng(zlib.crc32(name.encode()))          # reproducible across processes
        g = sorted(good)
        refs = [g[int(x)] for x in np.linspace(0, len(g) - 1, a.n_ref + 2)[1:-1]]   # spread along the trajectory
        K0 = np.asarray(cams["K"])
        for fid in refs:
            todo = [(s, None) for s in levels] if a.rot_only_max is None else \
                [(0.0, float(rng.uniform(0, a.rot_only_max))) for _ in range(a.rot_per_frame)]
            for j_, (s, rdeg) in enumerate(todo):
                tag = f"s{s:.4f}/{name}_{fid:04d}" if rdeg is None else f"rot/{name}_{fid:04d}_{j_}"
                if os.path.exists(os.path.join(root, "print", tag, "meta.json")):
                    continue
                seed = int(rng.integers(1 << 30))
                if a.type == "render":
                    o, m = render_pair(renderer, sd, fid, s, seed, a.disc_thresh, rdeg, a.shared_mask, a.texture)
                    sd0 = float(np.std(o["scene"][0][0]))
                    if not (sd0 > 1 and min(float(np.std(f_)) for f_ in o["print"][0]) > 0.5 * sd0):
                        n_skip += 1; print("SKIP", tag, flush=True); continue
                else:
                    r = make_traj_pair(sd, cams, good, fid, s, rng, K0, seed=seed, real_depth=a.real_depth, rot_total_deg=rdeg)
                    if r is None:
                        n_skip += 1; continue
                    o, m = r
                row = save_pair(o, m, root, tag)
                idx_f.write(json.dumps(row) + "\n"); idx_f.flush()
                n_made += 1
        print(name, f"made={n_made} skipped={n_skip} {time.time() - t0:.0f}s", flush=True)
    print(f"DONE made={n_made} skipped={n_skip} seconds={time.time() - t0:.0f} pairs_per_s={n_made / max(time.time() - t0, 1e-9):.2f}")
