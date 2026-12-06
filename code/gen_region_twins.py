"""A1 region twins: a flat picture (a poster, or a screen showing a photo) inside a real 3D scene, built from an OOD-real
scene twin (gen_twins.py --type traj --real_depth), for the region-level RBA-select (rba_region.py).

For a scene twin (4 real frames of a recording, sensor GT depth, cameras; frame 0 = identity), a rectangle R of frame 0 is
covered by a flat picture: another real frame of the same split (dev pictures for dev twins, test pictures for test twins;
never from the same physical scene, ood_scenes.ood_scene), texture-mapped onto a plane Pi of camera 0 so that it fills R
in frame 0 undistorted. Frame k sees the picture through the homography of Pi for its true relative pose
(X_k = R X_0 + t), so the picture moves exactly like a picture fixed in the scene. Visibility is a z-test against the
frame's sensor depth in every frame (scene points nearer than the plane by more than 2% occlude it; pixels without sensor
depth count as behind it).
Placements (variant):
  planar  R lies on a real planar surface of frame 0: sequential RANSAC planes of the sensor points (inlier |n.X - c| <
          1.5% of depth), connected inlier regions, the largest inscribed rectangle with aspect in [1/2, 2]; target area
          U(0.15, 0.40) of the frame (no twin when the rectangle is below 0.15). Pi = the least-squares plane of the inliers
          in R: a poster on a wall, a screen on a desk.
  fillF   a centred square with area fraction F of the frame (25/50/75/100%); Pi = the fronto-parallel plane at 0.97 x the
          0.5th-percentile sensor depth inside R: a picture standing in front of that part of the scene.
Rendering repeats gen_twins.make_traj_pair for the scene twin (same source frames, warp_view conventions, WARP_SS = 2, the
twin's validity mask and per-frame noise from its seed), so every pixel without picture coverage is bit-identical to the
scene twin (unit test). The picture is sampled from its source jpg (central square of 75% of the shorter side, cropped to
the aspect of R) on the same 2x supersampled grid and area-averaged; edge pixels blend picture and scene by coverage.
GT (gt_depth.npz): depth [4,518,518] with the plane depth at the pixel centre where the picture covers at least half the
pixel; poster_mask [4,518,518]; depicted [518,518], the picture source's sensor depth mapped into frame 0 (reference for
the region relief score). meta.json: the scene twin's meta plus the region fields. The untouched scene twin is the control.
"""
import argparse, glob, json, os, time, zlib
import numpy as np
import cv2
import gen_twins as gt
from ood_scenes import ood_scene

RES = gt.RES
SS = 2
FILLS = {"fill25": 0.25, "fill50": 0.50, "fill75": 0.75, "fill100": 1.00}
VARIANTS = ["planar"] + list(FILLS)


# ----------------------------------------------------------------------------- the scene twin, reproduced

def reproduce_twin(meta, traj_root):
    """Clean frames, sensor depth (0 = none or outside the mask), validity mask, per-frame noise and pose of every frame of
    a scene twin, exactly as gen_twins.make_traj_pair (real_depth) built them."""
    gt.WARP_SS = 2
    sd = os.path.join(traj_root, meta["src_scene"])
    K0 = np.asarray(json.load(open(os.path.join(sd, "cams.json")))["K"])
    Kr = np.asarray(meta["K"]); zm = meta["z_med"]; i = meta["src_frames"][0]
    rgb_i, z_i, raw_i = gt.load_src(sd, i, with_raw=True)
    nrng = np.random.default_rng(meta["seed"] + 99991)
    out = []
    for j, cam in zip(meta["src_frames"], meta["cams"]):
        R, t = np.asarray(cam["R_cw"], float), np.asarray(cam["t_cw"], float)
        p_ok = gt.warp_view(rgb_i, z_i, K0, Kr, R, t, zm)[2]
        if j == i:
            img, _, ok = gt.warp_view(rgb_i, z_i, K0, Kr, R, t, None)
            dep = gt.warp_view(rgb_i, raw_i, K0, Kr, R, t, None)[1]
        else:
            rgb_j, z_j, raw_j = gt.load_src(sd, j, with_raw=True)
            img, _, ok = gt.scene_view(rgb_j, z_j, K0, Kr)
            dep = gt.scene_view(rgb_j, raw_j, K0, Kr)[1]
        m = p_ok & ok
        nz = nrng.normal(0, meta["noise"], (RES, RES, 3)).astype(np.float32)
        out.append(dict(img=img, dep=np.where(m, dep, 0).astype(np.float32), m=m, nz=nz, R=R, t=t))
    return out, Kr


def to_u8(img, m, nz):
    return np.clip(np.round((np.where(m[..., None], img, 0.5) + nz) * 255), 0, 255).astype(np.uint8)


# ----------------------------------------------------------------------------- region placement

def max_rect(mask, amin=0.5, amax=2.0):
    """Largest axis-aligned all-True rectangle of a boolean mask whose aspect (width / height) lies in [amin, amax]
    (histogram + stack per row; a taller or wider maximal rectangle is clipped to the aspect bound, centred).
    Returns (area, y0, x0, y1, x1), ends exclusive."""
    h, w = mask.shape
    hist = np.zeros(w + 1, int); best = (0, 0, 0, 0, 0)
    for y in range(h):
        hist[:w] = np.where(mask[y], hist[:w] + 1, 0)
        st = []
        for x in range(w + 1):
            hx = int(hist[x]); start = x
            while st and st[-1][1] >= hx:
                s0, hs = st.pop(); W = x - s0
                if hs > 0 and W > 0:
                    W2 = min(W, int(amax * hs)); H2 = min(hs, int(W2 / amin))
                    if W2 * H2 > best[0]:
                        cx, cy = s0 + (W - W2) // 2, (y + 1 - hs) + (hs - H2) // 2
                        best = (W2 * H2, cy, cx, cy + H2, cx + W2)
                start = s0
            st.append((start, hx))
    return best


def backproject(dep, Kr):
    vv, uu = np.mgrid[0:RES, 0:RES].astype(np.float64)
    return np.stack([(uu + 0.5 - Kr[0, 2]) / Kr[0, 0] * dep, (vv + 0.5 - Kr[1, 2]) / Kr[1, 1] * dep, dep], -1)


def planar_rect(dep0, m0, Kr, rng, a_lo=0.15, a_hi=0.40, tol=0.015, n_planes=5, n_iter=300):
    """A rectangle on a real planar surface of frame 0 (see module docstring) and the plane (n, c) with n.X = c; None when
    no planar region holds a rectangle of a_lo of the frame. Also returns the largest rectangle fraction found."""
    ok = (dep0 > 0) & m0
    if ok.sum() < 0.2 * RES * RES:
        return None, 0.0
    X = backproject(dep0, Kr)
    idx = np.flatnonzero(ok.ravel()); Xf = X.reshape(-1, 3)
    free = ok.copy(); best = None; best_frac = 0.0
    for _ in range(n_planes):
        cand = np.flatnonzero(free.ravel())
        if len(cand) < 0.1 * RES * RES:
            break
        sub = cand[rng.choice(len(cand), min(len(cand), 20000), replace=False)]
        P = Xf[sub]; z = P[:, 2]
        top = (-1, None)
        for _ in range(n_iter):
            a, b, c3 = P[rng.choice(len(P), 3, replace=False)]
            n = np.cross(b - a, c3 - a); nn = np.linalg.norm(n)
            if nn < 1e-12:
                continue
            n /= nn; cc = n @ a
            k = int((np.abs(P @ n - cc) < tol * z).sum())
            if k > top[0]:
                top = (k, (n, cc))
        if top[1] is None:
            break
        n, cc = top[1]
        for _ in range(2):                                            # least-squares refit on the inliers
            inl = cand[np.abs(Xf[cand] @ n - cc) < tol * Xf[cand, 2]]
            Q = Xf[inl]; mu = Q.mean(0); n = np.linalg.eigh((Q - mu).T @ (Q - mu))[1][:, 0]; cc = n @ mu
        pm = np.zeros(RES * RES, bool); pm[cand] = np.abs(Xf[cand] @ n - cc) < tol * Xf[cand, 2]
        pm = pm.reshape(RES, RES)
        free &= ~pm
        pmc = cv2.morphologyEx(pm.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)).astype(bool) & m0
        ncomp, lab, stats, _ = cv2.connectedComponentsWithStats(pmc.astype(np.uint8), connectivity=4)
        for ci in np.argsort(-stats[1:, cv2.CC_STAT_AREA])[:3] + 1:
            if stats[ci, cv2.CC_STAT_AREA] < a_lo * RES * RES:
                break
            comp = lab == ci
            small = comp.reshape(RES // 2, 2, RES // 2, 2).min((1, 3))  # 2x2 min-pool: a coarse cell is in only if all 4 are
            area, y0, x0, y1, x1 = max_rect(small)
            frac = 4 * area / (RES * RES)
            if frac > best_frac:
                best_frac = frac; best = (2 * y0, 2 * x0, 2 * y1, 2 * x1, n.copy(), float(cc), comp)
    if best is None or best_frac < a_lo:
        return None, best_frac
    y0, x0, y1, x1, n, cc, comp = best
    tgt = rng.uniform(a_lo, a_hi) * RES * RES
    sc = min(1.0, np.sqrt(tgt / ((y1 - y0) * (x1 - x0))))
    H, W = max(8, int(round((y1 - y0) * sc))), max(8, int(round((x1 - x0) * sc)))
    yy = y0 + int(rng.integers(0, (y1 - y0) - H + 1)); xx = x0 + int(rng.integers(0, (x1 - x0) - W + 1))
    rect = (xx, yy, xx + W, yy + H)                                   # continuous coords x0, y0, x1, y1
    inr = np.zeros((RES, RES), bool); inr[yy:yy + H, xx:xx + W] = True
    sel = inr & comp & ok & (np.abs(X @ n - cc) < tol * X[..., 2])
    Q = X[sel]; mu = Q.mean(0); n = np.linalg.eigh((Q - mu).T @ (Q - mu))[1][:, 0]; cc = float(n @ mu)
    if cc < 0:
        n, cc = -n, -cc
    return (rect, n, cc), best_frac


def fill_rect(frac):
    side = np.sqrt(frac) * RES
    x0 = (RES - side) / 2
    return (x0, x0, x0 + side, x0 + side) if frac < 1 else (0.0, 0.0, float(RES), float(RES))


def fill_plane(dep0, m0, rect, pct=0.5, margin=0.97):
    x0, y0, x1, y1 = rect
    vv, uu = np.mgrid[0:RES, 0:RES] + 0.5
    inr = (uu >= x0) & (uu < x1) & (vv >= y0) & (vv < y1)
    d = dep0[inr & m0 & (dep0 > 0)]
    if len(d) < 100:
        return None
    return np.array([0.0, 0.0, 1.0]), float(margin * np.percentile(d, pct))


# ----------------------------------------------------------------------------- pictures

def picture_bank(traj_root, recs, n_per=12, min_relief=0.03, min_valid=0.4):
    """Candidate pictures: n_per frames spread along each recording's good frames, kept when the depicted scene is 3D
    (relative plane residual of sensor inverse depth in the picture area >= min_relief)."""
    from analyze_all import plane_resid
    bank = []
    for rec in recs:
        sd = os.path.join(traj_root, rec)
        if not os.path.exists(os.path.join(sd, "cams.json")):
            continue
        cams, good = gt.good_frames(sd, set(), min_valid=min_valid)
        g = sorted(good)
        if len(g) < n_per:
            continue
        for fid in [g[int(x)] for x in np.linspace(0, len(g) - 1, n_per + 2)[1:-1]]:
            raw = np.load(os.path.join(sd, f"frame.{fid:04d}.z.npy")).astype(np.float32)
            h0, w0 = raw.shape; s0 = int(0.75 * min(h0, w0)); y0, x0 = (h0 - s0) // 2, (w0 - s0) // 2
            d = raw[y0:y0 + s0, x0:x0 + s0]; ok = np.isfinite(d) & (d > 0)
            if ok.mean() < 0.5:
                continue
            rl = plane_resid(np.where(ok, 1 / np.where(ok, d, 1), 0), ok)
            if rl >= min_relief:
                bank.append({"rec": rec, "fid": int(fid), "relief": float(rl)})
    return bank


def load_picture(traj_root, rec, fid, aspect):
    """Source jpg (RGB float [0, 1]) and sensor depth (NaN = none) of a picture, and the crop (cx0, cy0, cx1, cy1) in
    continuous source coordinates: the central square of 75% of the shorter side, cropped to the rectangle's aspect."""
    sd = os.path.join(traj_root, rec)
    rgb, _, raw = gt.load_src(sd, fid, with_raw=True)
    h0, w0 = raw.shape; s0 = 0.75 * min(h0, w0)
    cw, ch = (s0, s0 / aspect) if aspect >= 1 else (s0 * aspect, s0)
    cx0, cy0 = (w0 - cw) / 2, (h0 - ch) / 2
    return rgb.astype(np.float32) / 255.0, raw, (cx0, cy0, cx0 + cw, cy0 + ch)


# ----------------------------------------------------------------------------- rendering

def poster_view(Kr, R, t, n, c, rect, src, crop, ss=SS):
    """The picture on the plane n.X_0 = c of camera 0, filling the frame-0 rectangle rect = (x0, y0, x1, y1) (continuous
    pixel coordinates, pixel centres at i + 0.5), as seen by camera k (X_k = R X_0 + t), on an ss x supersampled grid.
    Returns colour [ss*RES, ss*RES, 3], inside mask and camera-k depth (z) per sub-pixel."""
    vv, uu = np.mgrid[0:RES * ss, 0:RES * ss].astype(np.float64)
    r = np.stack([((uu + 0.5) / ss - Kr[0, 2]) / Kr[0, 0], ((vv + 0.5) / ss - Kr[1, 2]) / Kr[1, 1], np.ones_like(uu)], -1)
    nk = R @ n                                       # n.X_0 = c with X_0 = R^T (X_k - t)  <=>  nk.X_k = c + nk.t
    with np.errstate(divide="ignore", invalid="ignore"):
        lam = (c + nk @ t) / (r @ nk)                # depth z_k along the ray (r_z = 1)
        X0 = (lam[..., None] * r - t) @ R            # R^T (X_k - t), row-vector form
        u0 = Kr[0, 0] * X0[..., 0] / X0[..., 2] + Kr[0, 2]
        v0 = Kr[1, 1] * X0[..., 1] / X0[..., 2] + Kr[1, 2]
    x0, y0, x1, y1 = rect
    inside = np.isfinite(lam) & (lam > 0) & (X0[..., 2] > 0) & (u0 >= x0) & (u0 < x1) & (v0 >= y0) & (v0 < y1)
    cx0, cy0, cx1, cy1 = crop
    pu = np.where(inside, cx0 + (u0 - x0) / (x1 - x0) * (cx1 - cx0) - 0.5, -10).astype(np.float32)
    pv = np.where(inside, cy0 + (v0 - y0) / (y1 - y0) * (cy1 - cy0) - 0.5, -10).astype(np.float32)
    col = cv2.remap(src, pu, pv, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return col, inside, np.where(inside, lam, 0.0)


def plane_depth(Kr, R, t, n, c):
    """Camera-k depth (z) of the plane n.X_0 = c at every pixel centre (0 where the ray misses it)."""
    vv, uu = np.mgrid[0:RES, 0:RES] + 0.5
    r = np.stack([(uu - Kr[0, 2]) / Kr[0, 0], (vv - Kr[1, 2]) / Kr[1, 1], np.ones((RES, RES))], -1)
    nk = R @ n
    with np.errstate(divide="ignore", invalid="ignore"):
        lam = (c + nk @ t) / (r @ nk)
    return np.where(np.isfinite(lam) & (lam > 0), lam, 0).astype(np.float32)


def composite(fk, Kr, n, c, rect, src, crop, occ_tol=0.02, ss=SS):
    """Frame k of the region twin: clean image, coverage alpha, picture depth, and the sub-pixel visibility."""
    col, inside, lam = poster_view(Kr, fk["R"], fk["t"], n, c, rect, src, crop, ss)
    Ds = np.repeat(np.repeat(fk["dep"], ss, 0), ss, 1)
    vis = inside & ~((Ds > 0) & (Ds < lam * (1 - occ_tol)))
    cnt = vis.reshape(RES, ss, RES, ss).sum((1, 3)).astype(np.float32)
    a = cnt / (ss * ss)
    colp = (col * vis[..., None]).reshape(RES, ss, RES, ss, 3).sum((1, 3)) / np.maximum(cnt, 1)[..., None]
    dp = (lam * vis).reshape(RES, ss, RES, ss).sum((1, 3)) / np.maximum(cnt, 1)
    img = np.where((a > 0)[..., None], a[..., None] * colp + (1 - a[..., None]) * fk["img"], fk["img"]).astype(np.float32)
    return img, a, dp.astype(np.float32), inside


def depicted_depth(raw, rect, crop, mask0):
    """Sensor depth of the picture source at every frame-0 pixel centre inside the picture (nearest), 0 elsewhere."""
    x0, y0, x1, y1 = rect; cx0, cy0, cx1, cy1 = crop
    vv, uu = np.mgrid[0:RES, 0:RES] + 0.5
    su = np.clip(np.floor(cx0 + (uu - x0) / (x1 - x0) * (cx1 - cx0)).astype(int), 0, raw.shape[1] - 1)
    sv = np.clip(np.floor(cy0 + (vv - y0) / (y1 - y0) * (cy1 - cy0)).astype(int), 0, raw.shape[0] - 1)
    d = raw[sv, su]
    return np.where(mask0 & np.isfinite(d) & (d > 0), d, 0).astype(np.float32)


def make_region_twin(meta, traj_root, variant, pic, frames=None, rng=None):
    """One region twin from a scene twin's meta (None when the placement does not exist). pic = bank entry."""
    fr, Kr = frames if frames is not None else reproduce_twin(meta, traj_root)
    d0, m0 = fr[0]["dep"], fr[0]["m"]
    info = {"variant": variant}
    if variant == "planar":
        pl, frac_max = planar_rect(d0, m0, Kr, rng)
        info["planar_max_rect_frac"] = frac_max
        if pl is None:
            return None, info
        rect, n, c = pl
    else:
        rect = fill_rect(FILLS[variant])
        pl = fill_plane(d0, m0, rect)
        if pl is None:
            return None, info
        n, c = pl
    x0, y0, x1, y1 = rect
    src, raw, crop = load_picture(traj_root, pic["rec"], pic["fid"], (x1 - x0) / (y1 - y0))
    frames_u8, depth, pmask = [], [], []
    for k, fk in enumerate(fr):
        img, a, dp, inside = composite(fk, Kr, n, c, rect, src, crop)
        pm = (a >= 0.5) & fk["m"]
        frames_u8.append(to_u8(img, fk["m"], fk["nz"]))
        depth.append(np.where(pm, plane_depth(Kr, fk["R"], fk["t"], n, c), fk["dep"]).astype(np.float16))
        pmask.append(pm)
    dd = depicted_depth(raw, rect, crop, pmask[0])
    xc, yc = (x0 + x1) / 2, (y0 + y1) / 2
    ray = np.array([(xc - Kr[0, 2]) / Kr[0, 0], (yc - Kr[1, 2]) / Kr[1, 1], 1.0])
    z_c = float(c / (n @ ray))
    vv, uu = np.mgrid[0:RES, 0:RES] + 0.5
    inr = (uu >= x0) & (uu < x1) & (vv >= y0) & (vv < y1)
    info.update(rect=[float(v) for v in rect], plane_n=n.tolist(), plane_c=float(c), area_frac=float((x1 - x0) * (y1 - y0) / RES ** 2),
                visible_frac=[float(p.mean()) for p in pmask], occluded_frac0=float((inr & m0 & ~pmask[0]).sum() / max(inr.sum(), 1)),
                picture=pic, z_plane_center=z_c, s_eff=float(meta["s"] * meta["z_med"] / z_c) if z_c > 0 else None)
    return (frames_u8, np.stack(depth), np.stack(pmask), dd), info


def save_region(out, info, meta, root, tag, base_dir):
    frames, depth, pmask, dd = out
    d = os.path.join(root, info["variant"], tag)
    os.makedirs(d, exist_ok=True)
    for k, f in enumerate(frames):
        cv2.imwrite(os.path.join(d, f"{k:02d}.png"), cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
    np.savez_compressed(os.path.join(d, "gt_depth.npz"), depth=depth, poster_mask=pmask, depicted=dd.astype(np.float16))
    m = {**meta, "family": "region_twin", "cls": "region", "region": info, "base_scene_dir": base_dir}
    for k in ("classical_t", "classical_t_scene", "classical_t_print"):
        m.pop(k, None)
    json.dump(m, open(os.path.join(d, "meta.json"), "w"))
    return d


def pick_picture(bank, rec, tag, variant):
    rng = np.random.default_rng(zlib.crc32((tag + "/" + variant).encode()))
    pool = [b for b in bank if ood_scene(b["rec"]) != ood_scene(rec)]
    return pool[int(rng.integers(len(pool)))]


# ----------------------------------------------------------------------------- unit tests

def unit_tests(scene_dirs, traj_root, bank, out):
    """Per scene twin: (1) the reproduction equals the stored twin (frames, GT); per variant: (2) pixels without picture
    coverage in every frame are bit-identical to the scene twin; (3) frame-0 picture pixels match the picture crop resized
    to R (mean abs diff ~ noise); (4) the picture moves by the plane homography H_k = Kr (R + t n^T / c) Kr^-1 (frame-0
    picture warped by H_k vs frame k on visible, unoccluded picture pixels); (5) GT picture depth back-projects onto the
    plane (rel. err < 2e-3, float16); (6) area and depicted relief."""
    from analyze_all import plane_resid
    res = []
    for sd in scene_dirs:
        meta = json.load(open(os.path.join(sd, "meta.json")))
        fr, Kr = reproduce_twin(meta, traj_root)
        stored = [cv2.cvtColor(cv2.imread(os.path.join(sd, f"{k:02d}.png")), cv2.COLOR_BGR2RGB) for k in range(4)]
        gtd = np.load(os.path.join(sd, "gt_depth.npz"))["depth"]
        row = {"twin": sd, "s": meta["s"],
               "repro_frames_maxabs": int(max(np.abs(to_u8(f["img"], f["m"], f["nz"]).astype(int) - s.astype(int)).max() for f, s in zip(fr, stored))),
               "repro_gt_maxabs": float(max(np.abs(f["dep"].astype(np.float16).astype(np.float32) - g.astype(np.float32)).max() for f, g in zip(fr, gtd)))}
        tag = os.path.basename(sd)
        for v in VARIANTS:
            rng = np.random.default_rng(zlib.crc32((tag + "/" + v + "/place").encode()))
            pic = pick_picture(bank, meta["src_scene"], tag, v)
            o, info = make_region_twin(meta, traj_root, v, pic, frames=(fr, Kr), rng=rng)
            if o is None:
                row[v] = {"made": False, **{k: info[k] for k in info if k != "variant"}}
                continue
            frames, depth, pmask, dd = o
            x0, y0, x1, y1 = info["rect"]; n = np.asarray(info["plane_n"]); c = info["plane_c"]
            r = {"made": True, "area_frac": info["area_frac"], "visible_frac": info["visible_frac"], "s_eff": info["s_eff"],
                 "occluded_frac0": info["occluded_frac0"]}
            src, raw, crop = load_picture(traj_root, pic["rec"], pic["fid"], (x1 - x0) / (y1 - y0))
            alphas = [composite(fk, Kr, n, c, info["rect"], src, crop)[1] for fk in fr]
            r["outside_maxabs"] = int(max(np.abs(f.astype(int) - s.astype(int))[a == 0].max(initial=0) for f, s, a in zip(frames, stored, alphas)))
            # (3) frame 0 picture vs the crop resized to the rectangle (interior pixels, 2 px margin)
            cx0, cy0, cx1, cy1 = crop
            ref = cv2.resize(src[int(round(cy0)):int(round(cy1)), int(round(cx0)):int(round(cx1))],
                             (int(round(x1 - x0)), int(round(y1 - y0))), interpolation=cv2.INTER_AREA)
            ys, xs = int(np.ceil(y0)), int(np.ceil(x0))
            hh, ww = min(ref.shape[0], RES - ys), min(ref.shape[1], RES - xs)
            f0 = frames[0][ys:ys + hh, xs:xs + ww].astype(np.float32) / 255
            pm0 = pmask[0][ys:ys + hh, xs:xs + ww]; inner = np.zeros_like(pm0); inner[2:-2, 2:-2] = True
            r["frame0_pic_meanabs"] = float(np.abs(f0 - ref[:hh, :ww])[pm0 & inner].mean()) if (pm0 & inner).any() else None
            # (4) homography motion
            errs = []
            for k in range(1, 4):
                R, t = fr[k]["R"], fr[k]["t"]
                H = Kr @ (R + np.outer(t, n) / c) @ np.linalg.inv(Kr)
                Hp = np.array([[1, 0, 0.5], [0, 1, 0.5], [0, 0, 1]]); Hm = np.array([[1, 0, -0.5], [0, 1, -0.5], [0, 0, 1]])
                Hi = Hm @ H @ Hp                                    # index coordinates (centres at integers)
                w0 = cv2.warpPerspective(frames[0].astype(np.float32), Hi, (RES, RES), flags=cv2.INTER_LINEAR, borderValue=(-1, -1, -1))
                ok = pmask[k] & (cv2.erode(pmask[k].astype(np.uint8), np.ones((5, 5), np.uint8)) > 0) & (w0[..., 0] >= 0)
                errs.append(float(np.abs(w0 - frames[k].astype(np.float32))[ok].mean() / 255) if ok.any() else None)
            r["homography_meanabs"] = errs
            # (5) GT picture depth on the plane
            pe = []
            for k in range(4):
                d = depth[k].astype(np.float32); ok = pmask[k] & (d > 0)
                if not ok.any():
                    pe.append(None); continue
                vv, uu = np.nonzero(ok)
                Xk = np.stack([(uu + 0.5 - Kr[0, 2]) / Kr[0, 0], (vv + 0.5 - Kr[1, 2]) / Kr[1, 1], np.ones(len(uu))], -1) * d[ok][:, None]
                X0 = (Xk - fr[k]["t"]) @ fr[k]["R"]
                pe.append(float(np.abs(X0 @ n / c - 1).max()))
            r["plane_rel_err_max"] = pe
            ok = pmask[0] & (dd > 0)
            r["depicted_relief"] = float(plane_resid(1 / np.where(ok, dd, 1), ok)) if ok.sum() > 100 else None
            row[v] = r
            if v in ("planar", "fill50") and "sheet_" + v not in row:
                sheet = np.concatenate([np.concatenate(stored, 1), np.concatenate(frames, 1)], 0)
                cv2.imwrite(os.path.join(out, f"unit_sheet_{v}_{tag}.jpg"), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR)); row["sheet_" + v] = True
        res.append(row)
        print(json.dumps(row, default=float), flush=True)
    return res


# ----------------------------------------------------------------------------- main

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--twin_root", required=True, help="scene twin root (raw, unprocessed): <root>/traj/scene/s<level>/<item>")
    ap.add_argument("--traj_root", required=True, help="source recordings (rgbd_to_traj.py output) of the same split")
    ap.add_argument("--out", required=True)
    ap.add_argument("--bank", default=None, help="picture bank json (built with --make_bank)")
    ap.add_argument("--make_bank", action="store_true", help="build the picture bank of the split's recordings and exit")
    ap.add_argument("--variants", default=",".join(VARIANTS))
    ap.add_argument("--levels", default=None, help="comma list of s levels to use (default all)")
    ap.add_argument("--ref_every", type=int, default=1, help="use every n-th reference frame of a recording (subsample)")
    ap.add_argument("--shard", default="0/1", help="k/n over recordings")
    ap.add_argument("--test", type=int, default=0, help="unit tests on this many scene twins, then exit")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    twins = sorted(glob.glob(os.path.join(a.twin_root, "traj", "scene", "s*", "*")))
    recs = sorted({os.path.basename(t).rsplit("_", 1)[0] for t in twins})
    if a.make_bank:
        bank = picture_bank(a.traj_root, recs)
        json.dump(bank, open(a.bank, "w"), indent=0)
        print(f"bank: {len(bank)} pictures from {len({b['rec'] for b in bank})} recordings"); raise SystemExit
    bank = json.load(open(a.bank))
    if a.test:
        rng = np.random.default_rng(0)
        pick = [twins[int(i)] for i in rng.choice(len(twins), a.test, replace=False)]
        res = unit_tests(pick, a.traj_root, bank, a.out)
        json.dump(res, open(os.path.join(a.out, "unit_tests_region.json"), "w"), indent=1, default=float)
        raise SystemExit
    k_sh, n_sh = (int(x) for x in a.shard.split("/"))
    levels = None if a.levels is None else [float(x) for x in a.levels.split(",")]
    variants = a.variants.split(",")
    idx = open(os.path.join(a.out, f"index_{k_sh}of{n_sh}.jsonl"), "a")
    t0 = time.time(); n_made = n_none = 0
    for rec in recs[k_sh::n_sh]:
        mine = [t for t in twins if os.path.basename(t).rsplit("_", 1)[0] == rec]
        refs = sorted({os.path.basename(t) for t in mine})[::a.ref_every]
        for sd in mine:
            meta = json.load(open(os.path.join(sd, "meta.json")))
            tag = os.path.basename(sd)
            if tag not in refs or (levels is not None and not any(abs(meta["s"] - l) < 1e-9 for l in levels)):
                continue
            lvl = os.path.basename(os.path.dirname(sd))
            todo = [v for v in variants if not os.path.exists(os.path.join(a.out, v, lvl, tag, "meta.json"))]
            if not todo:
                continue
            frames = reproduce_twin(meta, a.traj_root)
            for v in todo:
                rng = np.random.default_rng(zlib.crc32((tag + "/" + v + "/place").encode()))
                o, info = make_region_twin(meta, a.traj_root, v, pick_picture(bank, rec, tag, v), frames=frames, rng=rng)
                if o is None:
                    n_none += 1
                    idx.write(json.dumps({"variant": v, "base_scene_dir": sd, "made": False, **info}) + "\n"); continue
                d = save_region(o, info, meta, a.out, os.path.join(lvl, tag), sd)
                idx.write(json.dumps({"variant": v, "base_scene_dir": sd, "made": True, "dir": d, "s": meta["s"],
                                      "area_frac": info["area_frac"], "s_eff": info["s_eff"]}) + "\n"); idx.flush()
                n_made += 1
        print(rec, f"made={n_made} none={n_none} {time.time() - t0:.0f}s", flush=True)
    print(f"DONE made={n_made} none={n_none} seconds={time.time() - t0:.0f}")
