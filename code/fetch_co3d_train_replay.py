"""CO3Dv2 TRAIN-split replay set for fine-tuning (real multi-view data, non-regression), via HTTP range requests.

Sequences: per category (the 41 categories of VGGT's CO3D eval) the sequences of the 'train' list of
set_lists_fewview_dev.json (the split VGGT trains on) with viewpoint_quality_score > 0.5 and >= 50
train frames. Sequences in the 'val'/'test' lists of that file (the eval pool of eval_nonreg.py) and
the sequences of data/co3d_subset/subset.json are excluded (asserted). --n_per_cat sequences per
category, chosen with numpy default_rng([seed, category index]); one replay item per sequence.
Frames: 4 frames of the sequence (train-list order = capture order): a window covering a random
fraction U(0.03, 0.35) of the sequence (about 10 to 125 degrees of a turntable-like orbit), 4
distinct frames in it, sorted; frame 0 is the first. So the baselines vary from item to item.

Geometry (per frame): CO3D PyTorch3D cameras -> OpenCV camera-from-world (as test_co3d.py), and
'ndc_isotropic' intrinsics -> pixels: f_px = f_ndc * min(W,H)/2, c_px = (W,H)/2 - p_ndc * min(W,H)/2
(implicitron's conversion; continuous coordinates, pixel (u,v) centre = (u+0.5, v+0.5), the same
convention as vggt_lora.load_seq). CO3D focal lengths differ from frame to frame (median spread over
a sequence 3-12%), so a plain shared crop cannot have one K. Each item therefore uses ONE virtual
518x518 pinhole camera, K = [[f,0,259],[0,f,259],[0,0,1]] (principal point at the centre, as VGGT
assumes), where f is the smallest focal length whose centred square view lies inside all 4 frames:
for every frame this is a centre square crop plus a small zoom (<= a few %), i.e. a pure intrinsics
change (a 2D homography; the rays, the camera pose and the z of every pixel are unchanged).
RGB: INTER_AREA pre-scaling, then bilinear remap. Depth: depths/*.geometric.png (float16 bits) x
scale_adjustment, set to 0 outside depth_masks/*.png and where not finite or <= 0; nearest sampling
(the source pixel containing the ray); saved as float16 planar z in CO3D scene units.

Output per item (format of gen_twins.save_replay, read by vggt_lora.load_seq): <out>/co3d_<cat>_<seq>/
00..03.png, gt_depth.npz (depth [4,518,518] float16, 0 = invalid), meta.json ("K", "cams" R_cw/t_cw,
"family": "replay_co3d", "cls": "scene", category, sequence, frame numbers, per-frame source K, zoom,
valid fractions, rot_deg / baseline_rel of each frame w.r.t. frame 0). <out>/list.txt lists the items
whose every frame has >= --min_valid (0.5%) valid depth pixels and whose virtual camera enlarges no frame by
more than --max_zoom (1.25; CO3D focal annotations of one item can differ up to 4x); the others move to
<out>/_dropped/. The 0->3 reprojection check runs on every listed item (build_log.json).
Raw downloads (the 12 files of each item) are kept under --raw. --check N runs the consistency checks
(cross-view depth reprojection, full-res vs 518 depth at projected 3D points) on the first N items.
"""
import argparse, gzip, io, json, os, sys, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fetch_co3d_subset import SEEN_CATEGORIES, convert_pt3d_RT_to_opencv, fetch_annotations  # noqa: E402

RES = 518
N_FRAMES = 4
SPAN = (0.03, 0.35)
MIN_TRAIN_FRAMES = 50
URL = "https://dl.fbaipublicfiles.com/co3dv2_231130/"


# ----------------------------------------------------------------------------- geometry

def ndc_isotropic_to_K(f_ndc, p_ndc, W, H):
    s = min(W, H) / 2.0
    return np.array([[f_ndc[0] * s, 0, W / 2.0 - p_ndc[0] * s],
                     [0, f_ndc[1] * s, H / 2.0 - p_ndc[1] * s], [0, 0, 1]], dtype=np.float64)


def virtual_K(Ks, sizes, res=RES, margin=0.5):
    """Centred square pinhole camera whose view lies inside every frame (sizes: (W, H))."""
    a = min(min((K[0, 2] - margin) / K[0, 0], (W - K[0, 2] - margin) / K[0, 0],
                (K[1, 2] - margin) / K[1, 1], (H - K[1, 2] - margin) / K[1, 1]) for K, (W, H) in zip(Ks, sizes))
    f = (res / 2.0) / a
    return np.array([[f, 0, res / 2.0], [0, f, res / 2.0], [0, 0, 1]])


def src_coords(K_src, K_v, res=RES):
    """Continuous source coordinates (corner origin) of the centres of the res x res virtual pixels."""
    v, u = np.mgrid[0:res, 0:res].astype(np.float64)
    x = (u + 0.5 - K_v[0, 2]) / K_v[0, 0]
    y = (v + 0.5 - K_v[1, 2]) / K_v[1, 1]
    return K_src[0, 0] * x + K_src[0, 2], K_src[1, 1] * y + K_src[1, 2]


def warp_rgb(rgb, K_src, K_v, res=RES):
    import cv2
    a = K_v[0, 0] / K_src[0, 0]                    # output pixels per source pixel
    K = K_src.copy()
    if a < 1:                                       # anti-alias: INTER_AREA pre-scale, K scaled with it
        h, w = rgb.shape[:2]
        nw, nh = max(1, int(round(w * a))), max(1, int(round(h * a)))
        rgb = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA)
        K[0] *= nw / w; K[1] *= nh / h
    qx, qy = src_coords(K, K_v, res)
    return cv2.remap(rgb, (qx - 0.5).astype(np.float32), (qy - 0.5).astype(np.float32),
                     interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def warp_depth(depth, K_src, K_v, res=RES):
    """Nearest sampling: the source pixel that contains the ray; z is unchanged (same pose)."""
    qx, qy = src_coords(K_src, K_v, res)
    ix, iy = np.floor(qx).astype(int), np.floor(qy).astype(int)
    h, w = depth.shape
    ok = (ix >= 0) & (ix < w) & (iy >= 0) & (iy < h)
    out = np.zeros((res, res), np.float32)
    out[ok] = depth[iy[ok], ix[ok]]
    return out


def load_depth(png_bytes, mask_bytes, scale_adjustment):
    """CO3D depth: 16-bit PNG holding float16 bits (co3d _load_16big_png_depth) x scale_adjustment,
    zeroed outside the depth mask and where not finite / <= 0."""
    from PIL import Image
    dp = Image.open(io.BytesIO(png_bytes))
    d = np.frombuffer(np.array(dp, dtype=np.uint16), dtype=np.float16).astype(np.float32).reshape(dp.size[1], dp.size[0])
    d = d * float(scale_adjustment)
    m = np.array(Image.open(io.BytesIO(mask_bytes)).convert("L")) > 0
    assert m.shape == d.shape, (m.shape, d.shape)
    d[~m | ~np.isfinite(d) | (d <= 0)] = 0
    return d


def rot_deg(R):
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))


# ----------------------------------------------------------------------------- selection

def category_frames(raw_anno, cat):
    sl = json.load(open(os.path.join(raw_anno, cat, "set_lists", "set_lists_fewview_dev.json")))
    sa = json.loads(gzip.open(os.path.join(raw_anno, cat, "sequence_annotations.jgz")).read())
    fa = json.loads(gzip.open(os.path.join(raw_anno, cat, "frame_annotations.jgz")).read())
    held = {s for k in sl if k != "train" for s, _, _ in sl[k]}
    good = {s["sequence_name"] for s in sa if s["viewpoint_quality_score"] > 0.5}
    train = {}
    for s, fn, fp in sl["train"]:
        train.setdefault(s, []).append(fn)
    by = {}
    for f in fa:
        by.setdefault(f["sequence_name"], {})[f["frame_number"]] = f
    seqs = {s: [by[s][fn] for fn in sorted(fns)] for s, fns in train.items()
            if s in good and s not in held and len(fns) >= MIN_TRAIN_FRAMES}
    return seqs, held


def select_items(raw_anno, n_per_cat, seed, exclude, categories):
    items = []
    for ci, cat in enumerate(SEEN_CATEGORIES):
        if cat not in categories:
            continue
        seqs, held = category_frames(raw_anno, cat)
        assert not (set(seqs) & exclude.get(cat, set())), f"{cat}: overlap with the eval subset"
        rng = np.random.default_rng([seed, ci])
        names = sorted(seqs)
        for s in [names[k] for k in sorted(rng.choice(len(names), min(n_per_cat, len(names)), replace=False))]:
            fr = seqs[s]
            n = len(fr)
            frac = rng.uniform(*SPAN)
            span = int(np.clip(round(frac * n), N_FRAMES, n))
            start = int(rng.integers(0, n - span + 1))
            idx = sorted(int(i) for i in rng.choice(np.arange(start, start + span), N_FRAMES, replace=False))
            items.append({"category": cat, "sequence": s, "n_train_frames": n, "span_frac": float(frac),
                          "idx": idx, "frames": [fr[i] for i in idx]})
    return items


# ----------------------------------------------------------------------------- per item

def build_item(item, files):
    """files: {relative path: bytes} for the 12 files -> (frames, depths, meta)."""
    from PIL import Image
    Ks, sizes, rgbs, deps, cams, srcK = [], [], [], [], [], []
    for f in item["frames"]:
        rgb = np.array(Image.open(io.BytesIO(files[f["image"]["path"]])).convert("RGB"))
        H, W = rgb.shape[:2]
        assert [H, W] == list(f["image"]["size"]), (f["image"]["path"], (H, W), f["image"]["size"])
        assert f["viewpoint"]["intrinsics_format"] == "ndc_isotropic"
        d = load_depth(files[f["depth"]["path"]], files[f["depth"]["mask_path"]], f["depth"]["scale_adjustment"])
        assert d.shape == (H, W), (d.shape, (H, W))
        K = ndc_isotropic_to_K(f["viewpoint"]["focal_length"], f["viewpoint"]["principal_point"], W, H)
        E = convert_pt3d_RT_to_opencv(f["viewpoint"]["R"], f["viewpoint"]["T"])
        Ks.append(K); sizes.append((W, H)); rgbs.append(rgb); deps.append(d)
        cams.append({"R_cw": E[:, :3].tolist(), "t_cw": E[:, 3].tolist()})
    Kv = virtual_K(Ks, sizes)
    frames = [warp_rgb(r, K, Kv) for r, K in zip(rgbs, Ks)]
    depths = [warp_depth(d, K, Kv) for d, K in zip(deps, Ks)]
    for K, (W, H) in zip(Ks, sizes):                  # crop-only K of the same 518 grid (reference)
        s = RES / min(W, H)
        srcK.append([[K[0, 0] * s, 0, (K[0, 2] - (W - min(W, H)) / 2) * s],
                     [0, K[1, 1] * s, (K[1, 2] - (H - min(W, H)) / 2) * s], [0, 0, 1]])
    d0 = depths[0][depths[0] > 0]
    z_med = float(np.median(d0)) if d0.size else float("nan")
    R0, t0 = np.asarray(cams[0]["R_cw"]), np.asarray(cams[0]["t_cw"])
    C0 = -R0.T @ t0
    rot, base = [], []
    for c in cams:
        R, t = np.asarray(c["R_cw"]), np.asarray(c["t_cw"])
        rot.append(rot_deg(R @ R0.T)); base.append(float(np.linalg.norm(-R.T @ t - C0) / z_med))
    meta = {"family": "replay_co3d", "cls": "scene", "category": item["category"], "sequence": item["sequence"],
            "K": Kv.tolist(), "n_frames": N_FRAMES, "src_frame_numbers": [int(f["frame_number"]) for f in item["frames"]],
            "src_images": [f["image"]["path"] for f in item["frames"]], "src_size_wh": [list(s) for s in sizes],
            "src_K_px": [K.tolist() for K in Ks], "K_crop_only_per_frame": srcK,
            "zoom_per_frame": [float(Kv[0, 0] / (K[0, 0] * RES / min(W, H))) for K, (W, H) in zip(Ks, sizes)],
            "scale_adjustment": [float(f["depth"]["scale_adjustment"]) for f in item["frames"]],
            "valid_frac": [float((d > 0).mean()) for d in depths], "z_med": z_med, "depth_units": "CO3D scene units",
            "rot_deg": rot, "baseline_rel": base, "span_frac": item["span_frac"], "n_train_frames": item["n_train_frames"],
            "cams": cams}
    return frames, depths, meta, (rgbs, deps, Ks)


def save_item(frames, depths, meta, root, tag):
    import cv2
    d = os.path.join(root, tag)
    os.makedirs(d, exist_ok=True)
    for k, fr in enumerate(frames):
        cv2.imwrite(os.path.join(d, f"{k:02d}.png"), cv2.cvtColor(fr, cv2.COLOR_RGB2BGR))
    np.savez_compressed(os.path.join(d, "gt_depth.npz"), depth=np.stack(depths).astype(np.float16))
    json.dump(meta, open(os.path.join(d, "meta.json"), "w"))
    return d


# ----------------------------------------------------------------------------- checks

def reproject_check(world, mask, K, cams, depth, src=0, dst=3, tol=0.05):
    """Frame-src GT points (world, from load_seq) projected into frame dst; GT depth agreement."""
    R, t = np.asarray(cams[dst]["R_cw"]), np.asarray(cams[dst]["t_cw"])
    X = world[src][mask[src]] @ R.T + t
    z = X[:, 2]
    u = K[0, 0] * X[:, 0] / z + K[0, 2]
    v = K[1, 1] * X[:, 1] / z + K[1, 2]
    iu, iv = np.floor(u).astype(int), np.floor(v).astype(int)
    h, w = depth.shape[1:]
    inb = (z > 0) & (iu >= 0) & (iu < w) & (iv >= 0) & (iv < h)
    dd = depth[dst][iv[inb], iu[inb]]
    ok = dd > 0
    r = z[inb][ok] / dd[ok]
    return {"n_src": int(mask[src].sum()), "frac_in_view": float(inb.mean()) if len(inb) else 0.0,
            "n_compared": int(ok.sum()), "frac_within_5pct": float(np.mean(np.abs(r - 1) < tol)) if ok.any() else None,
            "frac_occluded_gt_5pct": float(np.mean(r > 1 + tol)) if ok.any() else None,
            "median_abs_rel": float(np.median(np.abs(r - 1))) if ok.any() else None}


def point_check(meta, raw, depths518, n=300, seed=0):
    """3D points from frame-0 full-res GT depth, projected into the 518 virtual cameras of frames 0
    and 3 and into full-res frame 3: 518 depth vs the point's z, and 518 vs full-res depth of frame 3."""
    rgbs, deps, Ks = raw
    Kv = np.asarray(meta["K"])
    cams = meta["cams"]
    rng = np.random.default_rng(seed)
    vv, uu = np.nonzero(deps[0] > 0)
    if len(vv) == 0:
        return None
    sel = rng.choice(len(vv), min(n, len(vv)), replace=False)
    u, v = uu[sel] + 0.5, vv[sel] + 0.5
    z = deps[0][vv[sel], uu[sel]]
    K0 = Ks[0]
    Xc = np.stack([(u - K0[0, 2]) / K0[0, 0] * z, (v - K0[1, 2]) / K0[1, 1] * z, z], 1)
    R0, t0 = np.asarray(cams[0]["R_cw"]), np.asarray(cams[0]["t_cw"])
    Xw = (Xc - t0) @ R0                                                  # camera 0 -> world
    out = {}
    for k in (0, 3):
        R, t = np.asarray(cams[k]["R_cw"]), np.asarray(cams[k]["t_cw"])
        Xk = Xw @ R.T + t
        pu, pv = Kv[0, 0] * Xk[:, 0] / Xk[:, 2] + Kv[0, 2], Kv[1, 1] * Xk[:, 1] / Xk[:, 2] + Kv[1, 2]
        iu, iv = np.floor(pu).astype(int), np.floor(pv).astype(int)
        inb = (iu >= 0) & (iu < RES) & (iv >= 0) & (iv < RES)
        d518 = depths518[k][iv[inb], iu[inb]].astype(np.float64)
        ok = d518 > 0
        out[f"f{k}_518_vs_point_within_1pct"] = float(np.mean(np.abs(d518[ok] / Xk[inb][ok, 2] - 1) < 0.01)) if ok.any() else None
        out[f"f{k}_518_vs_point_within_5pct"] = float(np.mean(np.abs(d518[ok] / Xk[inb][ok, 2] - 1) < 0.05)) if ok.any() else None
        if k == 3:                                                       # same point in full-res frame 3
            Kf = Ks[3]
            fu, fv = Kf[0, 0] * Xk[:, 0] / Xk[:, 2] + Kf[0, 2], Kf[1, 1] * Xk[:, 1] / Xk[:, 2] + Kf[1, 2]
            # the virtual pixel maps back to the source pixel containing its centre
            qx = Kf[0, 0] * ((iu + 0.5 - Kv[0, 2]) / Kv[0, 0]) + Kf[0, 2]
            qy = Kf[1, 1] * ((iv + 0.5 - Kv[1, 2]) / Kv[1, 1]) + Kf[1, 2]
            out["f3_virtual_pixel_vs_fullres_projection_px"] = float(np.median(np.hypot(qx[inb] - fu[inb], qy[inb] - fv[inb])))
            hf, wf = deps[3].shape
            jx, jy = np.floor(qx[inb]).astype(int), np.floor(qy[inb]).astype(int)
            okf = (jx >= 0) & (jx < wf) & (jy >= 0) & (jy < hf)
            dfull = np.zeros(len(jx)); dfull[okf] = deps[3][jy[okf], jx[okf]]
            out["f3_518_equals_fullres_source_pixel"] = float(np.mean(dfull == depths518[3][iv[inb], iu[inb]].astype(np.float32).astype(np.float64)))
        out[f"f{k}_n"] = int(ok.sum())
    return out


# ----------------------------------------------------------------------------- fetch + build per category

def process_category(cat, urls, items, raw, out, n_check):
    from remotezip import RemoteZip
    need = {it["sequence"]: it for it in items}
    done, rows, nbytes = set(), [], 0
    for u in urls:
        if not set(need) - done:
            break
        for attempt in range(5):
            try:
                with RemoteZip(u) as z:
                    names = set(z.namelist())
                    for s, it in need.items():
                        if s in done or f"{cat}/{s}/images/" not in names:
                            continue
                        files = {}
                        for f in it["frames"]:
                            for p in (f["image"]["path"], f["depth"]["path"], f["depth"]["mask_path"]):
                                lp = os.path.join(raw, p)
                                if os.path.exists(lp):
                                    files[p] = open(lp, "rb").read()
                                else:
                                    b = z.read(p); nbytes += len(b)
                                    os.makedirs(os.path.dirname(lp), exist_ok=True)
                                    open(lp, "wb").write(b)
                                    files[p] = b
                        frames, depths, meta, rawd = build_item(it, files)
                        meta["src_zip"] = os.path.basename(u)
                        tag = f"co3d_{cat}_{s}"
                        d = save_item(frames, depths, meta, out, tag)
                        row = {"dir": d, "category": cat, "sequence": s, "valid_frac": meta["valid_frac"],
                               "rot_deg": meta["rot_deg"], "baseline_rel": meta["baseline_rel"], "zoom": meta["zoom_per_frame"]}
                        if len(rows) < n_check:
                            row["check"] = run_checks(d, meta, rawd, depths)
                        rows.append(row)
                        done.add(s)
                break
            except Exception as e:
                print(f"  {cat} {u} attempt {attempt}: {type(e).__name__}: {e}", flush=True)
                time.sleep(10 * (attempt + 1))
    return cat, rows, sorted(set(need) - done), nbytes


def run_checks(d, meta, rawd, depths):
    out = {"point": point_check(meta, rawd, depths)}
    try:
        from vggt_lora import load_seq                                   # the training reader itself
        seq = load_seq(d)
        out["reader"] = "vggt_lora.load_seq"
    except Exception as e:                                               # same maths, local copy
        out["reader"] = f"local ({type(e).__name__})"
        seq = load_seq_local(d)
    K = np.asarray(meta["K"])
    out["reproj_0to3"] = reproject_check(seq["world_points"], seq["point_masks"], K, meta["cams"], seq["depths"])
    out["reproj_3to0"] = reproject_check(seq["world_points"], seq["point_masks"], K, meta["cams"], seq["depths"], src=3, dst=0)
    return out


def load_seq_local(seq_dir):
    """vggt_lora.load_seq geometry (rays (u+0.5-cx)/fx, world = R^T (X - t))."""
    meta = json.load(open(os.path.join(seq_dir, "meta.json")))
    dep = np.load(os.path.join(seq_dir, "gt_depth.npz"))["depth"].astype(np.float32)
    S, H, W = dep.shape
    K = np.asarray(meta["K"], np.float32)
    ext = np.stack([np.c_[np.asarray(c["R_cw"]), np.asarray(c["t_cw"])] for c in meta["cams"]]).astype(np.float32)
    vv, uu = np.mgrid[0:H, 0:W].astype(np.float32)
    rays = np.stack([(uu + 0.5 - K[0, 2]) / K[0, 0], (vv + 0.5 - K[1, 2]) / K[1, 1], np.ones_like(uu)], -1)
    cam = rays[None] * dep[..., None]
    R, t = ext[:, :3, :3], ext[:, :3, 3]
    world = np.einsum("sij,shwj->shwi", np.transpose(R, (0, 2, 1)), cam - t[:, None, None, :])
    return {"depths": dep, "world_points": world, "point_masks": np.isfinite(dep) & (dep > 0)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="stimuli/replay_co3d")
    ap.add_argument("--raw", required=True, help="data/co3d_train_replay (raw downloads)")
    ap.add_argument("--anno", required=True, help="data/co3d_subset (raw_anno/, subset.json, links.json)")
    ap.add_argument("--n_per_cat", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--categories", default=",".join(SEEN_CATEGORIES))
    ap.add_argument("--check", type=int, default=0, help="run the checks on the first N items of each category")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--min_valid", type=float, default=0.005, help="list an item only if every frame has this valid-depth fraction")
    ap.add_argument("--max_zoom", type=float, default=1.25, help="list an item only if no frame is enlarged more than this vs its plain crop")
    a = ap.parse_args()
    t0 = time.time()
    os.makedirs(a.out, exist_ok=True); os.makedirs(a.raw, exist_ok=True)
    links = json.load(open(os.path.join(a.anno, "links.json")))["full"]
    raw_anno = os.path.join(a.anno, "raw_anno")
    cats = [c for c in a.categories.replace(":", ",").split(",") if c]          # ":" also separates (sbatch --export)
    for c in cats:                                                        # annotations (normally present)
        if not os.path.exists(os.path.join(raw_anno, c, "frame_annotations.jgz")):
            fetch_annotations(c, links[c], a.anno)
    sub = json.load(open(os.path.join(a.anno, "subset.json")))
    exclude = {}
    for r in sub["rows"]:
        exclude.setdefault(r["category"], set()).add(r["seq"])
    items = select_items(raw_anno, a.n_per_cat, a.seed, exclude, set(cats))
    print(f"[select] {len(items)} items in {len({i['category'] for i in items})} categories {time.time()-t0:.0f}s", flush=True)
    by = {c: [i for i in items if i["category"] == c] for c in cats}
    rows, missing, total = [], [], 0
    with ProcessPoolExecutor(a.workers) as ex:
        futs = [ex.submit(process_category, c, links[c], by[c], a.raw, a.out, a.check) for c in cats if by[c]]
        for fu in futs:
            c, r, m, nb = fu.result()
            rows += r; missing += [(c, s) for s in m]; total += nb
            print(f"[items] {c} {len(r)} items, missing {len(m)}, {nb/1e6:.1f} MB new {time.time()-t0:.0f}s", flush=True)
    from collections import Counter
    rows.sort(key=lambda r: r["dir"])
    for r in rows:                                                       # every frame needs some GT depth;
        r["drop"] = ("lowvalid" if min(r["valid_frac"]) < a.min_valid else    # no frame upsampled > max_zoom
                     "zoom" if max(r["zoom"]) > a.max_zoom else None)
    keep = [r for r in rows if r["drop"] is None]
    drop = [r for r in rows if r["drop"] is not None]
    if drop:
        dd = os.path.join(a.out, "_dropped"); os.makedirs(dd, exist_ok=True)
        for r in drop:
            nd = os.path.join(dd, os.path.basename(r["dir"]))
            if os.path.exists(nd):
                import shutil; shutil.rmtree(nd)
            os.rename(r["dir"], nd); r["dir"] = nd
    with open(os.path.join(a.out, "list.txt"), "w") as f:
        f.write("".join(r["dir"] + "\n" for r in keep))
    for r in keep:                                                       # cross-view GT consistency, all items
        seq, meta = load_seq_local(r["dir"]), json.load(open(os.path.join(r["dir"], "meta.json")))
        c = reproject_check(seq["world_points"], seq["point_masks"], np.asarray(meta["K"]), meta["cams"], seq["depths"])
        r["reproj_0to3"] = {k: c[k] for k in ("n_compared", "frac_within_5pct", "frac_occluded_gt_5pct", "median_abs_rel")}
    vf = np.array([r["valid_frac"] for r in keep])
    rc = [r["reproj_0to3"] for r in keep if r["reproj_0to3"]["frac_within_5pct"] is not None]
    qs = lambda v: [float(np.quantile(v, q)) for q in (0, 0.1, 0.5, 0.9, 1)] if len(v) else None
    summ = {"n_items_built": len(rows), "n_items_listed": len(keep), "min_valid": a.min_valid, "max_zoom": a.max_zoom,
            "n_dropped": dict(Counter(r["drop"] for r in drop)),
            "reproj_0to3_all_items": {"n_items": len(rc), "q0_q10_q50_q90_q100": {
                "frac_within_5pct": qs([c["frac_within_5pct"] for c in rc]),
                "frac_occluded_gt_5pct": qs([c["frac_occluded_gt_5pct"] for c in rc]),
                "frac_in_front_gt_5pct": qs([1 - c["frac_within_5pct"] - c["frac_occluded_gt_5pct"] for c in rc])}},
            "items_per_category": dict(Counter(r["category"] for r in keep)),
            "n_categories": len({r["category"] for r in keep}), "missing": missing,
            "new_bytes": total, "seed": a.seed, "n_per_cat": a.n_per_cat, "span_frac": SPAN,
            "valid_frac_median": float(np.median(vf)) if len(vf) else None,
            "valid_frac_frame_min_q10_q50": [float(np.quantile(vf.min(1), q)) for q in (0, 0.1, 0.5)] if len(vf) else None,
            "rot_deg_max_q10_q50_q90": [float(np.quantile([max(r["rot_deg"]) for r in keep], q)) for q in (0.1, 0.5, 0.9)] if keep else None,
            "baseline_rel_max_q10_q50_q90": [float(np.quantile([max(r["baseline_rel"]) for r in keep], q)) for q in (0.1, 0.5, 0.9)] if keep else None,
            "zoom_range": [float(np.min([min(r["zoom"]) for r in keep])), float(np.max([max(r["zoom"]) for r in keep]))] if keep else None,
            "runtime_s": time.time() - t0}
    checks = [dict(r["check"], dir=r["dir"]) for r in rows if "check" in r]
    json.dump({"summary": summ, "checks": checks, "items": rows}, open(os.path.join(a.out, "build_log.json"), "w"), indent=1)
    print(json.dumps(summ, indent=1), flush=True)
    for c in checks:
        print(json.dumps(c), flush=True)
    sys.exit(1 if missing else 0)


if __name__ == "__main__":
    main()
