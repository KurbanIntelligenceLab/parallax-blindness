"""CO3Dv2 TRAIN-split videos -> trajectory layout of rgbd_to_traj.py, so that gen_twins.py --type traj
builds trajectory twins (scene = real frames, print = frame i warped by the plane homography at z_med)
with the small baselines (s = 0.01-0.04) that a dense video gives (T2 add-on, advisor).

Sequences: per category (the 41 of VGGT's CO3D eval) --n_per_cat sequences of the 'train' list of
set_lists_fewview_dev.json with viewpoint_quality_score > 0.5 and >= 50 train frames
(fetch_co3d_train_replay.category_frames), drawn with default_rng([seed, category index, 11]).
EXCLUDED (asserted): every sequence of the replay set (stimuli/replay_co3d/list.txt and _dropped/, the
candidates of the replay draw), of val-CO3D (data/co3d_val/val_sequences.txt), of the 399-sequence
eval subset (data/co3d_subset/subset.json) and of every held-out set list (make_co3d_val.heldout_entries).
Only sequences whose short image side is >= --min_src (700 px) are candidates: the 518 px twin crop of
gen_twins spans ~0.7 of the stored image, so smaller sources (a third of CO3D is 400-600 px) would be
upsampled up to 2x. Frames: ALL frames of a train sequence in capture (frame_number) order (--frames all;
~200 per sequence), every 2nd only if a sequence has > --max_frames (210). The fewview_dev 'train' list holds
only half of them (blocks of 5 frames out of every 10), which leaves irregular gaps; --frames train gives
that list. Sequences are train-split by sequence, so the other frames of a train sequence are not in any
held-out list (their sequences are excluded from all of them).

Per frame: JPEG + depth/<depth mask> read by HTTP range requests (remotezip) from the public zips. Depth =
depths/*.geometric.png (float16 bits) x scale_adjustment, invalid (outside depth mask, not finite, <= 0)
-> NaN. Geometry as fetch_co3d_train_replay: PyTorch3D (R, T) -> OpenCV camera-from-world,
'ndc_isotropic' -> pixels. CO3D focal lengths differ from frame to frame, so a sequence gets ONE virtual
square pinhole camera K = [[f,0,S/2],[0,f,S/2],[0,0,1]] (a pure intrinsics change: rays, poses and z are
unchanged). Its view half-extent a_v = (S/2)/f is the value that keeps the most frames such that the
centred square view lies inside the frame and the frame is enlarged by at most --max_zoom against its
plain centre crop (zoom_k = a_crop_k / a_v); the other frames are dropped. S = min(--res_max, 2 a_v
median f_k) (no upsampling of the median frame). RGB: INTER_AREA pre-scaling + bilinear remap
(warp_rgb); depth: nearest sampling (warp_depth).

Output per sequence <out>/co3d-<cat>-<seq>/: frame.XXXX.jpg (quality 95), frame.XXXX.z.npy (planar z in
CO3D scene units, float16, NaN invalid), cams.json {scene, K (shared), source, frames {fid: R_cw, t_cw,
valid_frac, rgb_mean, rgb_std, z_med, src_frame_number, zoom}}. NOTE: CO3D depth masks cover the object
only (median valid fraction ~0.11), so the min_valid of gen_twins has to be set accordingly.
<out>/scenes.txt lists the sequences, <out>/build_log.json the selection, per-sequence statistics and the
check: frame-0 (and middle-frame) depth reprojected into frames +1, +4, +16 with the GT poses (fraction of
compared pixels within 5% of that frame's depth, share occluded / in front).
"""
import argparse, io, json, os, sys, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fetch_co3d_subset import SEEN_CATEGORIES, convert_pt3d_RT_to_opencv, fetch_annotations   # noqa: E402
from fetch_co3d_train_replay import MIN_TRAIN_FRAMES, ndc_isotropic_to_K, warp_rgb, warp_depth, load_depth, rot_deg  # noqa: E402

N_REF_OFFSETS = (1, 4, 16)


# ----------------------------------------------------------------------------- geometry

def shared_K(Ks, sizes, max_zoom=1.25, res_max=720, margin=0.5):
    """One virtual square camera for a sequence: (K_v, S, keep, zoom) or None.
    a_in_k: half-extent (tan) of the largest centred square view inside frame k; a_crop_k: that of its plain
    centre crop of the short side. View half-extent a_v is the candidate (some a_in_k) keeping most frames
    (a_in_k >= a_v and a_crop_k <= max_zoom a_v); ties keep the larger (wider) a_v."""
    a_in = np.array([min((K[0, 2] - margin) / K[0, 0], (W - K[0, 2] - margin) / K[0, 0],
                         (K[1, 2] - margin) / K[1, 1], (H - K[1, 2] - margin) / K[1, 1]) for K, (W, H) in zip(Ks, sizes)])
    a_crop = np.array([(min(W, H) / 2.0) / K[0, 0] for K, (W, H) in zip(Ks, sizes)])
    best = None
    for a_v in sorted(set(a_in[a_in > 0].tolist()), reverse=True):
        keep = (a_in >= a_v - 1e-12) & (a_crop <= max_zoom * a_v)
        if best is None or keep.sum() > best[1].sum():
            best = (a_v, keep)
    if best is None or not best[1].any():
        return None
    a_v, keep = best
    fx = float(np.median([K[0, 0] for K, k in zip(Ks, keep) if k]))
    S = int(min(res_max, 2 * a_v * fx)) // 2 * 2
    f = (S / 2.0) / a_v
    return np.array([[f, 0, S / 2.0], [0, f, S / 2.0], [0, 0, 1.0]]), S, keep, a_crop / a_v


def frame_geometry(f):
    """(K_px, (W, H), R_cw, t_cw) of a CO3D frame annotation."""
    H, W = f["image"]["size"]
    assert f["viewpoint"]["intrinsics_format"] == "ndc_isotropic"
    K = ndc_isotropic_to_K(f["viewpoint"]["focal_length"], f["viewpoint"]["principal_point"], W, H)
    E = convert_pt3d_RT_to_opencv(f["viewpoint"]["R"], f["viewpoint"]["T"])
    return K, (W, H), E[:, :3], E[:, 3]


def category_all(raw_anno, cat):
    """fetch_co3d_train_replay.category_frames, and in addition every frame of each eligible sequence:
    (train-list frames {seq: [frame annotation]}, all frames {seq: [frame annotation]}), both in frame_number order."""
    import gzip
    sl = json.load(open(os.path.join(raw_anno, cat, "set_lists", "set_lists_fewview_dev.json")))
    sa = json.loads(gzip.open(os.path.join(raw_anno, cat, "sequence_annotations.jgz")).read())
    fa = json.loads(gzip.open(os.path.join(raw_anno, cat, "frame_annotations.jgz")).read())
    held = {s for k in sl if k != "train" for s, _, _ in sl[k]}
    good = {x["sequence_name"] for x in sa if x["viewpoint_quality_score"] > 0.5}
    train = {}
    for s, fn, fp in sl["train"]:
        train.setdefault(s, []).append(fn)
    eligible = {s for s, fns in train.items() if s in good and s not in held and len(fns) >= MIN_TRAIN_FRAMES}
    by = {}
    for f in fa:
        if f["sequence_name"] in eligible:
            by.setdefault(f["sequence_name"], {})[f["frame_number"]] = f
    return ({s: [by[s][fn] for fn in sorted(train[s])] for s in eligible},
            {s: [by[s][fn] for fn in sorted(by[s]) if f_has_depth(by[s][fn])] for s in eligible})


def f_has_depth(f):
    return bool(f.get("depth") and f["depth"].get("path") and f["depth"].get("mask_path"))


# ----------------------------------------------------------------------------- one sequence

def convert_sequence(frames, read, out_dir, name, source, max_zoom=1.25, res_max=720, max_frames=210):
    """frames: CO3D frame annotations of one sequence (sorted); read(path) -> bytes. Writes the layout
    into out_dir; returns the per-sequence summary (or {'skipped': reason})."""
    import cv2
    from PIL import Image
    step = 2 if len(frames) > max_frames else 1
    fr = frames[::step]
    geo = [frame_geometry(f) for f in fr]
    sk = shared_K([g[0] for g in geo], [g[1] for g in geo], max_zoom, res_max)
    if sk is None:
        return {"scene": name, "skipped": "no shared view"}
    Kv, S, keep, zoom = sk
    os.makedirs(out_dir, exist_ok=True)
    cams, nbytes = {}, 0
    for k, f in enumerate(fr):
        if not keep[k]:
            continue
        K, (W, H), R_cw, t_cw = geo[k]
        bi, bd, bm = read(f["image"]["path"]), read(f["depth"]["path"]), read(f["depth"]["mask_path"])
        nbytes += len(bi) + len(bd) + len(bm)
        rgb = np.array(Image.open(io.BytesIO(bi)).convert("RGB"))
        assert rgb.shape[:2] == (H, W), (f["image"]["path"], rgb.shape, (H, W))
        d = load_depth(bd, bm, f["depth"]["scale_adjustment"])
        assert d.shape == (H, W), (d.shape, (H, W))
        im = cv2.cvtColor(warp_rgb(rgb, K, Kv, S), cv2.COLOR_RGB2BGR)
        z = warp_depth(d, K, Kv, S)
        z = np.where(z > 0, z, np.nan).astype(np.float16)
        fid = len(cams)
        cv2.imwrite(os.path.join(out_dir, f"frame.{fid:04d}.jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 95])
        np.save(os.path.join(out_dir, f"frame.{fid:04d}.z.npy"), z)
        fin = np.isfinite(z)
        cams[fid] = {"R_cw": R_cw.tolist(), "t_cw": t_cw.tolist(), "valid_frac": float(fin.mean()),
                     "rgb_mean": float(im.mean()), "rgb_std": float(im.std()),
                     "z_med": float(np.median(z[fin].astype(np.float32))) if fin.any() else 0.0,
                     "src_frame_number": int(f["frame_number"]), "zoom": float(zoom[k])}
    json.dump({"scene": name, "K": Kv.tolist(), "res": S, "source": source, "frames": cams}, open(os.path.join(out_dir, "cams.json"), "w"))
    vf = np.array([c["valid_frac"] for c in cams.values()])
    return {"scene": name, "n_frames": len(frames), "step": step, "n_kept": len(cams), "n_dropped_zoom_or_view": int((~keep).sum()),
            "res": S, "f_px": float(Kv[0, 0]), "zoom_max_kept": float(zoom[keep].max()), "valid_frac_q10_q50_q90": [float(np.quantile(vf, q)) for q in (0.1, 0.5, 0.9)],
            "z_med_median": float(np.median([c["z_med"] for c in cams.values()])), "bytes": nbytes}


# ----------------------------------------------------------------------------- check

def reproject_stats(d, i, offsets=N_REF_OFFSETS, tol=0.05):
    """Frame i's depth (stored layout) unprojected, moved with the GT poses into the frames i+offset and
    compared with their depth: fraction within tol, occluded (projected z > (1+tol) z_GT), in front."""
    c = json.load(open(os.path.join(d, "cams.json")))
    K = np.asarray(c["K"])
    ids = sorted(int(k) for k in c["frames"])
    z = lambda k: np.load(os.path.join(d, f"frame.{k:04d}.z.npy")).astype(np.float32)
    zi = z(ids[i])
    vv, uu = np.nonzero(np.isfinite(zi) & (zi > 0))
    out = []
    if len(vv) == 0:
        return out
    zz = zi[vv, uu]
    Xc = np.stack([(uu + 0.5 - K[0, 2]) / K[0, 0] * zz, (vv + 0.5 - K[1, 2]) / K[1, 1] * zz, zz], 1)
    Ri, ti = np.asarray(c["frames"][str(ids[i])]["R_cw"]), np.asarray(c["frames"][str(ids[i])]["t_cw"])
    Xw = (Xc - ti) @ Ri
    zmed = c["frames"][str(ids[i])]["z_med"]
    for o in offsets:
        if i + o >= len(ids):
            continue
        j = ids[i + o]
        Rj, tj = np.asarray(c["frames"][str(j)]["R_cw"]), np.asarray(c["frames"][str(j)]["t_cw"])
        X = Xw @ Rj.T + tj
        u = K[0, 0] * X[:, 0] / X[:, 2] + K[0, 2]
        v = K[1, 1] * X[:, 1] / X[:, 2] + K[1, 2]
        iu, iv = np.floor(u).astype(int), np.floor(v).astype(int)
        S = zi.shape[0]
        inb = (X[:, 2] > 0) & (iu >= 0) & (iu < S) & (iv >= 0) & (iv < S)
        zj = z(j)[iv[inb], iu[inb]]
        ok = np.isfinite(zj) & (zj > 0)
        r = X[inb, 2][ok] / zj[ok]
        row = {"ref": ids[i], "dst": j, "n_compared": int(ok.sum()),
               "baseline_rel": float(np.linalg.norm(-Rj.T @ tj + Ri.T @ ti) / zmed), "rot_deg": rot_deg(Rj @ Ri.T)}
        if ok.any():
            row.update(frac_within_5pct=float(np.mean(np.abs(r - 1) < tol)), frac_occluded=float(np.mean(r > 1 + tol)),
                       frac_in_front=float(np.mean(r < 1 - tol)))
        out.append(row)
    return out


def check_sequence(d):
    n = len(json.load(open(os.path.join(d, "cams.json")))["frames"])
    return reproject_stats(d, 0) + (reproject_stats(d, n // 2) if n > 2 else [])


# ----------------------------------------------------------------------------- per category

def process_category(cat, ci, urls, a, excl):
    """Select, fetch and convert the sequences of one category. Returns (cat, rows, missing, n_candidates)."""
    from remotezip import RemoteZip
    from make_co3d_val import heldout_entries
    raw_anno = os.path.join(a.anno, "raw_anno")
    seqs, full = category_all(raw_anno, cat)
    forb = {s for v in heldout_entries(raw_anno, cat).values() for s, _ in v} | excl.get(cat, set())
    cand_all = sorted(s for s in seqs if s not in forb)
    cand = [s for s in cand_all if min(seqs[s][0]["image"]["size"]) >= a.min_src]          # sharp enough for the 518 px twin crop
    rng = np.random.default_rng([a.seed, ci, 11])
    pick = [cand[k] for k in sorted(rng.choice(len(cand), min(a.n_per_cat, len(cand)), replace=False))]
    assert not (set(pick) & forb)
    need = {s: (full if a.frames == "all" else seqs)[s] for s in pick}
    n_list = {s: len(seqs[s]) for s in pick}
    del seqs, full
    rows, done = [], set()
    for s in list(need):                                              # resume: finished sequences
        d = os.path.join(a.out, f"co3d-{cat}-{s}")
        if os.path.exists(os.path.join(d, "build_row.json")):
            rows.append(dict(json.load(open(os.path.join(d, "build_row.json"))), resumed=True)); done.add(s)
    for u in urls:
        if not set(need) - done:
            break
        for attempt in range(5):
            try:
                with RemoteZip(u) as z:
                    names = set(z.namelist())
                    for s, fr in need.items():
                        if s in done or fr[0]["image"]["path"] not in names:
                            continue
                        t0 = time.time()
                        name = f"co3d-{cat}-{s}"
                        d = os.path.join(a.out, name)
                        row = convert_sequence(fr, z.read, d, name, u, a.max_zoom, a.res_max, a.max_frames)
                        row.update(category=cat, sequence=s, src_zip=os.path.basename(u), seconds=time.time() - t0, n_trainlist_frames=n_list[s])
                        if "skipped" not in row:
                            row["check"] = check_sequence(d)
                            json.dump(row, open(os.path.join(d, "build_row.json"), "w"))
                        rows.append(row); done.add(s)
                        print(f"  {name} kept {row.get('n_kept')}/{len(fr)} S={row.get('res')} {row['seconds']:.0f}s", flush=True)
                break
            except Exception as e:
                print(f"  {cat} {u} attempt {attempt}: {type(e).__name__}: {e}", flush=True)
                time.sleep(10 * (attempt + 1))
    return cat, rows, sorted(set(need) - done), [len(cand_all), len(cand)]


def load_exclusions(a):
    ex = {}
    for lst in (os.path.join(a.replay, "list.txt"),):
        for l in open(lst):
            if l.strip():
                m = json.load(open(os.path.join(l.strip(), "meta.json")))
                ex.setdefault(m["category"], set()).add(m["sequence"])
    dd = os.path.join(a.replay, "_dropped")
    for n in (os.listdir(dd) if os.path.isdir(dd) else []):
        m = json.load(open(os.path.join(dd, n, "meta.json")))
        ex.setdefault(m["category"], set()).add(m["sequence"])
    for l in open(os.path.join(a.val, "val_sequences.txt")):
        if l.strip():
            c, s = l.strip().split("/", 1)
            ex.setdefault(c, set()).add(s)
    for r in json.load(open(os.path.join(a.anno, "subset.json")))["rows"]:
        ex.setdefault(r["category"], set()).add(r["seq"])
    return ex


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="data/co3d_traj")
    ap.add_argument("--anno", required=True, help="data/co3d_subset (raw_anno/, subset.json, links.json)")
    ap.add_argument("--replay", required=True, help="stimuli/replay_co3d (list.txt, _dropped/)")
    ap.add_argument("--val", required=True, help="data/co3d_val (val_sequences.txt)")
    ap.add_argument("--n_per_cat", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--categories", default=",".join(SEEN_CATEGORIES))
    ap.add_argument("--max_zoom", type=float, default=1.25)
    ap.add_argument("--min_src", type=int, default=700, help="candidates need a short image side >= this many px (the 518 px twin crop spans ~0.7 S)")
    ap.add_argument("--frames", choices=["all", "train"], default="all", help="all frames of each train sequence, or only its fewview_dev train-list frames")
    ap.add_argument("--max_frames", type=int, default=210, help="thin to every 2nd frame above this many frames")
    ap.add_argument("--res_max", type=int, default=720)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    t0 = time.time()
    os.makedirs(a.out, exist_ok=True)
    links = json.load(open(os.path.join(a.anno, "links.json")))["full"]
    cats = [c for c in a.categories.replace(":", ",").split(",") if c]
    for c in cats:
        if not os.path.exists(os.path.join(a.anno, "raw_anno", c, "frame_annotations.jgz")):
            fetch_annotations(c, links[c], a.anno)
    excl = load_exclusions(a)
    print(f"[excl] {sum(len(v) for v in excl.values())} sequences excluded (replay + dropped + val + eval subset) {time.time()-t0:.0f}s", flush=True)
    rows, missing, ncand = [], [], {}
    with ProcessPoolExecutor(a.workers) as ex:
        futs = [ex.submit(process_category, c, SEEN_CATEGORIES.index(c), links[c], a, excl) for c in cats]
        for fu in futs:
            c, r, m, n = fu.result()
            rows += r; missing += [(c, s) for s in m]; ncand[c] = n
            print(f"[cat] {c}: {len(r)} sequences, missing {len(m)}, candidates {n[0]} (short side >= {a.min_src}: {n[1]}) {time.time()-t0:.0f}s", flush=True)
    rows.sort(key=lambda r: r["scene"])
    good = [r for r in rows if "skipped" not in r]
    with open(os.path.join(a.out, "scenes.txt"), "w") as f:
        f.write("".join(r["scene"] + "\n" for r in good))
    chk = [c for r in good for c in r.get("check", []) if "frac_within_5pct" in c]
    qs = lambda v: [float(np.quantile(v, q)) for q in (0, 0.1, 0.5, 0.9, 1)] if len(v) else None
    summ = {"n_sequences": len(good), "n_skipped": len(rows) - len(good), "missing": missing, "n_frames_kept": int(sum(r["n_kept"] for r in good)),
            "n_frames_in_sequences": int(sum(r["n_frames"] for r in good)), "n_trainlist_frames": int(sum(r["n_trainlist_frames"] for r in good)), "frames": a.frames, "bytes_downloaded": int(sum(r.get("bytes", 0) for r in good)),
            "per_category": {c: sum(r["category"] == c for r in good) for c in cats}, "candidates_per_category_all_and_min_src": ncand, "min_src": a.min_src,
            "n_excluded": sum(len(v) for v in excl.values()), "seed": a.seed, "n_per_cat": a.n_per_cat, "max_zoom": a.max_zoom,
            "res": sorted({r["res"] for r in good}), "valid_frac_median_of_median": float(np.median([r["valid_frac_q10_q50_q90"][1] for r in good])) if good else None,
            "reproj_within_5pct_q0_q10_q50_q90_q100": qs([c["frac_within_5pct"] for c in chk]),
            "reproj_n_checks": len(chk), "runtime_s": time.time() - t0}
    json.dump({"summary": summ, "rows": rows}, open(os.path.join(a.out, "build_log.json"), "w"), indent=1)
    print(json.dumps(summ, indent=1), flush=True)
    sys.exit(1 if missing else 0)


if __name__ == "__main__":
    main()
