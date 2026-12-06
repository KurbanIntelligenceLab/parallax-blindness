"""D11: consecutive 4-frame windows that slide along real videos, for the decision-stability (flicker) test of the frozen rule.

No method code; the rule runs unchanged on these windows afterwards (run_models.py -> refine_ba.py, decision read by d11_eval.py).
Layout (fixed before any decision on these windows is computed; ops/LOG.md [D11][PRE-SPEC]):
  phone   the author's 33 clips (twin4_1029: 16 real rooms, 17 monitor screens; sweeps and hand rotations), every decoded frame.
          The earlier layout (frames 0, (n-1)/3, 2(n-1)/3, n-1) spans the whole clip, so it cannot slide; the closest sliding layout
          keeps 4 equally spaced frames with gap g = round((n-1)/4) (span 3/4 of the clip, so s is ~0.75 of the clip's) and moves the
          start by 1 frame (1/30 s): starts 0 .. n-1-3g. Frames are decoded and cropped as ingest_captures.py does (ffmpeg, display
          orientation; centre square crop, area resize to 518) and the windows are symlinks to these crops.
  spp     ScanNet++ iPhone recordings of E2 (adapter output, 6 frames per second). One frame gap g for all recordings: among g = 1..8
          (frames), the one whose pooled median planned s (|C_f+3g - C_f| / z_med of frame f from cams.json, GT poses only) is closest
          to 0.08 in log scale. 16 recordings drawn with seed 0 from the 44 that passed E2; per recording one segment of 120
          consecutive starts (stride 1 frame = 1/6 s, start drawn with a seed from the recording name). Each window is an E2 twin pair:
          the scene twin = the 4 real frames, the print twin = frame 0 of the window on the plane z = z_med warped to the other 3
          cameras (gen_twins.make_traj_pair with the frames given instead of picked by target baseline; warp_ss 2, real depth,
          noise 2/255 with a seed from the window tag), then the locked h2 sigma2 processing (eval_renoise) = the primary copy of E2.
          Windows whose frames are not all 'good' (gen_twins.good_frames, min_valid 0.4), turn more than 20 deg, or leave less than
          80 % print coverage cannot be built as twins (E2 limits) and are skipped; they break adjacency. NOTE: each print window is
          its own print (of its own frame 0), not one physical print followed along the path; the phone screens are the real
          fixed-print case.

  python d11_windows.py phone_frames  --captures DIR --clips clips.json --out DIR          (local: ffmpeg)
  python d11_windows.py phone_windows --frames_root DIR --clips clips.json --out DIR       (cluster: symlinks + windows.json)
  python d11_windows.py spp_plan  --traj_root DIR --scenes scenes_pass.txt --out plan.json
  python d11_windows.py spp_build --plan plan.json --out DIR --workers N [--shard k/n]
  python d11_windows.py spp_test  --e2_root E2/stimuli/f1_e2/traj --traj_root DIR --n 6     (unit test: rebuilds stored E2 twins)
"""
import argparse, glob, json, os, shutil, subprocess, sys, tempfile, zlib
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

TARGET_S, G_CAND, N_REC, W_SEG, SEED = 0.08, range(1, 9), 16, 120, 0
MAX_ROT, MIN_COVER, MIN_VALID = 20.0, 0.8, 0.4
SPLIT_CSV = "<project_root>/data/meta/metadata_images_split_scene_v1.csv"


# ----------------------------------------------------------------------------- phone clips

def phone_gap(n):
    return int(round((n - 1) / 4))


def phone_starts(n):
    g = phone_gap(n)
    return g, list(range(0, n - 3 * g))


def cmd_phone_frames(a):
    import cv2
    import ingest_captures as I
    clips = json.load(open(a.clips))
    for c in clips:
        od = os.path.join(a.out, "frames", c["clip"])
        if os.path.exists(os.path.join(od, "info.json")):
            continue
        video = os.path.join(a.captures, c["video"])
        info = I.probe(video)
        assert info["n"] == c["n_frames"], (c["clip"], info["n"], c["n_frames"])
        with tempfile.TemporaryDirectory(dir=a.tmp) as td:
            for sync in (["-fps_mode", "passthrough"], ["-vsync", "0"]):
                r = subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", video, *sync, os.path.join(td, "f%05d.png")], capture_output=True, text=True)
                if r.returncode == 0:
                    break
            files = sorted(glob.glob(os.path.join(td, "f*.png")))
            assert r.returncode == 0 and len(files) == info["n"], (c["clip"], len(files), info["n"], r.stderr[-200:])
            os.makedirs(od, exist_ok=True)
            for i, f in enumerate(files):
                sq, box = I.square_crop(cv2.imread(f, cv2.IMREAD_COLOR))
                cv2.imwrite(os.path.join(od, f"f{i:04d}.png"), sq)
                os.remove(f)
        json.dump({**info, "box": list(box)}, open(os.path.join(od, "info.json"), "w"))
        print(f"[phone_frames] {c['clip']}: {info['n']} frames", flush=True)


def cmd_phone_windows(a):
    clips = json.load(open(a.clips))
    W = []
    for c in clips:
        n = c["n_frames"]
        g, starts = phone_starts(n)
        fr = os.path.join(a.frames_root, "frames", c["clip"])
        assert len(glob.glob(os.path.join(fr, "f*.png"))) == n, c["clip"]
        for st in starts:
            win = f"{c['clip']}__w{st:03d}"
            d = os.path.join(a.out, "win", win)
            os.makedirs(d, exist_ok=True)
            idx = [st + k * g for k in range(4)]
            for k, i in enumerate(idx):
                p = os.path.join(d, f"{k:02d}.png")
                if not os.path.lexists(p):
                    os.symlink(os.path.join(fr, f"f{i:04d}.png"), p)
            W.append({"win": win, "sd": d, "seq": c["clip"], "start": st, "gap": g, "frames": idx, "label": int(c["truth"] == "flat"),
                      "kind": c["kind"], "loc": c["scene"].replace("monitor", ""), "s_clip": c["s"], "s_win": c["s"] * 3 * g / (n - 1),
                      "n_frames_clip": n})
    json.dump({"layout": "phone: gap round((n-1)/4), stride 1 frame", "windows": W}, open(os.path.join(a.out, "windows.json"), "w"), indent=0)
    open(os.path.join(a.out, "list.txt"), "w").write("\n".join(w["sd"] for w in W) + "\n")
    print(f"[phone_windows] {len(W)} windows from {len(clips)} clips", flush=True)


# ----------------------------------------------------------------------------- ScanNet++ (E2 twins on a sliding layout)

def centres(cams):
    return {int(k): -np.asarray(v["R_cw"]).T @ np.asarray(v["t_cw"]) for k, v in cams["frames"].items()}


def cmd_spp_plan(a):
    import gen_twins as G
    names = sorted(l.strip() for l in open(a.scenes) if l.strip())
    rng = np.random.default_rng(SEED)
    pick = sorted(rng.choice(names, N_REC, replace=False).tolist())
    excluded = G.load_excluded(a.split_csv) if os.path.exists(a.split_csv) else set()
    per = {}
    for nm in pick:
        sd = os.path.join(a.traj_root, nm)
        cams, good = G.good_frames(sd, excluded, min_valid=MIN_VALID)
        C = centres(cams)
        zm = {int(k): v["z_med"] for k, v in cams["frames"].items()}
        per[nm] = (cams, good, C, zm)
    med = {}
    for g in G_CAND:
        ss = []
        for nm, (cams, good, C, zm) in per.items():
            for f in sorted(good):
                if all((f + k * g) in good for k in range(4)):
                    ss.append(np.linalg.norm(C[f + 3 * g] - C[f]) / zm[f])
        med[g] = float(np.median(ss))
    g = min(G_CAND, key=lambda x: abs(np.log(med[x] / TARGET_S)))
    segs = []
    for nm, (cams, good, C, zm) in per.items():
        fr = sorted(int(k) for k in cams["frames"])
        lo, hi = fr[0], fr[-1] - 3 * g - (W_SEG - 1)
        r2 = np.random.default_rng(zlib.crc32(("d11" + nm).encode()))
        st = int(r2.integers(lo, hi + 1))
        segs.append({"rec": nm, "start": st, "starts": list(range(st, st + W_SEG)), "n_frames_rec": len(fr), "n_good": len(good)})
    plan = {"traj_root": a.traj_root, "gap": g, "median_s_by_gap": med, "target_s": TARGET_S, "recordings": pick, "segments": segs,
            "W": W_SEG, "seed": SEED, "max_rot": MAX_ROT, "min_cover": MIN_COVER, "min_valid": MIN_VALID, "split_csv": a.split_csv}
    json.dump(plan, open(a.out, "w"), indent=1)
    print(f"[spp_plan] gap {g} frames (median planned s by gap {json.dumps({k: round(v, 4) for k, v in med.items()})}); "
          f"{len(segs)} recordings x {W_SEG} starts", flush=True)


def make_window_pair(scene_dir, cams, good, frames, K0, seed, noise=2 / 255, real_depth=True):
    """gen_twins.make_traj_pair (s > 0 branch, real depth) with the 4 frames given. Returns (out, meta) or (None, reason)."""
    import gen_twins as G
    i = frames[0]
    if any(j not in good for j in frames):
        return None, "not_good"
    rgb_i, z_i, raw_i = G.load_src(scene_dir, i, with_raw=True)
    h0, w0 = z_i.shape
    Kr = G.crop_K(K0, h0, w0)
    _, zc, vc = G.scene_view(rgb_i, z_i, K0, Kr)
    if real_depth:
        zr = G.scene_view(rgb_i, raw_i, K0, Kr)[1]
        z_med = float(np.median(zr[zr > 0]))
    else:
        z_med = float(np.median(zc[vc]))
    views = [(i, np.eye(3), np.zeros(3))]
    for j in frames[1:]:
        R, t = G.rel(cams["frames"][str(j)], cams["frames"][str(i)])
        if G.rot_deg(R) > MAX_ROT:
            return None, "rot"
        if G.warp_view(rgb_i, z_i, K0, Kr, R, t, z_med)[2].mean() < MIN_COVER:
            return None, "cover"
        views.append((j, R, t))
    out = {"scene": ([], []), "print": ([], [])}
    noise_rng = np.random.default_rng(seed + 99991)
    covers = []
    for k, (j, R, t) in enumerate(views):                     # identical to make_traj_pair from here on
        p_img, p_dep, p_ok = G.warp_view(rgb_i, z_i, K0, Kr, R, t, z_med)
        if j == i:
            s_img, s_dep, s_ok = G.warp_view(rgb_i, z_i, K0, Kr, R, t, None)
            if real_depth:
                s_dep = G.warp_view(rgb_i, raw_i, K0, Kr, R, t, None)[1]
        else:
            rgb_j, z_j, raw_j = G.load_src(scene_dir, j, with_raw=True)
            s_img, s_dep, s_ok = G.scene_view(rgb_j, z_j, K0, Kr)
            if real_depth:
                s_dep = G.scene_view(rgb_j, raw_j, K0, Kr)[1]
        m = p_ok & s_ok
        covers.append(float(m.mean()))
        nz = noise_rng.normal(0, noise, (G.RES, G.RES, 3)).astype(np.float32)
        for cls, img, dep in [("scene", s_img, s_dep), ("print", p_img, p_dep)]:
            img = np.where(m[..., None], img, 0.5)
            out[cls][0].append(np.clip(np.round((img + nz) * 255), 0, 255).astype(np.uint8))
            out[cls][1].append(np.where(m, dep, 0).astype(np.float16))
    C_last = -views[-1][1].T @ views[-1][2]
    s_ach = float(np.linalg.norm(C_last) / z_med)
    meta = {"family": "twin_traj_d11", "s": s_ach, "s_achieved": s_ach, "z_med": z_med, "rot_total_deg": None, "K": Kr.tolist(),
            "n_frames": 4, "src_scene": os.path.basename(scene_dir.rstrip("/")), "src_frames": [int(v[0]) for v in views],
            "rot_deg": [G.rot_deg(v[1]) for v in views], "cams": [{"R_cw": v[1].tolist(), "t_cw": v[2].tolist()} for v in views],
            "noise": noise, "seed": seed, "cover": covers}
    return out, meta


_CACHE = {}


def _build_one(args):
    import gen_twins as G
    from eval_renoise import do as renoise
    traj_root, rec, f, g, out_root = args
    tag = f"{rec}_w{f:04d}_g{g}"
    raw_root, rn_root = os.path.join(out_root, "raw"), os.path.join(out_root, "rn")
    row = {"rec": rec, "start": f, "gap": g, "tag": tag}
    if os.path.exists(os.path.join(rn_root, "print", tag, "meta.json")):
        m = json.load(open(os.path.join(raw_root, "print", tag, "meta.json")))
        return {**row, "ok": True, "s": m["s_achieved"], "scene_dir": os.path.join(rn_root, "scene", tag), "print_dir": os.path.join(rn_root, "print", tag)}
    sd = os.path.join(traj_root, rec)
    if rec not in _CACHE:
        G.WARP_SS = 2
        excluded = G.load_excluded(SPLIT_CSV) if os.path.exists(SPLIT_CSV) else set()
        _CACHE[rec] = G.good_frames(sd, excluded, min_valid=MIN_VALID)
    cams, good = _CACHE[rec]
    seed = zlib.crc32(("d11/" + tag).encode()) & ((1 << 30) - 1)
    r = make_window_pair(sd, cams, good, [f + k * g for k in range(4)], np.asarray(cams["K"]), seed)
    if r[0] is None:
        return {**row, "ok": False, "reason": r[1]}
    o, m = r
    pr = G.save_pair(o, m, raw_root, tag)
    dirs = {}
    for cls in ("scene", "print"):
        dirs[cls] = renoise((pr[f"{cls}_dir"], raw_root, rn_root, 2.0, 2.0))
    return {**row, "ok": True, "s": m["s_achieved"], "scene_dir": dirs["scene"], "print_dir": dirs["print"],
            "rot_max": max(m["rot_deg"]), "cover_min": min(m["cover"])}


def cmd_spp_build(a):
    from multiprocessing import Pool
    plan = json.load(open(a.plan))
    jobs = [(plan["traj_root"], s["rec"], f, plan["gap"], a.out) for s in plan["segments"] for f in s["starts"]]
    k, n = map(int, a.shard.split("/"))
    jobs = jobs[k::n]
    # group by recording so each worker's good-frame cache is reused
    jobs.sort(key=lambda j: (j[1], j[2]))
    with Pool(a.workers) as p:
        rows = p.map(_build_one, jobs, chunksize=4)
    os.makedirs(a.out, exist_ok=True)
    json.dump(rows, open(os.path.join(a.out, f"build_{k}of{n}.json"), "w"), indent=0)
    ok = [r for r in rows if r["ok"]]
    print(f"[spp_build] shard {k}/{n}: {len(ok)} / {len(rows)} windows built; skipped "
          f"{json.dumps({x: sum(r.get('reason') == x for r in rows) for x in ('not_good', 'rot', 'cover')})}", flush=True)


def cmd_spp_lists(a):
    rows = [r for f in sorted(glob.glob(os.path.join(a.out, "build_*of*.json"))) for r in json.load(open(f))]
    plan = json.load(open(a.plan))
    W = []
    for r in sorted(rows, key=lambda r: (r["rec"], r["start"])):
        for cls in ("scene", "print"):
            W.append({"win": f"{r['tag']}_{cls}", "seq": f"{r['rec']}|{cls}", "rec": r["rec"], "start": r["start"], "gap": r["gap"],
                      "label": int(cls == "print"), "ok": r["ok"], "reason": r.get("reason"), "s_win": r.get("s"),
                      "sd": r.get(f"{cls}_dir")})
    json.dump({"layout": f"spp: gap {plan['gap']} frames (1/6 s each), stride 1 frame", "plan": a.plan, "windows": W},
              open(os.path.join(a.out, "windows.json"), "w"), indent=0)
    ok = [w["sd"] for w in W if w["ok"]]
    open(os.path.join(a.out, "list.txt"), "w").write("\n".join(ok) + "\n")
    print(f"[spp_lists] {len(rows)} windows, {len(ok)} sequences in list.txt", flush=True)


def cmd_spp_test(a):
    """Rebuild stored E2 twins (raw copy) from their own frames and seed; every PNG must be identical."""
    import cv2
    import gen_twins as G
    G.WARP_SS = 2
    metas = sorted(glob.glob(os.path.join(a.e2_root, "print", "s0.0[48]*", "*", "meta.json")))
    rng = np.random.default_rng(0)
    pick = [metas[i] for i in sorted(rng.choice(len(metas), a.n, replace=False))]
    excluded = G.load_excluded(SPLIT_CSV) if os.path.exists(SPLIT_CSV) else set()
    res = []
    for mf in pick:
        m = json.load(open(mf))
        sd = os.path.join(a.traj_root, m["src_scene"])
        cams, good = G.good_frames(sd, excluded, min_valid=MIN_VALID)
        o, mm = make_window_pair(sd, cams, good, m["src_frames"], np.asarray(cams["K"]), m["seed"])
        pd = os.path.dirname(mf); sdir = pd.replace(os.sep + "print" + os.sep, os.sep + "scene" + os.sep)
        same = []
        for cls, d in (("print", pd), ("scene", sdir)):
            for k in range(4):
                ref = cv2.cvtColor(cv2.imread(os.path.join(d, f"{k:02d}.png")), cv2.COLOR_BGR2RGB)
                same.append(bool(np.array_equal(ref, o[cls][0][k])))
            gt = np.load(os.path.join(d, "gt_depth.npz"))["depth"]
            same.append(bool(np.array_equal(gt, np.stack(o[cls][1]))))
        res.append({"pair": pd, "all_identical": all(same), "n_checks": len(same), "z_med": [m["z_med"], mm["z_med"]]})
        print(res[-1], flush=True)
    print(f"[spp_test] {sum(r['all_identical'] for r in res)} / {len(res)} E2 pairs rebuilt bit-identically", flush=True)
    json.dump(res, open(a.out, "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("phone_frames"); p.add_argument("--captures", required=True); p.add_argument("--clips", required=True)
    p.add_argument("--out", required=True); p.add_argument("--tmp", default=None)
    p = sp.add_parser("phone_windows"); p.add_argument("--frames_root", required=True); p.add_argument("--clips", required=True)
    p.add_argument("--out", required=True)
    p = sp.add_parser("spp_plan"); p.add_argument("--traj_root", required=True); p.add_argument("--scenes", required=True)
    p.add_argument("--out", required=True); p.add_argument("--split_csv", default=SPLIT_CSV)
    p = sp.add_parser("spp_build"); p.add_argument("--plan", required=True); p.add_argument("--out", required=True)
    p.add_argument("--workers", type=int, default=16); p.add_argument("--shard", default="0/1")
    p = sp.add_parser("spp_lists"); p.add_argument("--plan", required=True); p.add_argument("--out", required=True)
    p = sp.add_parser("spp_test"); p.add_argument("--e2_root", required=True); p.add_argument("--traj_root", required=True)
    p.add_argument("--n", type=int, default=6); p.add_argument("--out", required=True)
    a = ap.parse_args()
    {"phone_frames": cmd_phone_frames, "phone_windows": cmd_phone_windows, "spp_plan": cmd_spp_plan, "spp_build": cmd_spp_build,
     "spp_lists": cmd_spp_lists, "spp_test": cmd_spp_test}[a.cmd](a)


if __name__ == "__main__":
    main()
