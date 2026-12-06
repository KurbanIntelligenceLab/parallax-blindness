"""Phone-capture pipeline (A6 step 4): videos -> 4-frame sequences -> cluster run of base VGGT and the frozen RBA-select rule ->
one table with a row per clip. One command, no tuning (the rule is the one frozen on 23 Oct: gate AND LR0 > 5000 AND
LR0 >= LR-1 AND max region gain < 0.3 over regions with >= 100 points).

  python pilot/src/ingest_captures.py all --captures captures/ --wait      # extract + upload + run on Quartz + fetch the table
  python pilot/src/ingest_captures.py extract --captures captures/         # local part only (frames, crops, lists)
  python pilot/src/ingest_captures.py run --batch_dir captures/_ingest/<batch> --wait   # upload, sbatch, fetch
  python pilot/src/ingest_captures.py table --batch_dir $S/captures/<batch>             # (on the cluster, called by the sbatch)
  python pilot/src/ingest_captures.py dummy --src DIR --out DIR --prefix floor         # synthesise a test clip from real frames

Clip names (extension .mov / .mp4 / .m4v, case-insensitive), parsed from the right, the rest is the scene name:
  <scene>_d<cm>_b<cm>   lateral sweep at distance d with total baseline b:    s = b / d (as the twins: |C_last - C_0| / depth)
  <scene>_d<cm>_rot     rotation-only pivot (s = 0; the rule must keep the model)         (d optional)
  <scene>_d<cm>_hand    natural handheld hold (baseline unknown unless b is given)        (d optional)
Frames: 4, at t = 0, T/3, 2T/3, T (frame indices 0, round((n-1)/3), round(2(n-1)/3), n-1 of the n decoded frames; T is the time of
the last frame). Per clip two variants are written, both PNG: sq (centre square crop, resized to 518 x 518, area filter; the
protocol of every earlier run, the frozen rule's home) and ns (the whole frame, long side 518, other side a multiple of 14; refine_ba
works on the model's own depth grid; the rule was NOT validated on non-square frames: reported next to sq, not used for the decision).
No denoise / re-noise is applied (the locked h2 sigma2 processing removes a print-vs-scene shortcut cue of the twins; a real capture
has no print twin). Optional files in the captures folder:
  scenes.csv   columns scene,truth[,twin_of]   (truth: flat | flat_in_3d | 3d; twin_of: the 3D scene this print / screen copies, filmed from the
               same spot; copied into the table, used for the summary counts and the matched-twin table)
  masks.json   {"<scene>": [[x, y] x 4]}: planar region in frame 0, pixels of the video frame or fractions in [0, 1]; the relief is
               then also read inside the mask (flat object inside a 3D scene)
Table columns: s, base relief r (relative plane residual of the predicted inverse depth, central 80 % or the mask) and whether the
base calls it 3D (q = r / 0.02 > 0.5, the harness q with the GT relief of a flat surface floored at the near-planar threshold),
the RBA decision (FLATTEN / keep / abstain with the reason), gate, LR0, max region gain, parallax proxy (pure-rotation misfit, px).
Cluster: Quartz via `ssh -o BatchMode=yes quartz`; on "Permission denied" the author's master is down: stop and log in once.
"""
import argparse, csv, datetime, glob, json, os, re, shlex, subprocess, sys, tempfile, time

import numpy as np

REMOTE = "quartz"
REMOTE_S = "<scratch_root>"
HERE = os.path.dirname(os.path.abspath(__file__))
VIDEO_EXT = (".mov", ".mp4", ".m4v")
SYNC_FILES = ["ingest_captures.py", "a6_common.py", "run_models_ns.py"]
SSH = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=20"]
RES = 518


# ----------------------------------------------------------------------------- names, frames, crops

_TOK = re.compile(r"^([db])(\d+(?:\.\d+)?)$")


def parse_name(path):
    """'<scene>_d100_b8.mov' -> scene, d_cm, b_cm, s, kind. Tokens are popped from the right in any order."""
    stem = os.path.splitext(os.path.basename(path))[0]
    toks = stem.split("_")
    d = b = None
    kind = None
    while len(toks) > 1:
        t = toks[-1]; m = _TOK.match(t)
        if t in ("rot", "hand") and kind is None:
            kind = t
        elif m and m.group(1) == "d" and d is None:
            d = float(m.group(2))
        elif m and m.group(1) == "b" and b is None:
            b = float(m.group(2))
        else:
            break
        toks.pop()
    scene = "_".join(toks)
    if kind is None:
        kind = "sweep" if (d is not None and b is not None) else "unlabelled"
    s = 0.0 if kind == "rot" else (b / d if d and b is not None else None)
    return {"clip": re.sub(r"[^A-Za-z0-9_.-]", "-", stem), "scene": scene, "kind": kind, "d_cm": d, "b_cm": (0.0 if kind == "rot" else b), "s": s}


def pick_indices(n):
    """Frame indices of t = 0, T/3, 2T/3, T for a clip of n frames."""
    assert n >= 4, f"a clip needs at least 4 frames, got {n}"
    return [0, int(round((n - 1) / 3)), int(round(2 * (n - 1) / 3)), n - 1]


def ns_size(h, w, long_side=RES, patch=14):
    """Non-square copy: long side 518, the other side the nearest multiple of 14 (VGGT patch size), returned as (H, W)."""
    if w >= h:
        return max(patch, int(round(long_side * h / w / patch)) * patch), long_side
    return long_side, max(patch, int(round(long_side * w / h / patch)) * patch)


def square_crop(img, res=RES):
    import cv2
    h, w = img.shape[:2]
    s = min(h, w); y0, x0 = (h - s) // 2, (w - s) // 2
    return cv2.resize(img[y0:y0 + s, x0:x0 + s], (res, res), interpolation=cv2.INTER_AREA), (x0, y0, s)


def nonsquare(img):
    import cv2
    H, W = ns_size(*img.shape[:2])
    return cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)


def mask_from_corners(corners, hw_src, variant, crop_box, out_hw):
    """Boolean mask on the grid of a variant from 4 corners in frame-0 pixels (values <= 1.5 are taken as fractions)."""
    import cv2
    h, w = hw_src
    pts = np.asarray(corners, float)
    if pts.max() <= 1.5:
        pts = pts * np.array([w, h])
    if variant == "sq":
        x0, y0, s = crop_box
        pts = (pts - np.array([x0, y0])) * (RES / s)
    else:
        pts = pts * np.array([out_hw[1] / w, out_hw[0] / h])
    m = np.zeros(out_hw, np.uint8)
    cv2.fillPoly(m, [np.round(pts).astype(np.int32)], 1)
    return m.astype(bool)


def probe(video):
    """Number of decodable frames and frame rate (ffprobe; decodes once to count)."""
    r = subprocess.run(["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0", "-show_entries",
                        "stream=nb_read_frames,r_frame_rate,width,height", "-of", "json", video], capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(f"ffprobe failed on {video}: {r.stderr.strip()[:200]}")
    st = json.loads(r.stdout)["streams"][0]
    num, den = (st["r_frame_rate"].split("/") + ["1"])[:2]
    return {"n": int(st["nb_read_frames"]), "fps": float(num) / max(float(den), 1e-9), "w": int(st["width"]), "h": int(st["height"])}


def extract_frames(video):
    """The 4 frames of a clip (BGR uint8, display orientation: ffmpeg applies the rotation metadata) and their indices."""
    import cv2
    info = probe(video)
    idx = pick_indices(info["n"])
    expr = "+".join(f"eq(n\\,{i})" for i in idx)
    with tempfile.TemporaryDirectory() as td:
        for sync in (["-fps_mode", "passthrough"], ["-vsync", "0"]):
            r = subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", video, "-vf", f"select='{expr}'", *sync, "-frames:v", "4",
                                os.path.join(td, "f%02d.png")], capture_output=True, text=True)
            if r.returncode == 0:
                break
        files = sorted(glob.glob(os.path.join(td, "f*.png")))
        if r.returncode or len(files) != 4:
            raise RuntimeError(f"ffmpeg returned {len(files)} frames for {video}: {r.stderr.strip()[:200]}")
        return [cv2.imread(f, cv2.IMREAD_COLOR) for f in files], idx, info


# ----------------------------------------------------------------------------- extract (local)

def load_side_files(cap_dir):
    truth, masks, twin = {}, {}, {}
    p = os.path.join(cap_dir, "scenes.csv")
    if os.path.exists(p):
        for r in csv.DictReader(open(p)):
            truth[r["scene"].strip()] = r["truth"].strip()
            if (r.get("twin_of") or "").strip():
                twin[r["scene"].strip()] = r["twin_of"].strip()
    p = os.path.join(cap_dir, "masks.json")
    if os.path.exists(p):
        masks = json.load(open(p))
    return truth, masks, twin


def cmd_extract(a):
    import cv2
    vids = sorted(f for f in os.listdir(a.captures) if f.lower().endswith(VIDEO_EXT) and not f.startswith("."))
    if not vids:
        sys.exit(f"no {VIDEO_EXT} files in {a.captures}")
    batch = a.batch or (os.path.basename(os.path.abspath(a.captures)) + "_" + datetime.datetime.now().strftime("%Y%m%d_%H%M"))
    out = a.out or os.path.join(a.captures, "_ingest", batch)
    os.makedirs(os.path.join(out, "lists"), exist_ok=True); os.makedirs(os.path.join(out, "qc"), exist_ok=True)
    truth, masks, twin = load_side_files(a.captures)
    remote_batch = f"{a.remote_root}/{batch}"
    clips, lists = [], {"sq": [], "ns": []}
    for v in vids:
        meta = parse_name(v)
        if meta["kind"] == "unlabelled":
            print(f"  WARNING {v}: no d/b/rot/hand label -> s unknown")
        frames, idx, info = extract_frames(os.path.join(a.captures, v))
        h, w = frames[0].shape[:2]
        sq = [square_crop(f) for f in frames]; box = sq[0][1]; sq = [x[0] for x in sq]
        ns = [nonsquare(f) for f in frames]
        meta.update(video=v, truth=truth.get(meta["scene"], ""), twin_of=twin.get(meta["scene"], ""), frame_idx=idx, n_frames=info["n"], fps=info["fps"], src_hw=[h, w],
                    sq_box=list(box), ns_hw=list(ns[0].shape[:2]), duration_s=(info["n"] - 1) / max(info["fps"], 1e-9),
                    has_mask=meta["scene"] in masks)
        for variant, imgs in (("sq", sq), ("ns", ns)):
            d = os.path.join(out, variant, meta["clip"])
            os.makedirs(d, exist_ok=True)
            for k, im in enumerate(imgs):
                cv2.imwrite(os.path.join(d, f"{k:02d}.png"), im)
            json.dump(meta, open(os.path.join(d, "meta.json"), "w"))
            if meta["has_mask"]:
                np.savez_compressed(os.path.join(d, "gt.npz"), mask=mask_from_corners(masks[meta["scene"]], (h, w), variant, box, imgs[0].shape[:2]))
            lists[variant].append(f"{remote_batch}/{variant}/{meta['clip']}")
        sheet = np.concatenate([cv2.resize(f, (320, int(round(320 * h / w)))) for f in frames], 1)
        cv2.imwrite(os.path.join(out, "qc", meta["clip"] + ".jpg"), sheet)
        clips.append(meta)
        print(f"  {v}: {info['n']} frames @ {info['fps']:.1f} fps {w}x{h} -> idx {idx}, s = {meta['s']}, kind {meta['kind']}")
    for variant, lst in lists.items():
        open(os.path.join(out, "lists", variant + ".txt"), "w").write("\n".join(lst) + "\n")
    json.dump(clips, open(os.path.join(out, "clips.json"), "w"), indent=1)
    json.dump({"batch": batch, "remote_batch": remote_batch, "captures": os.path.abspath(a.captures)}, open(os.path.join(out, "batch.json"), "w"))
    print(f"[extract] {len(clips)} clips -> {out}")
    return out


# ----------------------------------------------------------------------------- remote (upload, run, fetch)

def sh(cmd, check=True, **kw):
    r = subprocess.run(cmd, capture_output=True, text=True, **kw)
    if "Permission denied" in (r.stderr or ""):
        sys.exit("ssh: Permission denied -- the author's Quartz master connection is down; log in once by hand and rerun.")
    if check and r.returncode:
        sys.exit(f"command failed ({r.returncode}): {' '.join(map(str, cmd))[:200]}\n{(r.stderr or '')[-400:]}")
    return r


def sync_code(a):
    for f in SYNC_FILES:
        sh(["scp", "-o", "BatchMode=yes", os.path.join(HERE, f), f"{REMOTE}:{REMOTE_S}/code_src/{f}"])
    sh(["scp", "-o", "BatchMode=yes", os.path.join(HERE, "ingest_captures.sbatch"), f"{REMOTE}:{REMOTE_S}/ops/slurm/ingest_captures.sbatch"])
    print("[run] code and sbatch synced")


def cmd_run(a):
    bj = json.load(open(os.path.join(a.batch_dir, "batch.json")))
    batch, rb = bj["batch"], bj["remote_batch"]
    sync_code(a)
    sh(SSH + [REMOTE, f"mkdir -p {rb}"])
    items = ["sq", "ns", "lists", "clips.json", "qc"]
    sh(["rsync", "-a", "-e", " ".join(SSH)] + [os.path.join(a.batch_dir, x) for x in items] + [f"{REMOTE}:{rb}/"])
    print(f"[run] uploaded to {rb}")
    n_clips = len(json.load(open(os.path.join(a.batch_dir, "clips.json"))))
    # auto: up to 100 clips fit in 40 min (about 10 s of RBA per sequence and variant on 4 processes), so the job may start in
    # either h100 queue (Slurm takes the first that can run it; h100-debug allows one job per user across all sessions)
    part = a.partition if a.partition != "auto" else ("h100-single,h100-debug" if n_clips <= 100 else "h100-single")
    tl = "04:00:00" if part == "h100-single" else "00:40:00"
    r = sh(SSH + [REMOTE, f"cd {REMOTE_S} && sbatch --parsable --partition={part} --time={tl} --export=ALL,BATCH={batch},MODELS={a.models},P={a.procs} {REMOTE_S}/ops/slurm/ingest_captures.sbatch"])
    job = r.stdout.strip().split(";")[0]
    print(f"[run] sbatch job {job} ({part}; log {REMOTE_S}/logs/ingest_cap_{job}.out)")
    json.dump({**bj, "job": job}, open(os.path.join(a.batch_dir, "batch.json"), "w"))
    if a.wait:
        t0, bad = time.time(), 0
        while time.time() - t0 < a.timeout:
            r = sh(SSH + [REMOTE, f"squeue -h -j {job} -o %T"], check=False)
            bad = bad + 1 if r.returncode else 0                  # a failed ssh is not a finished job
            if bad >= 5 or (not r.returncode and not r.stdout.strip()):
                break
            time.sleep(20)
        acct = sh(SSH + [REMOTE, f"sacct -j {job} -X -n -P -o State,ExitCode"], check=False).stdout.strip()
        print(f"[run] job {job} finished: {acct}")
        cmd_fetch(argparse.Namespace(batch_dir=a.batch_dir))


def cmd_fetch(a):
    bj = json.load(open(os.path.join(a.batch_dir, "batch.json")))
    dst = os.path.join(a.batch_dir, "out"); os.makedirs(dst, exist_ok=True)
    for ext in ("md", "csv", "json"):
        sh(["rsync", "-a", "-e", " ".join(SSH), f"{REMOTE}:{bj['remote_batch']}/table.{ext}", dst + "/"], check=False)
    p = os.path.join(dst, "table.md")
    if os.path.exists(p):
        print(open(p).read())
    else:
        print(f"[fetch] no table yet; see the job log {REMOTE_S}/logs/ingest_cap_{bj.get('job', '<job>')}.out")


# ----------------------------------------------------------------------------- table (cluster side)

LABEL = {"switch": "DÜZLEŞTİR", "keep_lr": "koru (LR modeli reddetmiyor)", "keep_region": "koru (bir bölge kazancı >= 0.3)",
         "poor_fit": "çekimser: uyum kötü", "no_evidence": "çekimser: öteleme kanıtı yok", "single_frame": "yok", "missing": "çıktı yok"}


def _npz(root, model, sd):
    sys.path.insert(0, HERE)
    from a6_common import seq_key
    f = os.path.join(root, model, seq_key(sd) + ".npz")
    return dict(np.load(f, allow_pickle=True)) if os.path.exists(f) else None


def clip_result(batch_dir, c, model, variant):
    from a6_common import relief, rule_record, FLOOR
    sd = os.path.join(batch_dir, variant, c["clip"])
    root = os.path.join(batch_dir, "out", model, variant)
    zb = _npz(os.path.join(root, "base"), model, sd)
    if zb is None:
        return None
    pred = zb["depth_z"][0].astype(np.float64)
    res = {}
    gtp = os.path.join(sd, "gt.npz")
    mask = np.load(gtp)["mask"] if os.path.exists(gtp) else None
    r_c, _, _ = relief(pred)
    r_m = relief(pred, None, mask)[0] if mask is not None else float("nan")
    r_main = r_m if mask is not None else r_c
    rec = rule_record(_npz(os.path.join(root, "rba_raw"), model, sd))
    zf = _npz(os.path.join(root, "final"), model, sd)
    r_after = float("nan")
    if zf is not None:
        r_after = relief(zf["depth_z"][0].astype(np.float64), None, mask)[0]
    res.update(r_central=r_c, r_mask=r_m, r_base=r_main, q=r_main / FLOOR, called_3d=bool(r_main / FLOOR > 0.5), r_after=r_after,
               q_after=r_after / FLOOR, **{k: rec.get(k) for k in ("outcome", "switch", "gate", "lr0", "lrm", "rmax", "rot", "fit", "evid")})
    res["rba"] = LABEL[rec["outcome"]]
    return res


def cmd_table(a):
    sys.path.insert(0, HERE)
    clips = json.load(open(os.path.join(a.batch_dir, "clips.json")))
    models = a.models.split("+") if "+" in a.models else a.models.split(",")
    rows = []
    for c in clips:
        row = {k: c.get(k) for k in ("clip", "scene", "kind", "d_cm", "b_cm", "s", "truth", "twin_of", "has_mask")}
        for model in models:
            for variant in ("sq", "ns"):
                if variant == "ns" and model != "vggt":
                    continue
                r = clip_result(a.batch_dir, c, model, variant)
                if r is None:
                    continue
                suf = "" if (model == "vggt" and variant == "sq") else f"__{model}_{variant}"
                row.update({k + suf: v for k, v in r.items()})
        rows.append(row)
    rows.sort(key=lambda r: (r["scene"], {"sweep": 0, "unlabelled": 1, "hand": 2, "rot": 3}.get(r["kind"], 4), r["s"] if r["s"] is not None else 9))
    json.dump(rows, open(os.path.join(a.batch_dir, "table.json"), "w"), indent=1, default=float)
    cols = sorted({k for r in rows for k in r})
    with open(os.path.join(a.batch_dir, "table.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(rows)
    open(os.path.join(a.batch_dir, "table.md"), "w").write(markdown(rows, models))
    print(open(os.path.join(a.batch_dir, "table.md")).read())


def _f(x, nd=3):
    return "" if x is None or (isinstance(x, float) and x != x) else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))


def twin_rows(rows):
    """(print clip, 3D-scene clip) pairs: a scene whose scenes.csv row has twin_of = <3D scene>; per clip the partner of the same kind with the
    nearest s (rot / hand clips: any clip of that kind)."""
    out = []
    for r in rows:
        if not r.get("twin_of") or "r_base" not in r:
            continue
        cand = [x for x in rows if x["scene"] == r["twin_of"] and x["kind"] == r["kind"] and "r_base" in x]
        if cand:
            out.append((r, min(cand, key=lambda x: abs((x["s"] or 0) - (r["s"] or 0)))))
    return out


def markdown(rows, models):
    L = ["# Telefon çekimi tablosu (dondurulmuş RBA-select, taban VGGT; karar = 518 kare kırpma, ns = tüm kare, doğrulanmamış)", "",
         "s = b/d (dosya adından). Rölyef r = tahmin edilen ters derinliğin göreli düzlem artığı (orta %80, maske varsa maske içi); "
         "r / 0.02 > 0.5 ise taban \"3B\" diyor. RBA: DÜZLEŞTİR = kapı açık VE LR0 > 5000 VE LR0 >= LR-1 VE en büyük bölge kazancı < 0.3; "
         "koru = kapı açık ama test modelin rölyefini reddetmiyor; çekimser = öteleme kanıtı yok ya da uyum kötü. "
         "Paralaks px = en büyük saf-dönme artığı (kapının okuduğu öteleme kanıtı).", "",
         "| klip | tür | s | gerçek | taban r | taban diyor | RBA | kapı | LR0 | en büyük kazanç | paralaks px | RBA sonrası r | ns: taban r | ns: RBA |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        if "r_base" not in r:
            L.append(f"| {r['clip']} | {r['kind']} | {_f(r['s'], 3)} | {r.get('truth') or ''} | (çıktı yok) | | | | | | | | | |")
            continue
        L.append(f"| {r['clip']} | {r['kind']} | {_f(r['s'], 3)} | {r.get('truth') or ''} | {_f(r['r_base'], 4)} | {'3B' if r['called_3d'] else 'düz'} | "
                 f"{r['rba']} | {int(r['gate'] or 0)} | {_f(r['lr0'], 0)} | {_f(r['rmax'], 2)} | {_f(r['rot'], 2)} | {_f(r['r_after'], 4)} | "
                 f"{_f(r.get('r_base__vggt_ns'), 4)} | {r.get('rba__vggt_ns', '')} |")
    L += ["", "## Özet (kare kırpma)", "", "| grup | klip | taban 3B diyor | RBA DÜZLEŞTİR | koru | çekimser |", "|---|---|---|---|---|---|"]
    groups = {}
    for r in rows:
        if "r_base" not in r:
            continue
        for g in (f"gerçek={r['truth']}" if r.get("truth") else None, f"tür={r['kind']}"):
            if g:
                groups.setdefault(g, []).append(r)
    for g, rr in sorted(groups.items()):
        n = len(rr)
        L.append(f"| {g} | {n} | {sum(r['called_3d'] for r in rr)} | {sum(bool(r['switch']) for r in rr)} | "
                 f"{sum(r['outcome'] in ('keep_lr', 'keep_region') for r in rr)} | {sum(r['outcome'] in ('poor_fit', 'no_evidence') for r in rr)} |")
    tw = twin_rows(rows)
    if tw:
        L += ["", "## Eşleşmiş ikizler (aynı yerden: 3B sahne ve onun düz baskısı/ekranı; en yakın s ile eşlenir)", "",
              "q = baskı rölyefi / 3B sahne rölyefi (makalenin q'su; paydada GT yerine aynı modelin sahne rölyefi). q > 0.5: baskı, sahnenin en az yarısı kadar derin okunuyor.", "",
              "| baskı | 3B sahne | tür | s (baskı / sahne) | baskı: r, RBA | 3B sahne: r, RBA | q taban | q RBA sonrası |", "|---|---|---|---|---|---|---|---|"]
        for p_, q_ in tw:
            f = lambda r: f"{_f(r['r_base'], 4)}, {r['rba']}"
            den = max(q_["r_base"], 1e-9)
            L.append(f"| {p_['scene']} | {q_['scene']} | {p_['kind']} | {_f(p_['s'], 3)} / {_f(q_['s'], 3)} | {f(p_)} | {f(q_)} | "
                     f"{_f(p_['r_base'] / den, 2)} | {_f(p_['r_after'] / den, 2)} |")
    other = [m for m in models if m != "vggt"]
    if other:
        L += ["", f"Diğer modeller ({', '.join(other)}): table.csv içinde (sütun sonu __<model>_sq)."]
    return "\n".join(L) + "\n"


# ----------------------------------------------------------------------------- dummy clips from real frames

def cmd_dummy(a):
    """A clip from a contiguous run of real frames of a converted trajectory (rgbd_to_traj.py layout: frame.XXXX.jpg + cams.json): the
    run whose 4 sample frames give s closest to --s_target along a nearly straight path; the name carries the measured d and b."""
    cams = json.load(open(os.path.join(a.src, "cams.json")))["frames"]
    ids = sorted(int(i) for i in cams)
    have = set(ids) if a.select_only else {i for i in ids if os.path.exists(os.path.join(a.src, f"frame.{i:04d}.jpg"))}
    C = {i: -np.asarray(cams[str(i)]["R_cw"]).T @ np.asarray(cams[str(i)]["t_cw"]) for i in ids}
    n = 3 * a.k + 1
    best = None
    for i0 in ids:
        run = list(range(i0, i0 + n))
        if not all(i in have for i in run):
            continue
        step = [np.linalg.norm(C[run[j + 1]] - C[run[j]]) for j in range(n - 1)]
        b = float(np.linalg.norm(C[run[-1]] - C[run[0]])); z = float(cams[str(i0)]["z_med"])
        if z <= 0 or sum(step) < 1e-6 or b / sum(step) < 0.9:
            continue
        s = b / z
        if best is None or abs(s - a.s_target) < best[0]:
            best = (abs(s - a.s_target), i0, b, z, s)
    if best is None:
        sys.exit("no straight run of frames found")
    _, i0, b, z, s = best
    if a.select_only:                                  # frames not copied yet: print the run to fetch (frame.%04d.jpg, i0 .. i0 + n - 1)
        print(f"[dummy] select only: i0={i0} n={n} depth {z:.2f} m baseline {b:.3f} m s={s:.3f}")
        return i0
    name = f"{a.prefix}_d{int(round(z * 100))}_b{int(round(b * 100))}"
    os.makedirs(a.out, exist_ok=True)
    out = os.path.join(a.out, name + ".mov")
    src_args = ["-start_number", str(i0), "-i", os.path.join(a.src, "frame.%04d.jpg")]
    tmp = None
    if a.print_clip:
        # a flat print of the run's first frame filmed along the run's camera path (the twin generator's print: the frame warped by the
        # homography of the plane z = z_med for each camera pose), 518 x 518, fresh noise 2/255 per frame, as gen_twins.py
        import cv2, gen_twins as G
        G.WARP_SS = 2
        rgb0 = cv2.cvtColor(cv2.imread(os.path.join(a.src, f"frame.{i0:04d}.jpg")), cv2.COLOR_BGR2RGB)
        K0 = np.asarray(json.load(open(os.path.join(a.src, "cams.json")))["K"]); Kr = G.crop_K(K0, *rgb0.shape[:2])
        tmp = tempfile.mkdtemp(); rng = np.random.default_rng(0)
        for k in range(n):
            R, t = G.rel(cams[str(i0 + k)], cams[str(i0)])
            img = G.warp_view(rgb0, np.zeros(rgb0.shape[:2], np.float32), K0, Kr, R, t, z)[0]
            img = np.clip(np.round((img + rng.normal(0, 2 / 255, img.shape)) * 255), 0, 255).astype(np.uint8)
            cv2.imwrite(os.path.join(tmp, f"p{k:04d}.png"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        src_args = ["-start_number", "0", "-i", os.path.join(tmp, "p%04d.png")]
    r = subprocess.run(["ffmpeg", "-v", "error", "-y", "-framerate", str(a.fps), *src_args,
                        "-frames:v", str(n), "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", out], capture_output=True, text=True)
    if r.returncode:
        sys.exit(f"ffmpeg failed: {r.stderr[-300:]}")
    print(f"[dummy] {out}: frames {i0}..{i0 + n - 1}, depth {z:.2f} m, baseline {b:.3f} m, s = {s:.3f}")
    return out


def cmd_all(a):
    out = cmd_extract(a)
    cmd_run(argparse.Namespace(batch_dir=out, models=a.models, procs=a.procs, partition=a.partition, wait=a.wait, timeout=a.timeout))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    def add_extract(p):
        p.add_argument("--captures", required=True); p.add_argument("--batch", default=None); p.add_argument("--out", default=None)
        p.add_argument("--remote_root", default=f"{REMOTE_S}/captures")

    def add_run(p):
        p.add_argument("--models", default="vggt", help="models joined by + (vggt always runs on both variants; others on sq only)")
        p.add_argument("--procs", type=int, default=4); p.add_argument("--partition", default="auto", help="auto: h100-single,h100-debug (55 min) up to 100 clips, else h100-single (4 h)")
        p.add_argument("--wait", action="store_true"); p.add_argument("--timeout", type=int, default=3600)

    e = sub.add_parser("extract"); add_extract(e)
    r = sub.add_parser("run"); r.add_argument("--batch_dir", required=True); add_run(r)
    f = sub.add_parser("fetch"); f.add_argument("--batch_dir", required=True)
    al = sub.add_parser("all"); add_extract(al); add_run(al)
    t = sub.add_parser("table"); t.add_argument("--batch_dir", required=True); t.add_argument("--models", default="vggt")
    d = sub.add_parser("dummy"); d.add_argument("--src", required=True); d.add_argument("--out", required=True); d.add_argument("--prefix", required=True)
    d.add_argument("--s_target", type=float, default=0.08); d.add_argument("--k", type=int, default=10); d.add_argument("--fps", type=int, default=30)
    d.add_argument("--select_only", action="store_true", help="only pick the run from cams.json (frames need not be present)")
    d.add_argument("--print_clip", action="store_true", help="film a flat print of the run's first frame along the run's camera path instead of the frames")
    a = ap.parse_args()
    {"extract": cmd_extract, "run": cmd_run, "fetch": cmd_fetch, "all": cmd_all, "table": cmd_table, "dummy": cmd_dummy}[a.cmd](a)
