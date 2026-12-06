"""E6: the "inform the model" baseline. Instead of flattening the output, give a pose-conditioned model measured cameras and
let it decide the relief. Question (mock review R2 #4): do measured cameras fix prints the way GT cameras do (T5a), and at what
real-scene cost?

Windows: OOD v2 real-frame twins (dev = ooddev, test = TUM / ETH3D, processed copy), s in a fixed list of levels. The front end is
the paper's frozen pipeline on base VGGT (its saved decision-free RBA fields); nothing of the frozen rule changes.
Conditions (camera inputs of the downstream model):
  base     no camera input (the model's own answer)
  gt_m     GT K + GT poses, is_metric_scale = True (the T5a known-pose condition)
  gt_nm    GT K + GT poses, is_metric_scale = False (like-for-like with the measured, non-metric cameras)
  rba      RBA-select's repaired cameras where the final rule flattens (K2 AND frozen gate: the windows with a K1 output;
           K1 twin pick by the cost cue, rba_fullseq.py select); focal = the flat fit's focal. Other windows: no input (= base)
  cls      gated classical cameras where the paper's gated classical test says "plane" (RAFT off-plane fraction at the frame of
           largest rotation misfit <= threshold AND RBA-select's translation gate; threshold calibrated on the other test set at
           1 % scene FPR, R9 detect_transfer.csv). Cameras: RAFT homography per frame 0 -> k, its decompositions (plane in front
           of both cameras), and the cost cue: for each candidate plane normal, every camera re-fitted with the plane held fixed
           (Huber reprojection), pick the normal with the smallest total cost. Focal = VGGT's frame-0 focal. Other windows: base
  cls_all  the same classical cameras on every window (no gate): the naive "estimate poses, then condition" route
Measured translations are in the plane's units (plane at distance 1 for cls, VGGT's scale for rba), hence is_metric_scale = False.
Outcome per window: q = harness relief ratio of frame 0 (harness_report.f1_table: plane residual of 1/pred over that of the GT
scene, central 80 % mask), 3D iff q > 0.5; plus the output and input cameras' errors against GT.

Modes:
  windows  (CPU) table + base report + F9 cams -> windows JSON with the K2 / frozen / classical decisions
  cams     (GPU) classical cameras (RAFT) for --which gated|all windows, and the RBA cameras from a K1 select dir -> one npz per window
  run      (GPU) one model under one condition -> jsonl rows (q, conf, camera errors); no depth files
  eval     (CPU) rows -> P(3D) tables with scene-cluster paired bootstrap (hybrid_eval.paired) -> JSON + markdown
  test     (CPU) unit tests of the camera conversions and of the classical camera fit on synthetic planes"""
import argparse, ast, glob, json, os, sys, time, zlib
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
R3D = os.environ.get("R3D_ROOT", "<project_root>")
CLS_THR = {"oodtum": 0.07325268536806107, "oodeth": 0.06175772100687027}   # R9 detect_transfer.csv, "RAFT off-plane + our gate":
CLS_THR["ooddev"] = CLS_THR["oodeth"]                                       # calibrated on the other set; dev uses the TUM-calibrated one
CONDS = ["base", "gt_m", "gt_nm", "rba", "cls", "cls_all"]


def key_of(sd):
    return sd.rstrip("/").replace("/", "__")[-180:]


def meta_cams(meta):
    cs = meta["cams"] if isinstance(meta["cams"], list) else ast.literal_eval(meta["cams"])
    return [(np.array(c["R_cw"], np.float64), np.array(c["t_cw"], np.float64)) for c in cs]


def rel_to_c2w(cams, with_ref=False):
    """[(R_k, t_k)] with x_k = R_k X + t_k (X in frame-0 camera coordinates) -> c2w [V,4,4], frame 0 = I. with_ref: the list
    starts with frame 0 (meta.json 'cams'); otherwise it holds frames 1.. only (rba_cams_rel, classical cameras)."""
    P = [] if with_ref else [np.eye(4)]
    for R, t in cams:
        T = np.eye(4); T[:3, :3] = R.T; T[:3, 3] = -R.T @ t; P.append(T)
    P = np.stack(P)
    return np.linalg.inv(P[0])[None] @ P


def cam_errors(c2w, c2w_gt):
    """Max over frames k >= 1 of rotation error (deg) and translation-direction error (deg; None where GT translation ~ 0)."""
    rot, tdir = [], []
    for k in range(1, len(c2w)):
        dR = c2w[k, :3, :3] @ c2w_gt[k, :3, :3].T
        rot.append(np.degrees(np.arccos(np.clip((np.trace(dR) - 1) / 2, -1, 1))))
        tp, tg = c2w[k, :3, 3], c2w_gt[k, :3, 3]
        if np.linalg.norm(tg) > 1e-9 and np.linalg.norm(tp) > 1e-12:
            tdir.append(np.degrees(np.arccos(np.clip(tp @ tg / np.linalg.norm(tp) / np.linalg.norm(tg), -1, 1))))
    return float(np.max(rot)), (float(np.max(tdir)) if tdir else None)


# ----------------------------------------------------------------------------------------------------------------- windows

def mode_windows(a):
    from rigor_tables import load_table, sub, flat_final
    from f9_fitcheck import add_cams, gate_f9
    T = load_table(a.table, a.report, dev=a.dev)
    T = add_cams(T, a.f9_cams)
    keep = np.isin(np.round(T["s"], 4), np.round(a.levels, 4))
    if not a.dev:
        keep &= T["proc"] == "rn"
    T = sub(T, keep)
    g, oc = gate_f9(T, 0.0, "min2nf")
    k2 = flat_final(T, g=g); frozen = flat_final(T)
    k = np.nanargmax(np.where(np.isnan(T["info"][:, :, 1]), -1, T["info"][:, :, 1]), axis=1)
    opf = T["cls_stats"][np.arange(T["n"]), k][:, 5]
    thr = np.array([CLS_THR[st] for st in T["set"]])
    cls = (T["gate"] == 1) & np.isfinite(opf) & (opf <= thr)
    W = []
    for i in range(T["n"]):
        fn = str(T["fname"][i])
        sd = "/" + fn[:-4].replace("__", "/").lstrip("/") if fn.startswith("__") else None
        W.append(dict(fname=fn, seq_dir=sd, set=str(T["set"][i]), item=str(T["item"][i]), s=float(T["s"][i]), cls=str(T["cls"][i]),
                      rel=float(T["rel"][i]), scene=str(T["scene"][i]), q_vggt=float(T["q"][i]), k2=bool(k2[i]), frozen=bool(frozen[i]),
                      rba=bool(k2[i] and frozen[i]), outcome=str(oc[i]), opf=float(opf[i]), cls_flat=bool(cls[i]),
                      cams_missing=int(not np.isfinite(T["focal"][i]))))
    json.dump(W, open(a.out, "w"))
    n = len(W)
    print(f"[windows] {n} windows; cams_missing {sum(w['cams_missing'] for w in W)}; seq_dir None {sum(w['seq_dir'] is None for w in W)}")
    for st in sorted(set(T["set"])):
        for x in a.levels:
            for c in ("print", "scene"):
                m = [w for w in W if w["set"] == st and abs(w["s"] - x) < 1e-9 and w["cls"] == c]
                if m:
                    print(f"  {st} s={x} {c}: n {len(m)}  rba {sum(w['rba'] for w in m)}  k2-only {sum(w['k2'] and not w['frozen'] for w in m)}"
                          f"  frozen-only {sum(w['frozen'] and not w['k2'] for w in m)}  cls {sum(w['cls_flat'] for w in m)}")


# ----------------------------------------------------------------------------------------------------------------- classical cameras

def plane_points(p0, K, n):
    """Frame-0 3D points on the plane n . X = 1 seen at pixels p0 (None where the ray misses the plane's front)."""
    r = np.c_[p0, np.ones(len(p0))] @ np.linalg.inv(K).T
    d = r @ n
    return r / np.where(d > 1e-9, d, np.nan)[:, None]


def fit_camera(X, q, K, x0):
    """Camera (rotation vector, t) minimising the Huber reprojection of X into q (px). Returns (params, cost)."""
    import cv2
    from scipy.optimize import least_squares

    def res(p):
        R = cv2.Rodrigues(p[:3].reshape(3, 1))[0]
        Y = X @ R.T + p[3:]
        uv = Y @ K.T
        return ((uv[:, :2] / np.maximum(uv[:, 2:3], 1e-9)) - q).ravel()
    r = least_squares(res, x0, loss="huber", f_scale=1.0, method="trf", max_nfev=200)
    return r.x, 2 * r.cost


def classical_cams(p0s, qs, K, n_sub=2000, seed=0):
    """Gated-classical cameras of one window from per-frame RAFT correspondences (p0s[k], qs[k], frame 0 -> k+1).
    Returns dict(cams=[(R, t)], n=normal, cost, n_cands, frames_h) or None when no frame gives a homography."""
    import cv2
    rng = np.random.default_rng(seed)
    dec, subs = [], []
    for p0, q in zip(p0s, qs):
        if len(p0) > n_sub:
            j = rng.choice(len(p0), n_sub, replace=False); p0, q = p0[j], q[j]
        subs.append((p0, q))
        H = None
        if len(p0) >= 30:
            H, _ = cv2.findHomography(p0, q, cv2.RANSAC, 1.5)
        if H is None or abs(np.linalg.det(H)) < 1e-12:
            dec.append([]); continue
        _, Rs, ts, ns = cv2.decomposeHomographyMat(H, K)
        valid = []
        for R, t, nn in zip(Rs, ts, ns):
            nn, t = nn.ravel(), t.ravel()
            X = plane_points(p0, K, nn)
            ok = np.isfinite(X).all(1)
            if ok.mean() < 0.9:
                continue
            if ((X[ok] @ R.T + t)[:, 2] > 0).mean() < 0.9:
                continue
            valid.append((R, t, nn))
        dec.append(valid)
    if not any(dec):
        return None
    cands = []
    for v in dec:
        for (_, _, nn) in v:
            if all(np.linalg.norm(nn - c) > 1e-3 for c in cands):
                cands.append(nn)
    best = None
    for nn in cands:
        total, cams = 0.0, []
        for k, (p0, q) in enumerate(subs):
            X = plane_points(p0, K, nn); ok = np.isfinite(X).all(1)
            starts = [np.r_[cv2.Rodrigues(R)[0].ravel(), t] for (R, t, n2) in dec[k]] or [np.zeros(6)]
            starts.append(np.zeros(6))
            fits = [fit_camera(X[ok], q[ok], K, x0) for x0 in starts] if ok.sum() >= 30 else [(np.zeros(6), np.nan)]
            x, c = min(fits, key=lambda r: r[1] if np.isfinite(r[1]) else np.inf)
            total += c if np.isfinite(c) else 0.0
            cams.append((cv2.Rodrigues(x[:3].reshape(3, 1))[0], x[3:]))
        if best is None or total < best["cost"]:
            best = dict(cams=cams, n=nn, cost=total)
    best["n_cands"] = len(cands); best["frames_h"] = int(sum(bool(v) for v in dec))
    return best


def mode_cams(a):
    import torch
    from refine_mc import Flow, load_frames
    from refine_ra import textured_sample
    W = json.load(open(a.windows))
    os.makedirs(a.out_dir, exist_ok=True)
    todo = [w for w in W if (a.which == "all" or w["cls_flat"])][a.shard::a.n_shards]
    flow = Flow("cuda")
    print(f"[cams] {len(todo)} windows, which={a.which}, gpu={torch.cuda.get_device_name(0)}", flush=True)
    n_ok, t0 = 0, time.time()
    for i, w in enumerate(todo):
        of = os.path.join(a.out_dir, w["fname"])
        if a.skip_existing and os.path.exists(of):
            continue
        zb = np.load(os.path.join(a.vggt_dir, w["fname"]), allow_pickle=True)
        h, wd = zb["depth_z"][0].shape
        f0 = float(zb["focal_px"][0]) * wd / float(zb["res_hw"][1] if "res_hw" in zb else zb["res"])
        K = np.array([[f0, 0, (wd - 1) / 2], [0, f0, (h - 1) / 2], [0, 0, 1.0]])
        ims = load_frames(w["seq_dir"], 518, hw=(h, wd))
        p0s, qs = [], []
        for k in range(1, len(ims)):
            fl, ok = flow(ims[0], ims[k]); fl_np, ok_np = fl.cpu().numpy(), ok.cpu().numpy()
            p0 = textured_sample(ims[0], ok_np)
            p0s.append(p0); qs.append(p0 + fl_np[p0[:, 1].astype(int), p0[:, 0].astype(int)].astype(np.float64))
        res = classical_cams(p0s, qs, K, seed=zlib.crc32(w["fname"].encode()))
        out = dict(K_pc=K, ok=np.int8(res is not None))
        if res is not None:
            out.update(R=np.stack([c[0] for c in res["cams"]]), t=np.stack([c[1] for c in res["cams"]]), n=res["n"],
                       cost=np.float64(res["cost"]), n_cands=np.int8(res["n_cands"]), frames_h=np.int8(res["frames_h"]))
            n_ok += 1
        np.savez(of, **out)
        if i % 100 == 0:
            print(f"  {i}/{len(todo)} ok {n_ok} {time.time() - t0:.0f}s", flush=True)
    print(f"[cams] done ok {n_ok}/{len(todo)}", flush=True)


# ----------------------------------------------------------------------------------------------------------------- model runs

def cond_cameras(w, cond, a):
    """-> (K in continuous pixels at 518, c2w [V,4,4]) for a window under a condition, or None (no camera input)."""
    meta = json.load(open(os.path.join(w["seq_dir"], "meta.json")))
    if cond in ("gt_m", "gt_nm"):
        cams = meta_cams(meta)
        return np.array(meta["K"], np.float64), rel_to_c2w(cams, with_ref=True)
    if cond == "rba":
        if not w["rba"]:
            return None
        f = os.path.join(a.rba_dir, w["fname"])
        if not os.path.exists(f):
            return "missing"
        z = np.load(f, allow_pickle=True)
        cr = np.asarray(z["rba_cams_rel"], np.float64)
        import cv2
        cams = [(cv2.Rodrigues(c[:3].reshape(3, 1))[0], c[3:]) for c in cr]
        h, wd = z["depth_z"][0].shape
        fpx = float(z["rba_focal_grid_px"])                          # the flat fit's focal on the depth grid (518 x 518 for VGGT)
        K = np.array([[fpx, 0, wd / 2], [0, fpx, h / 2], [0, 0, 1.0]])   # pixel-centre (w-1)/2 -> continuous w/2
        return K, rel_to_c2w(cams)
    if cond in ("cls", "cls_all"):
        if cond == "cls" and not w["cls_flat"]:
            return None
        f = os.path.join(a.cls_dir, w["fname"])
        if not os.path.exists(f):
            return "missing"
        z = np.load(f)
        if not int(z["ok"]):
            return None
        K = z["K_pc"].copy(); K[0, 2] += 0.5; K[1, 2] += 0.5
        return K, rel_to_c2w(list(zip(z["R"], z["t"])))
    return None


def harness_q(pred, sd):
    from analyze_all import plane_resid, central_mask, resize_to
    gt = np.load(os.path.join(sd.replace("/print/", "/scene/"), "gt_depth.npz"))["depth"][0].astype(np.float32)
    h, w = pred.shape
    gt = resize_to(gt, h, w)
    m = central_mask(h, w) & (gt > 0) & (pred > 0)
    return plane_resid(1 / pred, m) / max(plane_resid(1 / gt, m), 1e-9)


def mode_run(a):
    import torch
    from run_models import MODEL_CONFIG, load_views
    from run_known_pose import load_model, run_one, K_model, outputs_to_arrays, quat_to_R
    W = json.load(open(a.windows))
    W = W[a.shard::a.n_shards]
    cfg = MODEL_CONFIG[a.model]
    model = load_model(a.model, "cuda")
    gpu = torch.cuda.get_device_name(0)
    done = set()
    if os.path.exists(a.out):
        done = {json.loads(l)["fname"] for l in open(a.out) if l.strip()}
    fo = open(a.out, "a")
    print(f"[run] model={a.model} cond={a.cond} gpu={gpu} n={len(W)} done={len(done)}", flush=True)
    n_run, n_skip, n_missing, t0 = 0, 0, 0, time.time()
    for i, w in enumerate(W):
        if w["fname"] in done:
            continue
        cam = None if a.cond == "base" else cond_cameras(w, a.cond, a)
        if isinstance(cam, str):
            n_missing += 1; fo.write(json.dumps(dict(fname=w["fname"], missing=1)) + "\n"); continue
        if a.cond != "base" and cam is None:
            n_skip += 1; continue                                   # gated condition without cameras: the model's base output
        views = load_views(w["seq_dir"], cfg["resolution"], cfg["norm_type"], "cuda")
        with torch.no_grad():
            if a.cond == "base":
                if a.model == "mapanything":
                    res = model.infer(views, memory_efficient_inference=False, use_amp=True, amp_dtype="bf16",
                                      apply_mask=False, mask_edges=False, apply_confidence_mask=False)
                else:
                    res = model(views)
            else:
                K, c2w = cam
                Km = K_model(K, 518, cfg["resolution"], a.model)
                res = run_one(model, a.model, views, Km, c2w, "kpose", "cuda", metric=(a.cond == "gt_m"))
        d, c, ct, cq, foc = outputs_to_arrays(res)
        P = []
        for t, q in zip(ct, cq):
            T = np.eye(4); T[:3, :3] = quat_to_R(q); T[:3, 3] = t; P.append(T)
        P = np.linalg.inv(P[0])[None] @ np.stack(P)
        gt = rel_to_c2w(meta_cams(json.load(open(os.path.join(w["seq_dir"], "meta.json")))), with_ref=True)
        row = dict(fname=w["fname"], q=harness_q(d[0], w["seq_dir"]), conf=float(np.mean(c[0])), focal=float(foc[0]))
        row["out_rot"], row["out_tdir"] = cam_errors(P, gt)
        if a.cond != "base":
            row["in_rot"], row["in_tdir"] = cam_errors(cam[1], gt)
            row["in_t_norm"] = float(np.linalg.norm(cam[1][-1, :3, 3]))
        fo.write(json.dumps(row) + "\n"); n_run += 1
        if n_run % 200 == 0:
            fo.flush(); print(f"  {i}/{len(W)} run {n_run} skip {n_skip} {time.time() - t0:.0f}s", flush=True)
    fo.close()
    print(f"[run] done run {n_run} skipped(no cams) {n_skip} missing {n_missing} {time.time() - t0:.0f}s", flush=True)


# ----------------------------------------------------------------------------------------------------------------- eval

def load_rows(paths):
    rows = {}
    for p in paths:
        for l in open(p):
            if l.strip():
                r = json.loads(l); rows[r["fname"]] = r
    return rows


def mode_eval(a):
    from hybrid_eval import paired
    W = json.load(open(a.windows))
    out = {"conds": {}, "tables": {}}
    q = {}
    for spec in a.rows:                          # cond=path[,path]
        cond, ps = spec.split("=", 1)
        q[cond] = load_rows(ps.split(","))
    base = q["base"]
    miss_base = [w["fname"] for w in W if w["fname"] not in base]
    assert not miss_base, f"{len(miss_base)} windows without a base row"
    sets = sorted(set(w["set"] for w in W))
    for st in sets:
        Ws = [w for w in W if w["set"] == st]
        T = {"scene": np.array([w["scene"] for w in Ws]), "s": np.array([w["s"] for w in Ws]), "cls": np.array([w["cls"] for w in Ws]),
             "rel": np.array([w["rel"] for w in Ws])}
        qb = np.array([base[w["fname"]]["q"] for w in Ws])
        Q = {"base": qb}
        info = {}
        for cond, rows in q.items():
            if cond == "base":
                continue
            v, n_cond, n_miss = qb.copy(), 0, 0
            for i, w in enumerate(Ws):
                r = rows.get(w["fname"])
                if r is None:
                    continue
                if r.get("missing"):
                    n_miss += 1; continue
                v[i] = r["q"]; n_cond += 1
            Q[cond] = v; info[cond] = dict(n_with_cams=n_cond, n_missing=n_miss)
        Q["rba_flat"] = np.where([w["rba"] for w in Ws], 0.0, qb)           # RBA-select's own output (flatten), same windows
        pr = T["cls"] == "print"; sc = (T["cls"] == "scene") & (T["rel"] >= 0.02)
        s = T["s"]
        groups = {"prints s=0.04-0.16": pr & (s >= 0.04) & (s <= 0.16), "scenes s=0.04-0.16": sc & (s >= 0.04) & (s <= 0.16),
                  "scenes s=0": sc & (s == 0), "prints s=0": pr & (s == 0)}
        for x in sorted(set(s)):
            groups[f"prints s={x:g}"] = pr & (s == x); groups[f"scenes s={x:g}"] = sc & (s == x)
        tab = {}
        for g, m in groups.items():
            if not m.any():
                continue
            tab[g] = {}
            for cond, v in Q.items():
                d3 = (v > 0.5).astype(float)
                if cond == "base":
                    tab[g][cond] = dict(p3d=float(d3[m].mean()), n=int(m.sum()))
                else:
                    tab[g][cond] = paired(T, d3, (qb > 0.5).astype(float), m)
        # on the windows each gated condition fed cameras to: GT vs measured cameras, same windows
        sub = {}
        for cond, mask in (("rba", np.array([w["rba"] for w in Ws])), ("cls", np.array([w["cls_flat"] for w in Ws]))):
            for c2 in [c for c in Q if c in ("base", "gt_m", "gt_nm", cond)]:
                for g, m in (("prints s=0.04-0.16", pr & (s >= 0.04) & (s <= 0.16) & mask), ("scenes s>0", sc & (s > 0) & mask)):
                    if m.any():
                        sub.setdefault(f"{cond}-windows {g}", {})[c2] = dict(p3d=float((Q[c2] > 0.5)[m].mean()), n=int(m.sum()))
        cam_err = {}
        for cond, rows in q.items():
            for g, m in (("prints s=0.04-0.16", pr & (s >= 0.04) & (s <= 0.16)), ("scenes s=0.04-0.16", sc & (s >= 0.04) & (s <= 0.16))):
                rr = [rows.get(w["fname"]) for w, mm in zip(Ws, m) if mm]
                rr = [r for r in rr if r and not r.get("missing")]
                if not rr:
                    continue
                e = {k: float(np.median([r[k] for r in rr if r.get(k) is not None])) for k in ("out_rot", "out_tdir", "in_rot", "in_tdir")
                     if any(r.get(k) is not None for r in rr)}
                cam_err[f"{cond} {g}"] = dict(n=len(rr), **e)
        out["tables"][st] = dict(n=len(Ws), conds=info, p3d=tab, cam_windows=sub, cam_err=cam_err)
    json.dump(out, open(a.out, "w"), indent=1)
    md = [f"# E6 tables ({os.path.basename(a.windows)})", ""]
    for st, D in out["tables"].items():
        md += [f"## {st} (n windows {D['n']}; cameras given: {json.dumps(D['conds'])})", "",
               "| group | " + " | ".join(Q.keys()) + " |", "|---" * (len(Q) + 1) + "|"]
        for g, row in D["p3d"].items():
            cells = []
            for c in Q:
                r = row.get(c)
                if r is None:
                    cells.append("-")
                elif "ci" in r:
                    cells.append(f"{r['a']:.3f} ({r['diff']:+.3f} [{r['ci'][0]:+.3f}, {r['ci'][1]:+.3f}])")
                else:
                    cells.append(f"{r['p3d']:.3f} (n {r['n']})")
            md.append(f"| {g} | " + " | ".join(cells) + " |")
        md += ["", "Same windows (where the gated condition gave cameras):", ""]
        for g, row in D["cam_windows"].items():
            md.append(f"- {g}: " + ", ".join(f"{c} {r['p3d']:.3f}" for c, r in row.items()) + f" (n {next(iter(row.values()))['n']})")
        md += ["", "Median camera errors (deg; out = model output, in = given):", ""]
        for g, r in D["cam_err"].items():
            md.append(f"- {g}: " + ", ".join(f"{k} {v:.2f}" if isinstance(v, float) else f"{k} {v}" for k, v in r.items()))
        md.append("")
    open(a.out.replace(".json", ".md"), "w").write("\n".join(md))
    print("\n".join(md))


# ----------------------------------------------------------------------------------------------------------------- unit tests

def mode_test(a):
    import cv2
    rng = np.random.default_rng(0)
    # (1) rel_to_c2w / cam_errors round trip with meta-style cameras (frame 0 = identity)
    cams = [(np.eye(3), np.zeros(3))]
    for k in range(3):
        R = cv2.Rodrigues(rng.normal(0, 0.05, (3, 1)))[0]; t = rng.normal(0, 0.1, 3)
        cams.append((R, t))
    P = rel_to_c2w(cams, with_ref=True)
    assert np.allclose(P[0], np.eye(4))
    for k in range(1, 4):
        X = rng.normal(0, 1, 3) + [0, 0, 4]
        Xw = P[k, :3, :3] @ (cams[k][0] @ X + cams[k][1]) + P[k, :3, 3]
        assert np.allclose(Xw, X), "c2w must map camera-k coordinates back to frame 0"
    P2 = rel_to_c2w(cams[1:])                                    # without frame 0 (rba_cams_rel / classical layout)
    assert np.allclose(P2, P), "frame-0-less input must give the same c2w"
    r, t = cam_errors(P, P); assert r < 1e-6 and t < 1e-4
    # (2) classical cameras on a synthetic plane: recover the cameras and the normal
    K = np.array([[500.0, 0, 258.5], [0, 500.0, 258.5], [0, 0, 1]])
    n_true = np.array([0.1, -0.05, 1.0]); n_true = n_true / np.linalg.norm(n_true) / 2.0     # plane at distance 2
    ys, xs = np.mgrid[20:500:8, 20:500:8]; p0 = np.c_[xs.ravel(), ys.ravel()].astype(float)
    X = plane_points(p0, K, n_true)
    p0s, qs, gtc = [], [], []
    for k in range(3):
        R = cv2.Rodrigues(np.array([[0.01 * k], [0.03], [0.0]]))[0]; t = np.array([0.08 * (k + 1), 0.01, 0.0])
        Y = X @ R.T + t; uv = Y @ K.T; q = uv[:, :2] / uv[:, 2:3] + rng.normal(0, 0.3, (len(p0), 2))
        p0s.append(p0); qs.append(q); gtc.append((R, t))
    res = classical_cams(p0s, qs, K)
    Pc, Pg = rel_to_c2w(res["cams"]), rel_to_c2w(gtc)
    r, td = cam_errors(Pc, Pg)
    nn = res["n"] / np.linalg.norm(res["n"])
    ang = np.degrees(np.arccos(abs(nn @ (n_true / np.linalg.norm(n_true)))))
    # the decomposition fixes the plane at distance 1 (|n| = 1): translation scale is 1 / 2 of the truth
    scale = np.linalg.norm(Pc[3, :3, 3]) / np.linalg.norm(Pg[3, :3, 3])
    print(f"[test] classical: rot err {r:.3f} deg, tdir err {td:.3f} deg, normal err {ang:.3f} deg, t scale {scale:.3f} (expect 0.5), "
          f"cands {res['n_cands']}, frames {res['frames_h']}")
    assert r < 0.2 and td < 2.0 and ang < 2.0 and abs(scale - 0.5) < 0.02
    # (3) pure rotation: translations ~ 0
    p0s, qs = [], []
    for k in range(3):
        R = cv2.Rodrigues(np.array([[0.0], [0.02 * (k + 1)], [0.0]]))[0]
        Y = X @ R.T; uv = Y @ K.T; p0s.append(p0); qs.append(uv[:, :2] / uv[:, 2:3] + rng.normal(0, 0.3, (len(p0), 2)))
    res = classical_cams(p0s, qs, K)
    print(f"[test] pure rotation: max |t| {max(np.linalg.norm(c[1]) for c in res['cams']):.4f} (plane at 1)")
    assert max(np.linalg.norm(c[1]) for c in res["cams"]) < 0.02
    print("[test] PASS")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["windows", "cams", "run", "eval", "test"])
    ap.add_argument("--table"); ap.add_argument("--report"); ap.add_argument("--f9_cams"); ap.add_argument("--dev", action="store_true")
    ap.add_argument("--levels", type=float, nargs="+", default=[0.0, 0.04, 0.08, 0.16])
    ap.add_argument("--windows"); ap.add_argument("--out"); ap.add_argument("--out_dir")
    ap.add_argument("--vggt_dir", help="decision-free RBA npz dir (base VGGT fields, focal)")
    ap.add_argument("--which", choices=["gated", "all"], default="gated")
    ap.add_argument("--rba_dir", help="K1 select output dir (rba_fullseq.py select --cue cost --horizon nan)")
    ap.add_argument("--cls_dir", help="classical cameras dir (mode cams)")
    ap.add_argument("--model", choices=["mapanything", "pi3x"]); ap.add_argument("--cond", choices=CONDS)
    ap.add_argument("--rows", nargs="+", help="eval: cond=rows.jsonl[,more.jsonl]")
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--n_shards", type=int, default=1)
    ap.add_argument("--skip_existing", action="store_true")
    a = ap.parse_args()
    {"windows": mode_windows, "cams": mode_cams, "run": mode_run, "eval": mode_eval, "test": mode_test}[a.mode](a)


if __name__ == "__main__":
    main()
