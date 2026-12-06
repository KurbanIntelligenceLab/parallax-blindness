"""P2b (CPU): metrics of the Method-2 harness from p2b_infer.py (maps, pair features) and p2b_ba.py (refined cameras).

Subcommands
  detect  per-pixel depth-error detection (7-Scenes, ETH3D) and per-pair pose-failure detection (all benchmarks)
  pose    pose AUC tables of the BA variants (+ parallax / overlap bins on benchmarks with GT depth)
  recon   trust-masked point clouds (Acc / Comp at fixed kept fractions) and the reorder-ensemble depth

Evaluation grid = the GT grid (7-Scenes: 640x480 GT depth subsampled 2x to 320x240, K halved about the pixel-centre
convention; ETH3D: gt_eval518, 518x350). Model maps (518 x 518 square-padded grid) are sampled at the model-grid position
of every GT pixel: x = x1 + (u + 0.5) (x2 - x1) / W_gt - 0.5 (bilinear for depth / points, nearest for trust maps).
Depth error per pixel: one median scale per frame (GT-valid pixels), AbsRel = |s d - d_gt| / d_gt; "bad" = AbsRel > tau
(tau = 0.1 main, 0.05 secondary). Trust signals (u, higher = less trusted):
  conf      -model confidence (VGGT depth_conf, pi3 sigmoid(conf))
  var       std of log depth over 5 input orders (ReVar3R-style)
  raft_px   median |RAFT match - model-implied position| over the 2 partner frames (px)
  raft_ld   |log-depth error implied by the RAFT residual| at the partner with the largest depth sensitivity
  raft_perp residual part no depth change explains (camera / match inconsistency)
  trk_*     the same from VGGT's tracking head (internal; patch-centre grid only -> 'grid' evaluation)
  att_*     the same from Pilot 2's attention correspondences (p2_attn_corr readout; grid evaluation)
  dpdis     VERA raw signal: point-head vs depth+camera disagreement (relative)
  mvcons    VERA raw signal: multi-view depth reprojection consistency (|log| difference, median over 2 partners)
  NaN (no valid measurement) ranks as least trusted. tri_auroc: AUROC for "not triangulable" (p2b_score.tri_angle < 1 deg).
  Pair level also pools the pixel maps (pix_*: mean over the pair's two views) for the head-to-head with 2610.35806.
Per frame: AUROC(bad), AUSE of AbsRel (sparsification vs oracle, removal fractions 0..0.95 step 0.05), AbsRel of the most
trusted 50 % (risk at coverage 0.5). Reported as means over frames; CIs by bootstrap over scenes (group).
Pair level: label = base pair error max(rot, tdir) > T (T = 5, 15 deg); AUROC of pair signals pooled over pairs.
Usage: p2b_eval.py detect --items F.json ... --infer DIR --model vggt --out F.json
       p2b_eval.py pose --items F.json ... --ba F.jsonl [F2.jsonl] --out F.json
       p2b_eval.py recon --items F.json ... --infer DIR --model vggt [--ba F.jsonl] --out F.json
"""
import argparse, json, os, sys
from collections import defaultdict
import numpy as np
import p2b_geom as G

FRACS = np.arange(0, 1.0, 0.05)
TAUS = (0.1, 0.05)
SIGNALS = ["conf", "var", "raft_px", "raft_ld", "raft_perp"]
TRK = ["trk_px", "trk_ld", "trk_perp", "att_px", "att_ld", "att_perp"]


# ----------------------------------------------------------------------------- GT

def load_gt(it):
    """GT depth [S,H,W] (m, 0 = invalid), K [S,3,3] on the evaluation grid, w2c [S,4,4]."""
    import cv2
    dep = it["depth"]
    if dep["kind"] == "7s":
        D = []
        for f in dep["files"]:
            d = cv2.imread(f, cv2.IMREAD_UNCHANGED).astype(np.float32)
            d[d >= 65535] = 0
            D.append(d[::2, ::2] / 1000.0)
        K = np.array(it["gt_K"], np.float64).copy()
        K[:, 0, 0] /= 2; K[:, 1, 1] /= 2
        K[:, 0, 2] = (K[:, 0, 2] + 0.5) / 2 - 0.5; K[:, 1, 2] = (K[:, 1, 2] + 0.5) / 2 - 0.5
        return np.stack(D), K, G.to_h(np.array(it["gt_w2c"]))
    g = np.load(dep["npz"])
    return g["depth"][dep["ids"]].astype(np.float32), np.array(it["gt_K"], np.float64), G.to_h(np.array(it["gt_w2c"]))


def grid_map(box, Hg, Wg):
    v, u = np.mgrid[0:Hg, 0:Wg].astype(np.float64)
    return box[0] + (u + 0.5) * (box[2] - box[0]) / Wg - 0.5, box[1] + (v + 0.5) * (box[3] - box[1]) / Hg - 0.5


def samp_bil(img, x, y):
    H, W = img.shape[:2]
    x = np.clip(x, 0, W - 1.001); y = np.clip(y, 0, H - 1.001)
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    ax, ay = x - x0, y - y0
    if img.ndim == 3:
        ax, ay = ax[..., None], ay[..., None]
    return ((1 - ax) * (1 - ay) * img[y0, x0] + ax * (1 - ay) * img[y0, x0 + 1] + (1 - ax) * ay * img[y0 + 1, x0]
            + ax * ay * img[y0 + 1, x0 + 1])


def samp_nn(img, x, y):
    H, W = img.shape[:2]
    return img[np.clip(np.round(y).astype(int), 0, H - 1), np.clip(np.round(x).astype(int), 0, W - 1)]


def absrel_frame(pred, gt, m):
    s = np.median(gt[m]) / np.median(pred[m])
    return np.abs(s * pred - gt) / np.maximum(gt, 1e-6), s


# ----------------------------------------------------------------------------- VERA's training-free raw signals

def vera_maps(d):
    """Model-internal consistency maps on the model grid (VERA, OpenReview sB5mcl9gNu, its training-free inputs):
    dpdis  |point-head point - depth unprojected with the predicted camera| / depth (VGGT has both heads; for pi3 the
           'points' are its local points moved by its camera, so dpdis only measures our K fit)
    mvcons median over the 2 partner frames of |log z_ij - log D_j(p')|: frame-i depth moved into frame j with the
           predicted cameras vs frame j's own predicted depth there (NaN outside frame j)."""
    S = int(d["S"]); E, K = d["E"], d["K"]
    D = d["depth"].astype(np.float64)
    out = {"dpdis": np.full((S, 518, 518), np.nan, np.float32), "mvcons": np.full((S, 518, 518), np.nan, np.float32)}
    for i in range(S):
        Xc = G.unproject(D[i], K[i])
        Xw = G.cam_to_world(Xc, E[i])
        if "points" in d:
            out["dpdis"][i] = (np.linalg.norm(d["points"][i].astype(np.float64) - Xw, axis=-1) / np.maximum(D[i], 1e-6))
        res = []
        for j in d["partners"][i]:
            p, z = G.project(G.world_to_cam(Xw, E[j]), K[j])
            ins = (z > 1e-6) & (p[..., 0] >= 0) & (p[..., 0] <= 517) & (p[..., 1] >= 0) & (p[..., 1] <= 517)
            r = np.full((518, 518), np.nan)
            Dj = samp_bil(D[j], p[..., 0][ins], p[..., 1][ins])
            r[ins] = np.abs(np.log(np.maximum(z[ins], 1e-6)) - np.log(np.maximum(Dj, 1e-6)))
            res.append(r)
        with np.errstate(all="ignore"):
            out["mvcons"][i] = np.nanmedian(np.stack(res), 0)
    return out


# ----------------------------------------------------------------------------- detection metrics

def auroc(score, label):
    """P(score_bad > score_good), ties counted half; +inf allowed."""
    label = label.astype(bool)
    n1, n0 = label.sum(), (~label).sum()
    if n1 == 0 or n0 == 0:
        return np.nan
    s = np.where(np.isnan(score), np.inf, score)
    order = np.argsort(s, kind="mergesort")
    ss = s[order]
    ranks = np.empty(len(s)); i = 0
    r = np.arange(1, len(s) + 1, dtype=np.float64)
    # average ranks for ties
    _, idx, cnt = np.unique(ss, return_index=True, return_counts=True)
    avg = idx + (cnt + 1) / 2.0
    ranks[order] = np.repeat(avg, cnt)
    return float((ranks[label].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def sparsification(err, u):
    """Mean error of the remaining pixels after removing the FRACS most-uncertain ones; NaN u = most uncertain."""
    n = len(err)
    o = np.argsort(-np.where(np.isnan(u), np.inf, u), kind="mergesort")       # most uncertain first
    e = err[o]
    cs = np.cumsum(e[::-1])[::-1]                                              # suffix sums
    out = []
    for f in FRACS:
        k = int(round(f * n))
        out.append(cs[k] / (n - k) if k < n else np.nan)
    return np.array(out)


def frame_metrics(err, u, oracle_curve):
    c = sparsification(err, u)
    return {"auroc10": auroc(u, err > 0.1), "auroc05": auroc(u, err > 0.05), "ause": float(np.nanmean(c - oracle_curve)),
            "risk50": float(c[FRACS.tolist().index(0.5)] if 0.5 in FRACS else np.nan), "curve": c}


def shard_items(a, items):
    k, n = map(int, a.shard.split("/"))
    return items[k::n], n > 1, k


def cmd_detect(a):
    items, sharded, k_ = shard_items(a, [it for f in a.items for it in json.load(open(f))])
    rows_px, rows_grid, rows_pair = [], [], []
    for it in items:
        p = os.path.join(a.infer, a.model, it["id"] + ".npz")
        if not os.path.exists(p):
            continue
        d = np.load(p, allow_pickle=True)
        S = int(d["S"])
        # ---- pair level (all benchmarks)
        gt = np.array(it["gt_w2c"], np.float64)
        re, te = G.rel_pose_errors_np(d["E"], gt)
        perr = np.maximum(re, te)
        pairs = G.pair_index(S)
        conf = d["conf"].astype(np.float32)
        box = d["box"]
        cm = np.stack([(np.mgrid[0:518, 0:518][1] >= b[0]) & (np.mgrid[0:518, 0:518][1] < b[2]) &
                       (np.mgrid[0:518, 0:518][0] >= b[1]) & (np.mgrid[0:518, 0:518][0] < b[3]) for b in box])
        cmean = np.array([conf[s][cm[s]].mean() for s in range(S)])
        pool = {}
        if "u_var" in d:                                                       # pixel maps pooled per pair (mean over both views)
            vm = vera_maps(d)
            for nm, mp in (("pix_var", d["u_var"].astype(np.float32)), ("pix_raft", d["raft_ld"].astype(np.float32)),
                           ("pix_mv", vm["mvcons"]), ("pix_dp", vm["dpdis"])):
                fm = np.array([np.nanmean(mp[s_][cm[s_]]) for s_ in range(S)])
                pool[nm] = np.array([(fm[i] + fm[j]) / 2 for i, j in pairs])
        sig = {**pool, "conf": np.array([-(cmean[i] + cmean[j]) / 2 for i, j in pairs]), "var": d["pair_var"],
               "raft_samp": d["raft_pair"][:, 0], "raft_out": d["raft_pair"][:, 1], "raft_res": d["raft_pair"][:, 2]}
        for nm in ("trk", "att"):
            if f"{nm}_pair" in d:
                sig.update({f"{nm}_samp": d[f"{nm}_pair"][:, 0], f"{nm}_out": d[f"{nm}_pair"][:, 1],
                            f"{nm}_res": d[f"{nm}_pair"][:, 2]})
        for n, (i, j) in enumerate(pairs):
            rows_pair.append({"id": it["id"], "bench": it["bench"], "setting": it["setting"], "group": it["group"],
                              "err": float(perr[n]), **{k: float(v[n]) for k, v in sig.items()}})
        if it.get("depth") is None or a.pair_only:
            continue
        # ---- pixel level
        Dg, Kg, Eg = load_gt(it)
        Hg, Wg = Dg.shape[1:]
        D = d["depth"].astype(np.float32)
        maps = {"conf": -conf, "var": d["u_var"].astype(np.float32)}
        for k in ("raft_px", "raft_ld", "raft_perp"):
            maps[k] = d[k].astype(np.float32)
        maps.update(vera_maps(d))
        has_trk = "trk_px" in d
        from p2b_score import tri_angle, TRI_DEG
        for s in range(S):
            x, y = grid_map(box[s], Hg, Wg)
            pd_ = samp_bil(D[s], x, y)
            m = (Dg[s] > 0) & (pd_ > 0)
            if m.sum() < 100:
                continue
            err, _ = absrel_frame(pd_, Dg[s], m)
            e = err[m]
            orc = sparsification(e, e)
            tri = tri_angle(Dg, Kg, Eg, s)[m] < TRI_DEG
            r = {"id": it["id"], "bench": it["bench"], "setting": it["setting"], "group": it["group"], "frame": s,
                 "absrel": float(e.mean()), "bad10": float((e > 0.1).mean()), "n": int(m.sum())}
            rng = np.random.default_rng(s)
            for k, mp in list(maps.items()) + [("random", None)]:
                u = rng.random(e.shape) if mp is None else samp_nn(mp[s], x, y)[m]
                fm = frame_metrics(e, u, orc)
                r.update({f"{k}:{q}": v for q, v in fm.items() if q != "curve"})
                r[f"{k}:nan_share"] = float(np.isnan(u).mean()) if mp is not None else 0.0
                r[f"{k}:tri_auroc"] = auroc(u, tri)
            rows_px.append(r)
            if has_trk:                                                       # grid evaluation (patch centres)
                gxy = d["grid_xy"][s]; ok = np.isfinite(gxy).all(1)
                gxy = gxy[ok]
                # GT pixel nearest to each grid point
                ug = np.round((gxy[:, 0] + 0.5 - box[s][0]) * Wg / (box[s][2] - box[s][0]) - 0.5).astype(int)
                vg = np.round((gxy[:, 1] + 0.5 - box[s][1]) * Hg / (box[s][3] - box[s][1]) - 0.5).astype(int)
                inb = (ug >= 0) & (ug < Wg) & (vg >= 0) & (vg < Hg)
                ug, vg, gi = ug[inb], vg[inb], np.nonzero(ok)[0][inb]
                mg = m[vg, ug]
                if mg.sum() < 50:
                    continue
                eg = err[vg, ug][mg]
                orc = sparsification(eg, eg)
                rg = {k: r[k] for k in ("id", "bench", "setting", "group", "frame")}
                rg.update(absrel=float(eg.mean()), n=int(mg.sum()))
                for k, mp in maps.items():
                    u = samp_nn(mp[s], gxy[inb, 0], gxy[inb, 1])[mg]
                    rg.update({f"{k}:{q}": v for q, v in frame_metrics(eg, u, orc).items() if q != "curve"})
                for k in [k for k in TRK if k in d]:
                    u = d[k][s][gi][mg]
                    rg.update({f"{k}:{q}": v for q, v in frame_metrics(eg, u, orc).items() if q != "curve"})
                    rg[f"{k}:nan_share"] = float(np.isnan(u).mean())
                rows_grid.append(rg)
        print("  done", it["id"], flush=True)
    rows = {"pixel": rows_px, "grid": rows_grid, "pair": rows_pair}
    if sharded:
        json.dump(rows, open(f"{a.out}.rows{k_}", "w")); return
    json.dump(rows, open(a.out.replace(".json", "_rows.json"), "w"))
    detect_summary(rows, a)


def detect_summary(rows, a):
    out = {"model": a.model, "pixel": summarize_px(rows["pixel"]), "grid": summarize_px(rows["grid"]),
           "pair": summarize_pair(rows["pair"])}
    json.dump(out, open(a.out, "w"), indent=1)
    print_detect(out)


def boot_groups(vals, groups, B=1000, seed=0):
    ug = sorted(set(groups))
    by = {g: np.array([v for v, gg in zip(vals, groups) if gg == g]) for g in ug}
    gm = np.array([np.nanmean(by[g]) for g in ug])
    rng = np.random.default_rng(seed)
    bs = [np.nanmean(gm[rng.integers(0, len(ug), len(ug))]) for _ in range(B)]
    return float(np.nanmean(gm)), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def summarize_px(rows):
    out = {}
    by = defaultdict(list)
    for r in rows:
        by[f"{r['bench']}_{r['setting']}"].append(r)
    for key, rr in by.items():
        ks = [k for k in rr[0] if ":" in k]
        o = {"n_frames": len(rr), "absrel": float(np.mean([r["absrel"] for r in rr]))}
        for k in ks:
            vals = [r.get(k, np.nan) for r in rr]
            o[k] = float(np.nanmean(vals))
            if k.endswith(":auroc10") or k.endswith(":ause"):
                o[k + "_ci"] = boot_groups(vals, [r["group"] for r in rr])[1:]
        out[key] = o
    return out


def summarize_pair(rows):
    out = {}
    by = defaultdict(list)
    for r in rows:
        by[f"{r['bench']}_{r['setting']}"].append(r)
    for key, rr in by.items():
        err = np.array([r["err"] for r in rr])
        o = {"n_pairs": len(rr), "fail5": float((err > 5).mean()), "fail15": float((err > 15).mean())}
        for k in [k for k in rr[0] if k not in ("id", "bench", "setting", "group", "err")]:
            v = np.array([r[k] for r in rr])
            for T in (5, 15):
                o[f"{k}:auroc{T}"] = auroc(v, err > T)
                keep = np.argsort(np.where(np.isnan(v), np.inf, v), kind="mergesort")[:len(v) // 2]
                o[f"{k}:fail{T}_at50"] = float((err[keep] > T).mean())
        out[key] = o
    return out


def print_detect(out):
    for lvl in ("pixel", "grid"):
        for key, o in out[lvl].items():
            print(f"\n[{lvl}] {key} frames={o['n_frames']} AbsRel={o['absrel']:.4f}")
            sigs = sorted({k.split(":")[0] for k in o if ":" in k})
            for s in sigs:
                print(f"  {s:10s} AUROC10 {o.get(s + ':auroc10', np.nan):.3f}  AUROC05 {o.get(s + ':auroc05', np.nan):.3f}  "
                      f"AUSE {o.get(s + ':ause', np.nan):.4f}  risk50 {o.get(s + ':risk50', np.nan):.4f}  "
                      f"nan {o.get(s + ':nan_share', 0):.2f}")
    for key, o in out["pair"].items():
        print(f"\n[pair] {key} pairs={o['n_pairs']} fail>5 {o['fail5']:.3f} fail>15 {o['fail15']:.3f}")
        for s in sorted({k.split(":")[0] for k in o if ":" in k}):
            print(f"  {s:10s} AUROC5 {o[s + ':auroc5']:.3f} AUROC15 {o[s + ':auroc15']:.3f}  fail5@50% {o[s + ':fail5_at50']:.3f} "
                  f"fail15@50% {o[s + ':fail15_at50']:.3f}")


# ----------------------------------------------------------------------------- pose tables

def pair_bins(it):
    """GT parallax angle and overlap of every pair (i<j), both directions averaged."""
    Dg, Kg, Eg = load_gt(it)
    out = []
    for i, j in G.pair_index(len(Dg)):
        a1, o1 = G.pair_parallax(Dg[i], Kg[i], Eg[i], Eg[j], Dg[j], Kg[j])
        a2, o2 = G.pair_parallax(Dg[j], Kg[j], Eg[j], Eg[i], Dg[i], Kg[i])
        out.append((np.nanmean([a1, a2]), np.nanmean([o1, o2])))
    return out


PAR_BINS = [(0, 2), (2, 5), (5, 10), (10, 90)]
OV_BINS = [(0, 0.3), (0.3, 0.6), (0.6, 1.01)]


def cmd_pose(a):
    items = {it["id"]: it for f in a.items for it in json.load(open(f))}
    recs = [json.loads(l) for f in a.ba for l in open(f)]
    recs = [r for r in recs if r["id"] in items]
    bins = {}
    if a.bins:
        cache = a.out.replace(".json", "_bins.json")
        bins = json.load(open(cache)) if os.path.exists(cache) else {}
        for iid, it in items.items():
            if it.get("depth") is not None and iid not in bins:
                bins[iid] = pair_bins(it)
        json.dump(bins, open(cache, "w"))
    by = defaultdict(list)
    for r in recs:
        by[(f"{r['bench']}_{r['setting']}", r["model"], r["source"], r["loss"])].append(r)
    out = {}
    for (bk, m, s, l), rr in sorted(by.items()):
        re = np.concatenate([r["r_err"] for r in rr]); te = np.concatenate([r["t_err"] for r in rr])
        o = {"n_items": len(rr), "n_fail": sum(r["status"] != "ok" for r in rr)}
        for T in (30, 15, 5, 3):
            if rr[0]["bench"] == "co3d":                     # official: per-category pooled AUC, mean over categories
                cats = sorted({r["group"] for r in rr})
                o[f"auc{T}"] = 100 * float(np.mean([G.auc(np.concatenate([r["r_err"] for r in rr if r["group"] == c]),
                                                           np.concatenate([r["t_err"] for r in rr if r["group"] == c]), T)
                                                    for c in cats]))
            else:
                o[f"auc{T}"] = 100 * G.auc(re, te, T)
        o["rot_med"], o["tdir_med"] = float(np.median(re)), float(np.median(te))
        if bins and rr[0]["id"] in bins:
            pb = np.concatenate([np.array(bins[r["id"]])[:, 0] for r in rr])
            ob = np.concatenate([np.array(bins[r["id"]])[:, 1] for r in rr])
            for lo, hi in PAR_BINS:
                mm = (pb >= lo) & (pb < hi)
                if mm.sum():
                    o[f"par{lo}-{hi}"] = {"n": int(mm.sum()), "auc30": 100 * G.auc(re[mm], te[mm], 30),
                                          "auc5": 100 * G.auc(re[mm], te[mm], 5), "tdir_med": float(np.median(te[mm])),
                                          "rot_med": float(np.median(re[mm]))}
            for lo, hi in OV_BINS:
                mm = (ob >= lo) & (ob < hi)
                if mm.sum():
                    o[f"ov{lo}-{hi}"] = {"n": int(mm.sum()), "auc30": 100 * G.auc(re[mm], te[mm], 30),
                                         "auc5": 100 * G.auc(re[mm], te[mm], 5)}
        out[f"{bk}|{m}|{s}|{l}"] = o
    json.dump(out, open(a.out, "w"), indent=1)
    for k, o in out.items():
        extra = "  ".join(f"{b}:{o[b]['auc30']:.1f}/{o[b]['auc5']:.1f}({o[b]['n']})" for b in o if b.startswith("par"))
        print(f"{k:45s} n={o['n_items']:3d} fail={o['n_fail']:2d} AUC30 {o['auc30']:.2f} AUC15 {o['auc15']:.2f} "
              f"AUC5 {o['auc5']:.2f} AUC3 {o['auc3']:.2f} rot {o['rot_med']:.2f} tdir {o['tdir_med']:.2f}  {extra}")


# ----------------------------------------------------------------------------- recon

def recon_metrics(P, Gp, keep, sub=2):
    """P, Gp [N,3] corresponding pred / GT points (all GT-valid pixels); keep [N] bool. Umeyama on kept pixels;
    Acc = kept pred -> all GT; Comp = all GT -> kept pred (means, metres)."""
    from scipy.spatial import cKDTree
    Pk = P[keep]
    c, Rm, t = G.umeyama_sim3(Pk[::sub], Gp[keep][::sub])
    Pk = c * Pk @ Rm.T + t
    acc = cKDTree(Gp[::sub]).query(Pk[::sub], workers=4)[0]
    comp = cKDTree(Pk[::sub]).query(Gp[::sub], workers=4)[0]
    return float(acc.mean()), float(comp.mean()), float(np.median(acc)), float(np.median(comp))


def cmd_recon(a):
    items, sharded, k_ = shard_items(a, [it for f in a.items for it in json.load(open(f)) if it.get("depth") is not None])
    ba = {}
    if a.ba:
        for f in a.ba:
            for l in open(f):
                r = json.loads(l)
                if r["model"] == a.model and r["loss"] in ("l2", "none") and r["status"] == "ok":
                    ba[(r["id"], r["source"])] = r
    rows = []
    for it in items:
        p = os.path.join(a.infer, a.model, it["id"] + ".npz")
        if not os.path.exists(p):
            continue
        d = np.load(p, allow_pickle=True)
        S = int(d["S"]); box = d["box"]
        Dg, Kg, Eg = load_gt(it)
        Hg, Wg = Dg.shape[1:]
        D = d["depth"].astype(np.float64); Pw = d["points"].astype(np.float64)
        maps = {"conf": -d["conf"].astype(np.float32), "var": d["u_var"].astype(np.float32),
                "raft_px": d["raft_px"].astype(np.float32), "raft_ld": d["raft_ld"].astype(np.float32)}
        maps.update(vera_maps(d))
        for nm in ("trk_px", "trk_ld", "att_px", "att_ld"):                  # internal maps: patch grid -> 14x14 blocks
            if nm in d:
                M = np.full((S, 37, 37), np.nan, np.float32)
                for s in range(S):
                    gx = d["grid_xy"][s]; okg = np.isfinite(gx).all(1)
                    ci = np.round((gx[okg] - 6.5) / 14).astype(int)
                    M[s, ci[:, 1], ci[:, 0]] = d[nm][s][okg]
                maps[nm] = np.repeat(np.repeat(M, 14, 1), 14, 2)
        GP, PP, DC, U, ENS = [], [], [], defaultdict(list), []
        xs, ys, ss = [], [], []
        for s in range(S):
            x, y = grid_map(box[s], Hg, Wg)
            m = Dg[s] > 0
            v, u = np.mgrid[0:Hg, 0:Wg]
            Xg = G.cam_to_world(np.stack([u[m], v[m], np.ones(m.sum())], -1) @ np.linalg.inv(Kg[s]).T * Dg[s][m][:, None], Eg[s])
            GP.append(Xg)
            PP.append(samp_bil(Pw[s], x, y)[m])
            xs.append(x[m]); ys.append(y[m]); ss.append(np.full(m.sum(), s))
            for k, mp in maps.items():
                U[k].append(samp_nn(mp[s], x, y)[m])
        GP = np.concatenate(GP); PP = np.concatenate(PP)
        xs, ys, ss = np.concatenate(xs), np.concatenate(ys), np.concatenate(ss)
        U = {k: np.concatenate(v) for k, v in U.items()}

        def depthcam(E, K, depth):
            out = np.zeros((len(xs), 3))
            for s in range(S):
                mm = ss == s
                z = samp_bil(depth[s], xs[mm], ys[mm])
                Xc = np.stack([xs[mm], ys[mm], np.ones(mm.sum())], -1) @ np.linalg.inv(K[s]).T * z[:, None]
                out[mm] = G.cam_to_world(Xc, E[s])
            return out
        DCb = depthcam(d["E"], d["K"], D)
        r0 = {"id": it["id"], "bench": it["bench"], "setting": it["setting"], "group": it["group"]}
        ok = np.isfinite(PP).all(1) & np.isfinite(DCb).all(1)
        for src, P in (("point", PP), ("depthcam", DCb)):
            for k in ["all"] + list(maps):
                for f in ((1.0,) if k == "all" else a.fracs):
                    if k == "all":
                        keep = ok.copy()
                    else:
                        uu = np.where(np.isnan(U[k]), np.inf, U[k])
                        keep = np.zeros(len(uu), bool)
                        keep[np.argsort(uu, kind="mergesort")[:int(f * len(uu))]] = True
                        keep &= ok
                    acc, comp, accm, compm = recon_metrics(P, GP, keep)
                    rows.append({**r0, "src": src, "signal": k, "keep": f, "acc": acc, "comp": comp, "acc_med": accm,
                                 "comp_med": compm})
        if "ens_depth" in d:                                             # reorder ensemble depth (TTA baseline)
            for nm, dep in (("base", D), ("ens", d["ens_depth"].astype(np.float64))):
                errs = []
                for s in range(S):
                    x, y = grid_map(box[s], Hg, Wg); m = Dg[s] > 0
                    pd_ = samp_bil(dep[s], x, y)
                    m &= pd_ > 0
                    errs.append(absrel_frame(pd_, Dg[s], m)[0][m].mean())
                rows.append({**r0, "src": "depth", "signal": nm, "keep": 1.0, "absrel": float(np.mean(errs))})
        for (iid, srcb), r in ba.items():                                 # BA cameras + model depth
            if iid != it["id"] or srcb == "base":
                continue
            Eb = np.array(r["w2c"]); Kb = d["K"].copy()
            if "focal518" in r:
                Kb[:, 0, 0] = Kb[:, 1, 1] = np.array(r["focal518"])
            # BA may change the gauge scale; bring the model depth to it (ratio of camera-centre spreads)
            cb = np.stack([-e[:3, :3].T @ e[:3, 3] for e in Eb]); cm_ = np.stack([-e[:3, :3].T @ e[:3, 3] for e in d["E"]])
            sc = np.linalg.norm(cb - cb.mean(0), axis=1).sum() / max(np.linalg.norm(cm_ - cm_.mean(0), axis=1).sum(), 1e-12)
            P = depthcam(Eb, Kb, D * sc)
            okb = ok & np.isfinite(P).all(1)
            acc, comp, accm, compm = recon_metrics(P, GP, okb)
            rows.append({**r0, "src": f"depthcam_ba_{srcb}", "signal": "all", "keep": 1.0, "acc": acc, "comp": comp,
                         "acc_med": accm, "comp_med": compm})
        print("  done", it["id"], flush=True)
    if sharded:
        json.dump(rows, open(f"{a.out}.rows{k_}", "w")); return
    json.dump(rows, open(a.out.replace(".json", "_rows.json"), "w"))
    recon_summary(rows, a)


def recon_summary(rows, a):
    by = defaultdict(list)
    for r in rows:
        by[(f"{r['bench']}_{r['setting']}", r["src"], r["signal"], r["keep"])].append(r)
    out = {}
    for k, rr in sorted(by.items()):
        o = {"n": len(rr)}
        for q in ("acc", "comp", "acc_med", "comp_med", "absrel"):
            if q in rr[0]:
                o[q] = boot_groups([r[q] for r in rr], [r["group"] for r in rr])
        out["|".join(map(str, k))] = o
        print(f"{'|'.join(map(str, k)):45s} n={len(rr):3d} " + " ".join(f"{q} {o[q][0]:.4f}" for q in o if q != "n"))
    json.dump(out, open(a.out, "w"), indent=1)


def cmd_merge(a):
    """Summaries from the shard row files <out>.rows<k> of detect / recon (kind from the file content)."""
    import glob
    fs = sorted(glob.glob(f"{a.out}.rows*"))
    parts = [json.load(open(f)) for f in fs]
    print("merging", len(fs), "row files")
    if isinstance(parts[0], dict):
        rows = {k: [r for p in parts for r in p[k]] for k in ("pixel", "grid", "pair")}
        json.dump(rows, open(a.out.replace(".json", "_rows.json"), "w"))
        detect_summary(rows, a)
    else:
        rows = [r for p in parts for r in p]
        json.dump(rows, open(a.out.replace(".json", "_rows.json"), "w"))
        recon_summary(rows, a)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["detect", "pose", "recon", "merge"])
    ap.add_argument("--items", nargs="+", default=[]); ap.add_argument("--infer")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--model", default="vggt"); ap.add_argument("--out", required=True)
    ap.add_argument("--ba", nargs="*", default=[]); ap.add_argument("--bins", action="store_true")
    ap.add_argument("--pair_only", action="store_true")
    ap.add_argument("--fracs", type=float, nargs="+", default=[0.9, 0.7, 0.5])
    a = ap.parse_args()
    {"detect": cmd_detect, "pose": cmd_pose, "recon": cmd_recon, "merge": cmd_merge}[a.cmd](a)


if __name__ == "__main__":
    main()
