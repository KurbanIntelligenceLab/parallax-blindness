"""F8 evaluation of the full-sequence RBA-select output (rba_fullseq.py) against the model: per-item rows, then tables.

ood     OOD v2 test twins (decision-free fields of rba_sel4_raw: TUM / ETH3D, processed and raw copies; the items of the base
        harness report, as rba_test_eval.py). Per item and frame k = 0..V-1, base (the model) and output (rba_fullseq when
        the frozen rule fires, else the model):
          q_k       harness relief: relative plane residual of the inverse depth over the central 80 % (GT > 0, pred > 0) over
                    the scene twin's GT relief of the same frame (q_0 is the harness q); "3D" when q_k > 0.5;
          AbsRel, delta < 1.25 per frame against the item's own GT depth (print: its plane; scene: sensor depth), one median
                    scale per sequence over all frames (eval_nonreg.depth_metrics); "all frames" = the mean over frames;
          cameras   per pair 0 -> k, rotation angle and translation-direction angle against GT (refine_mc.pose_error): the
                    model's relative cameras vs the output's (rba_cams_rel); focal |f / f_GT - 1| (model: mean over frames;
                    RBA: the shared focal); the saved free-fit pose errors (ra_pose_err) for reference.
ntex    TUM fr3 nostructure_texture windows of A6 (real frames with sensor depth and GT poses): the same quantities; q with
        the A6 floor q = r / max(r_GT, 0.02) (flat GT).
dvi     3DVI stereo and multi-view (A6): frame-0 AbsRel / delta < 1.25 against the L515 disparity (depth ~ 1 / disparity,
        median scale on frame 0), over the crop and inside the illusion mask; relief ratio inside the mask (A6); stereo
        camera error against the rectified rig (R = I, translation along -x: disparity > 0, so the right camera is at +x).
summary tables with paired scene-cluster bootstraps (2000 draws, percentile 95 %) from the row files.
Usage:  f8_eval.py ood  --dec_dir D --full_dir F --base_report J --out rows.jsonl [--shard i --n_shards n]
        f8_eval.py ntex --list L --dec_dir D --full_dir F --out rows.jsonl
        f8_eval.py dvi  --list L --dec_dir D --full_dir F --out rows.jsonl
        f8_eval.py summary --rows a.jsonl b.jsonl ... --out tables.json
"""
import argparse, glob, json, os, sys
import numpy as np
import rba_fullseq as fsq
from a6_common import plane_resid, central_mask, rule_record

S = "<scratch_root>"
FLOOR = 0.02


CLAMP = 5e5                                       # relief_depth writes 1 / max(rho, 1e-6) = 1e6 where the plane's inverse depth is <= 1e-6


def depth_metrics(pred, gt, valid):
    """eval_nonreg.depth_metrics (one median scale for the frame set, per-view AbsRel / delta), per view as well. Diagnostics (not
    pre-registered): per view the pixels at the relief_depth clamp (plane's horizon inside the frame), the median relative error,
    and AbsRel without the clamped pixels."""
    s = np.median(gt[valid]) / np.median(pred[valid])
    absrel, d125, med, nc, ncl = [], [], [], [], []
    for p, g, m in zip(pred, gt, valid):
        ncl.append(int(np.sum(p >= CLAMP)))
        if m.sum() == 0:
            absrel.append(np.nan); d125.append(np.nan); med.append(np.nan); nc.append(np.nan); continue
        keep = p[m] < CLAMP
        p, g = s * p[m].astype(np.float64), g[m].astype(np.float64)
        r = np.maximum(p / g, g / p); e = np.abs(p - g) / g
        absrel.append(float(np.mean(e))); d125.append(float(np.mean(r < 1.25))); med.append(float(np.median(e)))
        nc.append(float(np.mean(e[keep])) if keep.any() else np.nan)
    return {"absrel": absrel, "d125": d125, "absrel_all": float(np.nanmean(absrel)), "d125_all": float(np.nanmean(d125)),
            "absrel_med": med, "absrel_med_all": float(np.nanmean(med)), "absrel_noclamp": nc,
            "absrel_noclamp_all": float(np.nanmean(nc)), "n_clamp": ncl}


def pose_err(R, t, Rg, tg):                       # refine_mc.pose_error (copied: refine_mc loads torch)
    er = np.degrees(np.arccos(np.clip((np.trace(R @ Rg.T) - 1) / 2, -1, 1)))
    if np.linalg.norm(t) < 1e-12 or np.linalg.norm(tg) < 1e-12:
        return float(er), float("nan")
    return float(er), float(np.degrees(np.arccos(np.clip(t @ tg / np.linalg.norm(t) / np.linalg.norm(tg), -1, 1))))


def rel_out(z, zo):
    """Relative cameras 0 -> k of the output: rba_cams_rel when switched, else the model's."""
    import cv2
    if zo is not None and int(zo.get("rba_fullseq", 0)) == 1:
        return [(cv2.Rodrigues(c[:3].reshape(3, 1))[0], c[3:]) for c in np.asarray(zo["rba_cams_rel"], np.float64)]
    return fsq.model_rel_cams(z)


def relief_q(pred, gt_scene, floor):
    """(r_pred, r_gt, q) of one frame with the harness mask; floor = 1e-9 (harness q) or 0.02 (A6 flat-scene q)."""
    h, w = pred.shape
    m = central_mask(h, w) & (gt_scene > 0) & (pred > 0)
    if m.sum() < 100:
        return float("nan"), float("nan"), float("nan")
    with np.errstate(divide="ignore"):
        rg = plane_resid(1.0 / gt_scene, m); r = plane_resid(1.0 / pred, m)
    return r, rg, r / max(rg, floor)


def load_out(full_dir, f_dec, z):
    """The output npz of a switched sequence (checked: frame 0 equals rba_apply's flat frame 0 bit for bit), or None."""
    if not fsq.decide(z):
        return None, False
    fo = os.path.join(full_dir, os.path.basename(f_dec))
    assert os.path.exists(fo), f"switched sequence without a full-sequence output: {fo}"
    zo = dict(np.load(fo, allow_pickle=True))
    ok0 = fsq.sha1(zo["depth_z"][0]) == fsq.sha1(fsq.flat_frame0(z))
    return zo, ok0


def seq_metrics(z, zo, gt_own, gt_scene, cams_gt, f_gt, floor):
    """Per-frame relief / depth / camera quantities of base and output for one twin-layout sequence."""
    V = z["depth_z"].shape[0]
    Db = z["depth_z"].astype(np.float64)
    Do = zo["depth_z"].astype(np.float64) if zo is not None else Db
    row = {"V": V}
    for tag, D in (("b", Db), ("o", Do)):
        rq = [relief_q(D[k], gt_scene[k], floor) for k in range(V)]
        row[f"r_{tag}"] = [x[0] for x in rq]; row[f"q_{tag}"] = [x[2] for x in rq]
        if tag == "b":
            row["r_gt"] = [x[1] for x in rq]
        valid = gt_own > 1e-4
        dm = depth_metrics(D, gt_own, valid)
        row[f"absrel_{tag}"] = dm["absrel"]; row[f"d125_{tag}"] = dm["d125"]
        row[f"absrel_all_{tag}"] = dm["absrel_all"]; row[f"d125_all_{tag}"] = dm["d125_all"]
        row[f"absrel_med_all_{tag}"] = dm["absrel_med_all"]; row[f"absrel_noclamp_all_{tag}"] = dm["absrel_noclamp_all"]
        row[f"n_clamp_{tag}"] = dm["n_clamp"]
    if cams_gt is not None:
        for tag, rel in (("b", fsq.model_rel_cams(z)), ("o", rel_out(z, zo))):
            pe = [pose_err(R, t, np.asarray(cams_gt[k + 1]["R_cw"], float), np.asarray(cams_gt[k + 1]["t_cw"], float))
                  for k, (R, t) in enumerate(rel)]
            row[f"rot_{tag}"] = [p[0] for p in pe]; row[f"tdir_{tag}"] = [p[1] for p in pe]
    if f_gt is not None:
        row["ferr_b"] = float(np.mean(np.abs(np.asarray(z["focal_px"], float) / f_gt - 1)))
        row["ferr_o"] = (abs(float(zo["focal_px"][0]) / f_gt - 1) if zo is not None else row["ferr_b"])
    if "ra_pose_err" in z:
        pe = np.asarray(z["ra_pose_err"], float)
        row["rot_free"], row["tdir_free"] = pe[:, 1].tolist(), pe[:, 2].tolist()
    return row


def meta_cams(meta):
    """GT cameras of a twin's meta.json (a list, or its string form in some sets, as refine_ba reads it)."""
    import ast
    c = meta.get("cams")
    return None if c is None else (c if isinstance(c, list) else ast.literal_eval(c))


def diag_summary(zo):
    d = json.loads(str(zo["rba_fs_diag"]))
    out = {"med_px": [f.get("med_px") for f in d["frames"]], "n_miss": [f.get("n_miss") for f in d["frames"]],
           "fit": [f.get("fit") for f in d["frames"]], "side": [f.get("side") for f in d["frames"]],
           "cost_out": d.get("out_cost_per_res_sub"), "cost_saved": d.get("saved_cost_per_res")}
    if "refit" in d:
        rf = d["refit"]
        out.update(refit_cost=rf["cost_per_res"], refit_dfs=rf["fs"] / rf["saved"][2] - 1,
                   refit_rot=max(rf["rot_vs_out_deg"]), refit_tdir=float(np.nanmax(rf["tdir_vs_out_deg"])))
    return out


# ----------------------------------------------------------------------------- OOD v2 twins

def ood_rows(a):
    from ood_scenes import ood_scene
    rep = json.load(open(a.base_report))
    rows_rep = {k[3:-5]: v for k, v in rep.items() if k.startswith("f1_ood") and k.endswith("_rows")}
    rel_rep = {k[3:-7]: v for k, v in rep.items() if k.startswith("f1_ood") and k.endswith("_relief")}
    files = sorted(glob.glob(os.path.join(a.dec_dir, "*f1_ood_v2*.npz")))[a.shard::a.n_shards]
    out = open(a.out, "w"); n = 0
    for f in files:
        z = dict(np.load(f, allow_pickle=True))
        sd = str(z["seq_dir"]).rstrip("/")
        item = os.path.basename(sd); src = "tum" if item.startswith("tum-") else "eth"
        st = f"ood{src}" + ("" if "/f1_ood_v2_rn/" in sd else "_raw")
        if st not in rows_rep or item not in rows_rep[st]:
            continue
        meta = json.load(open(os.path.join(sd, "meta.json")))
        key = next((k for k in rows_rep[st][item] if abs(float(k) - meta["s"]) < 1e-9), None)
        if key is None or meta["cls"] not in rows_rep[st][item][key]:
            continue
        zo, ok0 = load_out(a.full_dir, f, z)
        gt_own = np.load(os.path.join(sd, "gt_depth.npz"))["depth"].astype(np.float32)
        gt_scene = gt_own if meta["cls"] == "scene" else \
            np.load(os.path.join(sd.replace("/print/", "/scene/"), "gt_depth.npz"))["depth"].astype(np.float32)
        r = {"set": st, "item": item, "scene": ood_scene(item.rsplit("_", 1)[0]), "s": float(key), "cls": meta["cls"],
             "q_rep": float(rows_rep[st][item][key][meta["cls"]]), "rel": float(rel_rep[st][item][key]), "file": os.path.basename(f)}
        r.update(rule_record(z)); r["switch"] = bool(fsq.decide(z))
        r.update(seq_metrics(z, zo, gt_own, gt_scene, meta_cams(meta), float(meta["K"][0][0]), 1e-9))
        if zo is not None:
            r["frame0_ok"] = bool(ok0); r["diag"] = diag_summary(zo)
        out.write(json.dumps(r) + "\n"); n += 1
    out.close()
    print(f"[f8_eval] ood shard {a.shard}/{a.n_shards}: {n} rows -> {a.out}", flush=True)


# ----------------------------------------------------------------------------- A6 windows: TUM floors, 3DVI

def ntex_rows(a):
    lst = [l.strip() for l in open(a.list) if l.strip()]
    out = open(a.out, "w"); n = 0
    for sd in lst:
        f = os.path.join(a.dec_dir, fsq_key(sd) + ".npz")
        if not os.path.exists(f):
            continue
        z = dict(np.load(f, allow_pickle=True))
        meta = json.load(open(os.path.join(sd, "meta.json")))
        zo, ok0 = load_out(a.full_dir, f, z)
        gt = np.load(os.path.join(sd, "gt_depth.npz"))["depth"].astype(np.float32)
        r = {"set": a.tag, "item": os.path.basename(sd.rstrip("/")), "src": meta.get("src_scene", ""), "s": float(meta["s"]),
             "s_ach": float(meta.get("s_achieved", meta["s"])), "file": os.path.basename(f)}
        r.update(rule_record(z)); r["switch"] = bool(fsq.decide(z))
        r.update(seq_metrics(z, zo, gt, gt, meta_cams(meta), float(meta["K"][0][0]), FLOOR))
        if zo is not None:
            r["frame0_ok"] = bool(ok0); r["diag"] = diag_summary(zo)
        out.write(json.dumps(r) + "\n"); n += 1
    out.close()
    print(f"[f8_eval] ntex {a.tag}: {n} rows -> {a.out}", flush=True)


def fsq_key(sd):
    return sd.rstrip("/").replace("/", "__")[-180:]


def dvi_rows(a, fcal=1543.5):
    import cv2
    lst = [l.strip() for l in open(a.list) if l.strip()]
    out = open(a.out, "w"); n = 0
    for sd in lst:
        f = os.path.join(a.dec_dir, fsq_key(sd) + ".npz")
        if not os.path.exists(f):
            continue
        z = dict(np.load(f, allow_pickle=True))
        meta = json.load(open(os.path.join(sd, "meta.json"))); g = np.load(os.path.join(sd, "gt.npz"))
        zo, ok0 = load_out(a.full_dir, f, z)
        h, w = z["depth_z"].shape[1:]
        mask = cv2.resize(g["mask"].astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST) > 0.5
        disp = cv2.resize(g["disp"].astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST).astype(np.float64)
        gtd = np.where(disp > 0, 1.0 / np.maximum(disp, 1e-9), 0.0)          # depth up to scale
        r = {"set": a.tag, "item": os.path.basename(sd.rstrip("/")), "scene": meta["scene"], "cat": meta["category"],
             "mode": meta["mode"], "mask_frac": meta["mask_frac"],
             "s": (meta["median_disp_px"] or 0) / fcal if meta["mode"] == "stereo" else float("nan"), "file": os.path.basename(f)}
        r.update(rule_record(z)); r["switch"] = bool(fsq.decide(z))
        for tag, D in (("b", z["depth_z"][0]), ("o", zo["depth_z"][0] if zo is not None else z["depth_z"][0])):
            D = D.astype(np.float64)
            for reg, m in (("crop", gtd > 0), ("mask", (gtd > 0) & mask)):
                if m.sum() < 100:
                    r[f"absrel_{reg}_{tag}"] = r[f"d125_{reg}_{tag}"] = float("nan"); continue
                dm = depth_metrics(D[None], gtd[None], m[None])
                r[f"absrel_{reg}_{tag}"], r[f"d125_{reg}_{tag}"] = dm["absrel"][0], dm["d125"][0]
                r[f"absrel_med_{reg}_{tag}"], r[f"absrel_noclamp_{reg}_{tag}"] = dm["absrel_med"][0], dm["absrel_noclamp"][0]
            r[f"n_clamp_{tag}"] = int(np.sum(D >= CLAMP))
            mm = mask & (disp > 0) & (D > 0)
            if mm.sum() >= 100:
                r[f"relief_mask_{tag}"] = plane_resid(1.0 / D, mm)
                if tag == "b":
                    r["relief_mask_gt"] = plane_resid(disp, mm)
        if meta["mode"] == "stereo":                     # rectified rig: R = I, right camera at +x, x_R = x_L - (b, 0, 0)
            for tag, rel in (("b", fsq.model_rel_cams(z)), ("o", rel_out(z, zo))):
                R, t = rel[0]
                r[f"rot_{tag}"], r[f"tdir_{tag}"] = pose_err(R, t, np.eye(3), np.array([-1.0, 0.0, 0.0]))
        if zo is not None:
            r["frame0_ok"] = bool(ok0); r["diag"] = diag_summary(zo)
        out.write(json.dumps(r) + "\n"); n += 1
    out.close()
    print(f"[f8_eval] dvi {a.tag}: {n} rows -> {a.out}", flush=True)


# ----------------------------------------------------------------------------- tables

def boot_paired(x, y, groups, n_boot=2000, seed=0):
    """Mean of y - x (paired) and its percentile 95 % interval, resampling clusters (rba_test_eval's cluster-sum bootstrap)."""
    x, y, g = np.asarray(x, float), np.asarray(y, float), np.asarray(groups)
    keep = ~(np.isnan(x) | np.isnan(y))
    x, y, g = x[keep], y[keep], g[keep]
    if len(x) == 0:
        return {"n": 0}
    ug = sorted(set(g.tolist())); C = len(ug); cid = np.array([ug.index(v) for v in g])
    n_c = np.bincount(cid, minlength=C).astype(float)
    sx, sy = np.bincount(cid, weights=x, minlength=C), np.bincount(cid, weights=y, minlength=C)
    draws = np.random.default_rng(seed).integers(0, C, size=(n_boot, C))
    N = n_c[draws].sum(1); D = (sy[draws].sum(1) - sx[draws].sum(1)) / np.maximum(N, 1)
    lo, hi = np.percentile(D[N > 0], [2.5, 97.5])
    return {"n": int(len(x)), "n_clusters": C, "base": float(x.mean()), "out": float(y.mean()), "diff": float(y.mean() - x.mean()),
            "ci": [float(lo), float(hi)], "base_median": float(np.median(x)), "out_median": float(np.median(y))}


def p3(q):
    return float(q > 0.5) if q == q else float("nan")


def item_mean(v):
    v = np.asarray([np.nan if x is None else x for x in (v if isinstance(v, (list, tuple)) else [v])], float)
    return float(np.nanmean(v)) if np.any(~np.isnan(v)) else float("nan")


def summary(a):
    rows = [json.loads(l) for f in a.rows for l in open(f) if l.strip()]
    res = {"n_rows": len(rows), "sets": {}}
    for st in sorted({r["set"] for r in rows}):
        R = [r for r in rows if r["set"] == st]
        cl = (lambda r: r["scene"]) if "scene" in R[0] else (lambda r: r["item"])
        d = {"n": len(R), "n_switch": int(sum(r["switch"] for r in R)),
             "outcomes": {o: int(sum(r["outcome"] == o for r in R)) for o in sorted({r["outcome"] for r in R})},
             "frame0_ok": [int(sum(r.get("frame0_ok", False) for r in R if r["switch"])), int(sum(r["switch"] for r in R))]}
        sw = [r for r in R if r["switch"]]
        if sw and "diag" in sw[0]:
            dg = [r["diag"] for r in sw]
            flat = lambda k: [x for g in dg for x in (g.get(k) or []) if x is not None]
            d["diag"] = {"med_px_median": float(np.median(flat("med_px"))) if flat("med_px") else None,
                         "med_px_p90": float(np.percentile(flat("med_px"), 90)) if flat("med_px") else None,
                         "n_miss_total": int(sum(flat("n_miss"))), "model_kept_frames": int(sum(1 for x in flat("fit") if x == "model_kept")),
                         "cost_out_median": float(np.median([g["cost_out"] for g in dg])), "cost_saved_median": float(np.median([g["cost_saved"] for g in dg])),
                         "refit_rot_p90": float(np.percentile([g["refit_rot"] for g in dg if "refit_rot" in g], 90)) if any("refit_rot" in g for g in dg) else None,
                         "refit_tdir_median": float(np.nanmedian([g["refit_tdir"] for g in dg if "refit_tdir" in g])) if any("refit_tdir" in g for g in dg) else None,
                         "refit_dfs_median_abs": float(np.median(np.abs([g["refit_dfs"] for g in dg if "refit_dfs" in g]))) if any("refit_dfs" in g for g in dg) else None,
                         "side_min": float(min(flat("side"))) if flat("side") else None}
        groups = {}
        if "cls" in R[0]:
            for c in ("print", "scene"):
                keep = (lambda r, c=c: r["cls"] == c and (c == "print" or r["rel"] >= FLOOR))
                groups[f"{c}_s>0"] = [r for r in R if keep(r) and r["s"] > 0]
                groups[f"{c}_s>=0.04"] = [r for r in R if keep(r) and r["s"] >= 0.04]
                for s in sorted({r["s"] for r in R}):
                    groups[f"{c}_s={s:g}"] = [r for r in R if keep(r) and r["s"] == s]
        elif "mode" in R[0]:
            groups = {"all": R}
            for c in sorted({r["cat"] for r in R}):
                groups[f"cat={c}"] = [r for r in R if r["cat"] == c]
        else:
            groups = {"s>0": [r for r in R if r["s"] > 0], "s=0": [r for r in R if r["s"] == 0], "all": R}
            for s in sorted({r["s"] for r in R}):
                groups[f"s={s:g}"] = [r for r in R if r["s"] == s]
        d["groups"] = {}
        for gname, G in groups.items():
            if not G:
                continue
            e = {"n": len(G), "n_switch": int(sum(r["switch"] for r in G))}
            F = [r for r in G if r["switch"]]
            cg = [cl(r) for r in G]; cf = [cl(r) for r in F]
            if "q_b" in G[0]:
                V = max(r["V"] for r in G)
                e["p3d_frames"] = {"base": [float(np.mean([r["q_b"][k] > 0.5 for r in G if k < r["V"] and r["q_b"][k] == r["q_b"][k]])) for k in range(V)],
                                   "out": [float(np.mean([r["q_o"][k] > 0.5 for r in G if k < r["V"] and r["q_o"][k] == r["q_o"][k]])) for k in range(V)]}
                e["p3d_frames_switched_base"] = [float(np.mean([r["q_b"][k] > 0.5 for r in F if k < r["V"]])) if F else None for k in range(V)]
                e["q0_matches_report"] = float(np.mean([abs(r["q_b"][0] - r["q_rep"]) < 1e-6 * max(1, abs(r["q_rep"])) for r in G])) if "q_rep" in G[0] else None
                for k in range(V):
                    e[f"p3d_f{k}_paired"] = boot_paired([p3(r["q_b"][k]) for r in G], [p3(r["q_o"][k]) for r in G], cg)
                e["absrel_all"] = boot_paired([r["absrel_all_b"] for r in G], [r["absrel_all_o"] for r in G], cg)
                e["d125_all"] = boot_paired([r["d125_all_b"] for r in G], [r["d125_all_o"] for r in G], cg)
                if F:
                    e["absrel_all_switched"] = boot_paired([r["absrel_all_b"] for r in F], [r["absrel_all_o"] for r in F], cf)
                    e["d125_all_switched"] = boot_paired([r["d125_all_b"] for r in F], [r["d125_all_o"] for r in F], cf)
                    if "absrel_med_all_b" in F[0]:
                        e["absrel_med_all_switched"] = boot_paired([r["absrel_med_all_b"] for r in F], [r["absrel_med_all_o"] for r in F], cf)
                        e["absrel_noclamp_all_switched"] = boot_paired([r["absrel_noclamp_all_b"] for r in F], [r["absrel_noclamp_all_o"] for r in F], cf)
                        e["switched_with_clamp"] = [int(sum(any(x > 0 for x in r["n_clamp_o"]) for r in F)), len(F)]
                        e["switched_clamp_frames"] = [int(sum(r["n_clamp_o"][k] > 0 for r in F)) for k in range(V)]
                    e["absrel_frames_switched"] = {"base": [item_mean([r["absrel_b"][k] for r in F if k < r["V"]]) for k in range(V)],
                                                   "out": [item_mean([r["absrel_o"][k] for r in F if k < r["V"]]) for k in range(V)]}
            if "rot_b" in G[0]:
                for sub, H, ch in (("switched", F, cf), ("all", G, cg)):
                    if not H:
                        continue
                    e[f"rot_{sub}"] = boot_paired([item_mean(r["rot_b"]) for r in H], [item_mean(r["rot_o"]) for r in H], ch)
                    e[f"tdir_{sub}"] = boot_paired([item_mean(r["tdir_b"]) for r in H], [item_mean(r["tdir_o"]) for r in H], ch)
                    if "ferr_b" in H[0]:
                        e[f"ferr_{sub}"] = boot_paired([r["ferr_b"] for r in H], [r["ferr_o"] for r in H], ch)
                    if sub == "switched" and "rot_free" in H[0]:
                        e["rot_free_switched"] = boot_paired([item_mean(r["rot_b"]) for r in H], [item_mean(r["rot_free"]) for r in H], ch)
                        e["tdir_free_switched"] = boot_paired([item_mean(r["tdir_b"]) for r in H], [item_mean(r["tdir_free"]) for r in H], ch)
            if "absrel_crop_b" in G[0]:
                for reg in ("crop", "mask"):
                    e[f"absrel_{reg}"] = boot_paired([r[f"absrel_{reg}_b"] for r in G], [r[f"absrel_{reg}_o"] for r in G], cg)
                    e[f"d125_{reg}"] = boot_paired([r[f"d125_{reg}_b"] for r in G], [r[f"d125_{reg}_o"] for r in G], cg)
                    if F:
                        e[f"absrel_{reg}_switched"] = boot_paired([r[f"absrel_{reg}_b"] for r in F], [r[f"absrel_{reg}_o"] for r in F], cf)
                        e[f"d125_{reg}_switched"] = boot_paired([r[f"d125_{reg}_b"] for r in F], [r[f"d125_{reg}_o"] for r in F], cf)
                        if f"absrel_med_{reg}_b" in F[0]:
                            e[f"absrel_med_{reg}_switched"] = boot_paired([r[f"absrel_med_{reg}_b"] for r in F], [r[f"absrel_med_{reg}_o"] for r in F], cf)
                            e[f"absrel_noclamp_{reg}_switched"] = boot_paired([r[f"absrel_noclamp_{reg}_b"] for r in F], [r[f"absrel_noclamp_{reg}_o"] for r in F], cf)
                if F and "n_clamp_o" in F[0]:
                    e["switched_with_clamp"] = [int(sum(r["n_clamp_o"] > 0 for r in F)), len(F)]
                rr = [(r["relief_mask_b"] / max(r["relief_mask_gt"], 1e-9), r["relief_mask_o"] / max(r["relief_mask_gt"], 1e-9))
                      for r in G if "relief_mask_gt" in r and "relief_mask_o" in r]
                if rr:
                    e["relief_ratio_median"] = [float(np.median([x[0] for x in rr])), float(np.median([x[1] for x in rr]))]
            e["outcomes"] = {o: int(sum(r["outcome"] == o for r in G)) for o in sorted({r["outcome"] for r in G})}
            d["groups"][gname] = e
        res["sets"][st] = d
    json.dump(res, open(a.out, "w"), indent=1)
    print(f"[f8_eval] summary {len(rows)} rows -> {a.out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["ood", "ntex", "dvi", "summary"])
    ap.add_argument("--dec_dir"); ap.add_argument("--full_dir"); ap.add_argument("--base_report"); ap.add_argument("--list")
    ap.add_argument("--tag", default=None); ap.add_argument("--out", required=True); ap.add_argument("--rows", nargs="*")
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--n_shards", type=int, default=1)
    a = ap.parse_args()
    {"ood": ood_rows, "ntex": ntex_rows, "dvi": dvi_rows, "summary": summary}[a.cmd](a)


if __name__ == "__main__":
    main()
