"""Offline evaluation of the region-level RBA-select (A1; rba_region.py) together with the frozen whole-frame rule
(RBA-select, ops/LOG.md 23 Oct 03:30), on the OOD-real twins and the A1 region twins (gen_region_twins.py).

Composite output per sequence: if the whole-frame rule fires (gate, LR0 > 5000 >= LR-1 ordering, max 3x3 gain < 0.3), the
whole frame is flat, exactly as now; otherwise every segment that the segment rule selects is flat and every other pixel
keeps the model's depth. Segment rule (theta = tau, lam_max, P, A_min): the sequence's own translation gate is open, the
segment covers >= A_min of the frame, the flat plane fits it (median residual <= 1.5 px), its deviance D > tau, the model
claims >= P px of parallax there (lam 1 vs lam 0), and the free gain and every voting sub-cell gain are < lam_max.
Scores (exact, from the output depth; harness conventions, analyze_all.plane_resid / central_mask):
  twins    q = relief of the prediction / GT relief of the scene twin in the central mask; 3D when q > 0.5. Scene side only
           where GT relief >= 0.02 (near-planar rule).
  region   poster q_p = prediction relief / depicted-scene relief inside the picture (frame-0 mask eroded 3 px);
           remainder q_r = prediction relief / GT relief in the central mask minus the picture (dilated 3 px), only where
           the remainder's GT relief >= 0.02 and it covers >= 5% of the frame; flattened shares of both.
Modes:
  collect SET_NAME KIND LIST BASE_DIR WF_DIR SEG_DIR OUT_JSON   per-sequence records for the whole rule grid
  dev DEV_TWINS_JSON DEV_REGION_JSON OUT_JSON                  the pre-registered selection on dev (LOG.md, 23 Oct)
  test TEST_TWINS_JSON TEST_REGION_JSON PICK_JSON OUT_JSON      the frozen rule on test; paired scene-cluster bootstrap
"""
import glob, itertools, json, os, sys
from multiprocessing import Pool
import numpy as np
import cv2
from analyze_all import plane_resid, central_mask
from ood_scenes import ood_scene
from rba_region import SEG_COLS, flat_depth

CI = {k: i for i, k in enumerate(SEG_COLS)}
TAUS = [0, 100, 300, 1000, 3000, 10000, 30000, 100000]
LAMS = [0.3, 0.5]
PS = [0, 1, 2, 3]
AMINS = [0.02, 0.05]
GRID = list(itertools.product(TAUS, LAMS, PS, AMINS))
FIT_PX = 1.5


def key_of(sd):
    return sd.rstrip("/").replace("/", "__")[-180:]


def wf_fire(w):
    if w is None or "rba_hyp" not in w:
        return False
    h = w["rba_hyp"]; rg = w["rba_regions"]; ok = rg[:, 1] >= 100
    rmax = float(np.max(rg[ok, 0])) if ok.any() else np.nan
    return bool(int(w["rba_gate"]) and h[5] > 5000 and h[5] >= h[6] and rmax == rmax and rmax < 0.3)


def seg_select(sg, theta, hw):
    """Segment ids (0-based) that the segment rule theta selects."""
    tau, lam_max, P, amin = theta
    if sg is None or not int(sg["seg_gate"]):
        return ()
    st = sg["seg_stats"]
    out = []
    for j in range(len(st)):
        s = st[j]
        D, ms, lf, msl = s[CI["D"]], s[CI["med_res0"]], s[CI["lam_free"]], s[CI["max_sub_lam"]]
        if not (np.isfinite(D) and np.isfinite(msl) and np.isfinite(lf)):
            continue
        if (s[CI["area_px"]] >= amin * hw and ms <= FIT_PX and D > tau and s[CI["delta_px"]] >= P and lf < lam_max and msl < lam_max):
            out.append(j)
    return tuple(out)


def twin_metrics(pred, gt, flat):
    h, w = pred.shape
    m = central_mask(h, w) & (gt > 0) & (pred > 0)
    rg = plane_resid(1 / np.where(gt > 0, gt, 1), m)
    return {"q": float(plane_resid(1 / pred, m) / max(rg, 1e-9)), "rel": float(rg), "flat_share": float(flat[m].mean())}


def region_metrics(pred, gtd, flat):
    h, w = pred.shape
    g0 = gtd["depth"][0].astype(np.float32); pm = gtd["poster_mask"][0]; dd = gtd["depicted"].astype(np.float32)
    k7 = np.ones((7, 7), np.uint8)
    pe = cv2.erode(pm.astype(np.uint8), k7) > 0
    cm = central_mask(h, w)
    Mp = pe & cm & (dd > 0) & (pred > 0)
    Mr = cm & (g0 > 0) & ~(cv2.dilate(pm.astype(np.uint8), k7) > 0) & (pred > 0)
    out = {"n_p": int(Mp.sum()), "n_r": int(Mr.sum())}
    if Mp.sum() >= 500:
        rd = plane_resid(1 / np.where(dd > 0, dd, 1), Mp)
        out.update(rd=float(rd), q_p=float(plane_resid(1 / pred, Mp) / max(rd, 1e-9)), fp=float(flat[pe].mean()))
    if Mr.sum() >= 0.05 * h * w:
        rr = plane_resid(1 / np.where(g0 > 0, g0, 1), Mr)
        out.update(rr=float(rr), q_r=float(plane_resid(1 / pred, Mr) / max(rr, 1e-9)), fr=float(flat[Mr].mean()))
    return out


_A = None


def _collect_one(sd):
    set_name, kind, base_dir, wf_dir, seg_dir = _A
    k = key_of(sd)
    fb = os.path.join(base_dir, k + ".npz")
    if not os.path.exists(fb):
        return None
    z = np.load(fb, allow_pickle=True)                                 # lazy: only the fields used are decompressed
    fw = os.path.join(wf_dir, k + ".npz"); fs_ = os.path.join(seg_dir, k + ".npz")
    w = np.load(fw, allow_pickle=True) if os.path.exists(fw) else None
    sg = np.load(fs_, allow_pickle=True) if os.path.exists(fs_) else None
    meta = json.load(open(os.path.join(sd, "meta.json")))
    item = os.path.basename(sd.rstrip("/")); rec = item.rsplit("_", 1)[0]
    pred0 = z["depth_z"][0].astype(np.float32); h, w_ = pred0.shape
    rec_ = dict(set=set_name, kind=kind, sd=sd, item=item, rec=rec, scene=ood_scene(rec), s=float(meta["s"]),
                cls=meta.get("cls"), variant=meta.get("region", {}).get("variant"), area_frac=meta.get("region", {}).get("area_frac"),
                has_wf=w is not None, has_seg=sg is not None, wf=wf_fire(w), seg_gate=int(sg["seg_gate"]) if sg is not None else 0,
                n_seg=int(len(sg["seg_stats"])) if sg is not None else 0)
    if kind == "twin":
        gsd = sd.replace("/print/", "/scene/")
        gt = np.load(os.path.join(gsd, "gt_depth.npz"))["depth"][0].astype(np.float32)
        metric = lambda pred, flat: twin_metrics(pred, gt, flat)
    else:
        gtd = np.load(os.path.join(sd, "gt_depth.npz"))
        metric = lambda pred, flat: region_metrics(pred, gtd, flat)
    rec_["base"] = metric(pred0, np.zeros((h, w_), bool))
    rec_["wf_m"] = metric(np.ones((h, w_), np.float32), np.ones((h, w_), bool))   # a flat frame: every relief is 0
    subsets, rules = {(): rec_["base"]}, []
    for th in GRID:
        sub = seg_select(sg, th, h * w_)
        if sub not in subsets:
            lab = sg["seg_labels"]
            pred = flat_depth(z, sg["seg_stats"], float(sg["seg_fs"]), lab, sub)
            subsets[sub] = metric(pred, np.isin(lab, np.array(sub) + 1))
        rules.append(list(sub))
    keys = list(subsets)
    rec_["subsets"] = [subsets[s] for s in keys]
    rec_["rule_sub"] = [keys.index(tuple(r)) for r in rules]
    if sg is not None:
        rec_["seg"] = [{c: float(v) for c, v in zip(SEG_COLS, row)} for row in sg["seg_stats"]]
    return rec_


def collect(set_name, kind, lst, base_dir, wf_dir, seg_dir, out):
    global _A
    _A = (set_name, kind, base_dir, wf_dir, seg_dir)
    seqs = [l.strip() for l in open(lst) if l.strip()]
    with Pool(int(os.environ.get("SLURM_CPUS_PER_TASK", "8"))) as p:
        recs = [r for r in p.map(_collect_one, seqs, chunksize=16) if r is not None]
    json.dump({"set": set_name, "kind": kind, "grid": GRID, "recs": recs}, open(out, "w"))
    print(f"[collect] {set_name} {kind}: {len(recs)} / {len(seqs)}; with wf {sum(r['has_wf'] for r in recs)}, with seg {sum(r['has_seg'] for r in recs)}")


# ----------------------------------------------------------------------------- composite metrics

def comp(r, i):
    """Metrics of record r under rule index i (None = base, -1 = whole-frame rule only)."""
    if i is None:
        return r["base"]
    if r["wf"]:
        return r["wf_m"]
    if i == -1:
        return r["base"]
    return r["subsets"][r["rule_sub"][i]]


def twin_table(R, i):
    """{s: [print P3D, n, scene P3D (rel >= 0.02), n]} for twin records."""
    out = {}
    for s in sorted({r["s"] for r in R}):
        pr = [comp(r, i)["q"] > 0.5 for r in R if r["s"] == s and r["cls"] == "print"]
        sc = [comp(r, i)["q"] > 0.5 for r in R if r["s"] == s and r["cls"] == "scene" and r["base"]["rel"] >= 0.02]
        out[s] = [float(np.mean(pr)) if pr else None, len(pr), float(np.mean(sc)) if sc else None, len(sc)]
    return out


def scene_drop(R, i, ref=None):
    """Pooled (s > 0) and worst-level (s > 0, >= 30 scenes) drop of scene P(3D) vs ref (None = base)."""
    b, t = twin_table(R, ref), twin_table(R, i)
    pos = [s for s in b if s > 0 and b[s][3] > 0]
    n = sum(b[s][3] for s in pos)
    pooled = sum((b[s][2] - t[s][2]) * b[s][3] for s in pos) / max(n, 1)
    worst = max([b[s][2] - t[s][2] for s in pos if b[s][3] >= 30] or [0.0])
    return float(pooled), float(worst)


def region_vals(R, i, field, s_min=None, s_eq=None, variants=None):
    out = []
    for r in R:
        if (s_min is not None and r["s"] < s_min) or (s_eq is not None and r["s"] != s_eq):
            continue
        if variants is not None and r["variant"] not in variants:
            continue
        m = comp(r, i)
        if field == "poster3d" and "q_p" in r["base"] and r["base"]["rd"] >= 0.02:
            out.append((r, float(m["q_p"] > 0.5)))
        elif field == "poster_flat" and "q_p" in r["base"] and r["base"]["rd"] >= 0.02:
            out.append((r, float(m.get("fp", 0.0) >= 0.5)))
        elif field == "rem3d" and "q_r" in r["base"] and r["base"]["rr"] >= 0.02:
            out.append((r, float(m["q_r"] > 0.5)))
        elif field == "rem_flat_share" and "q_r" in r["base"]:
            out.append((r, float(m.get("fr", 0.0))))
    return out


def mean_of(v):
    return float(np.mean([x for _, x in v])) if v else None


def rem_drop(R, i):
    pos = sorted({r["s"] for r in R if r["s"] > 0})
    num = den = 0.0
    for s in pos:
        b = region_vals(R, None, "rem3d", s_eq=s); t = region_vals(R, i, "rem3d", s_eq=s)
        if b:
            num += (mean_of(b) - mean_of(t)) * len(b); den += len(b)
    return num / max(den, 1)


def paired_boot(va, vb, n_boot=2000, seed=0):
    """Mean difference a - b over matched records, CI from resampling scene clusters."""
    keys = {id(r): x for r, x in vb}
    pairs = [(r["scene"], x, keys[id(r)]) for r, x in va if id(r) in keys]
    if not pairs:
        return None
    scenes = sorted({p[0] for p in pairs}); C = len(scenes); cid = np.array([scenes.index(p[0]) for p in pairs])
    a = np.array([p[1] for p in pairs]); b = np.array([p[2] for p in pairs])
    n_c = np.bincount(cid, minlength=C).astype(float); sa = np.bincount(cid, weights=a, minlength=C); sb = np.bincount(cid, weights=b, minlength=C)
    draws = np.random.default_rng(seed).integers(0, C, size=(n_boot, C))
    N = n_c[draws].sum(1); D = (sa[draws].sum(1) - sb[draws].sum(1)) / np.maximum(N, 1)
    lo, hi = np.percentile(D[N > 0], [2.5, 97.5])
    return {"a": float(a.mean()), "b": float(b.mean()), "diff": float(a.mean() - b.mean()), "ci": [float(lo), float(hi)],
            "n": len(pairs), "n_scenes": C}


def boot_mean(v, n_boot=2000, seed=0):
    if not v:
        return None
    scenes = sorted({r["scene"] for r, _ in v}); C = len(scenes); cid = np.array([scenes.index(r["scene"]) for r, _ in v])
    x = np.array([x for _, x in v]); n_c = np.bincount(cid, minlength=C).astype(float); sx = np.bincount(cid, weights=x, minlength=C)
    draws = np.random.default_rng(seed).integers(0, C, size=(n_boot, C))
    N = n_c[draws].sum(1); M = sx[draws].sum(1) / np.maximum(N, 1)
    lo, hi = np.percentile(M[N > 0], [2.5, 97.5])
    return [float(x.mean()), float(lo), float(hi), len(x), C]


# ----------------------------------------------------------------------------- dev selection and test

def dev(tw_json, rg_json, out):
    T = json.load(open(tw_json))["recs"]; G = json.load(open(rg_json))["recs"]
    T = [r for r in T if r["has_seg"] and r["has_wf"]]; G = [r for r in G if r["has_seg"] and r["has_wf"]]
    print(f"[dev] twins {len(T)}, region twins {len(G)}")
    rows = []
    for i, th in enumerate(GRID):
        pooled, worst = scene_drop(T, i)
        rd = rem_drop(G, i)
        pst = mean_of(region_vals(G, i, "poster3d", s_min=0.04))
        rows.append(dict(i=i, theta=th, scene_drop_pooled=pooled, scene_drop_worst=worst, rem_drop=rd, poster3d=pst,
                         ok=pooled <= 0.02 and worst <= 0.05 and rd <= 0.02))
    base = dict(scene=scene_drop(T, -1), poster3d_wf=mean_of(region_vals(G, -1, "poster3d", s_min=0.04)),
                poster3d_base=mean_of(region_vals(G, None, "poster3d", s_min=0.04)), rem_drop_wf=rem_drop(G, -1))
    ok = [r for r in rows if r["ok"]]
    pick = min(ok, key=lambda r: (r["poster3d"], r["scene_drop_pooled"], -r["theta"][0])) if ok else None
    print(f"whole-frame rule only: scene drop pooled/worst {base['scene'][0]:+.3f}/{base['scene'][1]:+.3f}, poster P3D s>=0.04 "
          f"base {base['poster3d_base']:.3f} -> wf {base['poster3d_wf']:.3f}, remainder drop {base['rem_drop_wf']:+.3f}")
    for r in sorted(rows, key=lambda r: r["poster3d"])[:25]:
        print(f"  theta={r['theta']} scene {r['scene_drop_pooled']:+.3f}/{r['scene_drop_worst']:+.3f} rem {r['rem_drop']:+.3f} poster {r['poster3d']:.3f} {'OK' if r['ok'] else ''}")
    print("PICK:", pick)
    res = {"rows": rows, "reference": base, "pick": pick}
    if pick is not None:
        i = pick["i"]
        res["dev_tables"] = report(T, G, i)
    json.dump(res, open(out, "w"), indent=1, default=float)


def report(T, G, i):
    """Per-s tables for base / whole-frame rule / composite (rule i) on one twin set and one region set."""
    out = {"twins": {nm: twin_table(T, j) for nm, j in (("base", None), ("wf", -1), ("comp", i))}, "region": {}}
    levels = sorted({r["s"] for r in G})
    variants = sorted({r["variant"] for r in G})
    for nm, j in (("base", None), ("wf", -1), ("comp", i)):
        tab = {}
        for s in levels:
            tab[s] = {f: mean_of(region_vals(G, j, f, s_eq=s)) for f in ("poster3d", "poster_flat", "rem3d", "rem_flat_share")}
            tab[s]["n_poster"] = len(region_vals(G, j, "poster3d", s_eq=s)); tab[s]["n_rem"] = len(region_vals(G, j, "rem3d", s_eq=s))
        out["region"][nm] = tab
        out["region"][nm + "_by_variant_s>=0.04"] = {v: {f: mean_of(region_vals(G, j, f, s_min=0.04, variants=[v]))
                                                       for f in ("poster3d", "poster_flat", "rem3d", "rem_flat_share")} for v in variants}
    return out


def test(tw_json, rg_json, pick_json, out):
    T = json.load(open(tw_json))["recs"]; G = json.load(open(rg_json))["recs"]
    pk = json.load(open(pick_json))["pick"]
    i = GRID.index(tuple(pk["theta"]))
    res = {"theta": pk["theta"], "sets": {}}
    for st in ("tum", "eth"):
        Ts = [r for r in T if r["rec"].startswith(st + "-") and r["has_wf"] and r["has_seg"]]
        Gs = [r for r in G if r["rec"].startswith(st + "-") and r["has_wf"] and r["has_seg"]]
        e = {"n_twins": len(Ts), "n_region": len(Gs), "tables": report(Ts, Gs, i)}
        e["scene_drop_vs_base"] = {"wf": scene_drop(Ts, -1), "comp": scene_drop(Ts, i)}
        e["scene_drop_comp_vs_wf"] = scene_drop(Ts, i, ref=-1)
        sc = lambda j: [(r, float(comp(r, j)["q"] > 0.5)) for r in Ts if r["cls"] == "scene" and r["s"] > 0 and r["base"]["rel"] >= 0.02]
        pr = lambda j: [(r, float(comp(r, j)["q"] > 0.5)) for r in Ts if r["cls"] == "print" and r["s"] >= 0.04]
        e["paired"] = {"scenes_s>0_comp-wf": paired_boot(sc(i), sc(-1)), "scenes_s>0_comp-base": paired_boot(sc(i), sc(None)),
                       "prints_s>=0.04_comp-wf": paired_boot(pr(i), pr(-1)),
                       "poster3d_s>=0.04_comp-wf": paired_boot(region_vals(Gs, i, "poster3d", s_min=0.04), region_vals(Gs, -1, "poster3d", s_min=0.04)),
                       "poster3d_s>=0.04_comp-base": paired_boot(region_vals(Gs, i, "poster3d", s_min=0.04), region_vals(Gs, None, "poster3d", s_min=0.04)),
                       "rem3d_s>0_comp-base": paired_boot(region_vals(Gs, i, "rem3d", s_min=1e-9), region_vals(Gs, None, "rem3d", s_min=1e-9)),
                       "rem3d_s>0_wf-base": paired_boot(region_vals(Gs, -1, "rem3d", s_min=1e-9), region_vals(Gs, None, "rem3d", s_min=1e-9))}
        e["per_s_poster3d_comp-wf"] = {s: paired_boot(region_vals(Gs, i, "poster3d", s_eq=s), region_vals(Gs, -1, "poster3d", s_eq=s))
                                      for s in sorted({r["s"] for r in Gs})}
        e["per_s_poster_flat_comp"] = {s: boot_mean(region_vals(Gs, i, "poster_flat", s_eq=s)) for s in sorted({r["s"] for r in Gs})}
        e["per_s_rem_flat_share_comp"] = {s: boot_mean(region_vals(Gs, i, "rem_flat_share", s_eq=s)) for s in sorted({r["s"] for r in Gs})}
        res["sets"][st] = e
        p = e["paired"]
        print(f"== {st}: twins {len(Ts)}, region {len(Gs)}")
        for k, v in p.items():
            if v:
                print(f"  {k:30s} {v['a']:.3f} vs {v['b']:.3f}  diff {v['diff']:+.3f} [{v['ci'][0]:+.3f}, {v['ci'][1]:+.3f}]  n={v['n']} scenes={v['n_scenes']}")
        print(f"  scene drop vs base wf {e['scene_drop_vs_base']['wf']}, comp {e['scene_drop_vs_base']['comp']}; comp vs wf {e['scene_drop_comp_vs_wf']}")
    json.dump(res, open(out, "w"), indent=1, default=float)


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "collect":
        collect(*sys.argv[2:9])
    elif mode == "dev":
        dev(*sys.argv[2:5])
    elif mode == "test":
        test(*sys.argv[2:6])
