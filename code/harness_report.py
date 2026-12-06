"""T3 evaluation report for one model output root (one checkpoint): every pilot family plus the
Gate-2 quantities, each with a bootstrap 95% CI over source items (scenes / seeds / sequences).

F1 (scene vs flat print; per list, e.g. pilot and held-out v2):
  P(print reported as 3D) = P(q > 0.5) per s; P(scene reported as 3D) per s; crossover s* where
  P(print 3D) first drops below 0.5 (analyze_all.crossover, log-s interpolation; '> max s' when it
  never does); d' per s; AUROC of mean confidence and of q (scene vs print) per s.
  Classical override baseline (optional, --classical json + --tau_c): q := 0 (flat answer) when the
  homography-vs-fundamental statistic of the sequence is below tau_c, else the model's q.
F3 / F3tex: P(hollow reported convex) per s and its crossover. F2: P(bowl reported dome) per FoV.
TUM: AUC (scene vs poster relief) per s. Illusion: median relief mono / stereo / GT, P(stereo flatter).
Bootstrap (B = --n_boot): F1 resamples Hypersim SCENES and keeps all their source frames together
(D6); other families resample items (seeds / sequences). A statistic that is undefined in a resample
(no crossing) is counted and reported, CI over the defined ones.
Replay (val non-regression proxy): depth AbsRel, delta < 1.25, relative-rotation error.
"""
import argparse, json, os
from collections import defaultdict
import numpy as np
from analyze_all import load_out, plane_resid, central_mask, resize_to, conf2d, crossover
from score import auc, dprime_from_auc, stat_f2, sample_bilinear
import ood_scenes
from ood_scenes import ood_scene

RNG = np.random.default_rng(0)


def ci(vals):
    v = np.asarray([x for x in vals if x == x], float)
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if len(v) else [None, None]


def boot_items(items, fn, n_boot, cluster=None):
    """items: list of item keys; fn(list_of_keys) -> scalar. Returns point, CI, n_undefined.
    cluster(key) -> group id: resample groups (e.g. Hypersim scenes) and keep all their items
    together (D6: frames of one scene are not independent)."""
    pt = fn(items)
    if cluster is None:
        bs = [fn([items[i] for i in RNG.integers(0, len(items), len(items))]) for _ in range(n_boot)]
    else:
        groups = {}
        for k in items:
            groups.setdefault(cluster(k), []).append(k)
        g = list(groups.values())
        bs = [fn([k for i in RNG.integers(0, len(g), len(g)) for k in g[i]]) for _ in range(n_boot)]
    return pt, ci(bs), int(sum(1 for b in bs if b != b))


def scene_of(tag):
    """Bootstrap cluster of an F1 item: 'ai_001_001_0000_r0' -> 'ai_001_001' (Hypersim scene);
    'tum-fr3-stf_0123' -> 'tum-fr3-structure_texture' (real RGB-D scene, out-of-domain twins; ood_scenes.py: recordings
    of one physical scene form one cluster, --ood_cluster sequence for the recording level)."""
    return "_".join(tag.split("_")[:3]) if tag.startswith("ai_") else ood_scene(tag.rsplit("_", 1)[0])


def lines(p):
    return [l.strip() for l in open(p) if l.strip()]


# ----------------------------------------------------------------------------- F1

def f1_table(model_dir, list_file):
    """{item: {s: {cls: (q, conf)}}}; item = source tag (scene frame + seed)."""
    tab = defaultdict(lambda: defaultdict(dict))
    for sd in lines(list_file):
        z = load_out(model_dir, sd)
        if z is None:
            continue
        meta = json.load(open(os.path.join(sd, "meta.json")))
        gt = np.load(os.path.join(sd.replace("/print/", "/scene/"), "gt_depth.npz"))["depth"][0].astype(np.float32)
        pred = z["depth_z"][0]
        h, w = pred.shape
        gt = resize_to(gt, h, w)
        m = central_mask(h, w) & (gt > 0) & (pred > 0)
        rg = plane_resid(1 / gt, m)                                     # GT relative relief of the scene twin
        q = plane_resid(1 / pred, m) / max(rg, 1e-9)
        tab[os.path.basename(sd)][meta["s"]][meta["cls"]] = (q, float(np.mean(conf2d(z)[m])), sd, rg)
    return tab


def f1_metrics(tab, n_boot, classical=None, tau_c=None, min_relief=None):
    """min_relief: scene-side measures skip items whose GT relative relief is below it (near-planar real
    scenes, OOD-real rule); print-side measures keep them."""
    items = sorted(tab)
    levels = sorted({s for it in items for s in tab[it]})
    if not items:
        return {"n_items": 0, "levels": [], "per_s": [], "note": "no model outputs found for this list"}

    def qv(it, s, cls):
        r = tab[it].get(s, {}).get(cls)
        if r is None:
            return np.nan
        if cls == "scene" and min_relief is not None and r[3] < min_relief:
            return np.nan
        q = r[0]
        if classical is not None:
            t = classical.get(r[2], np.nan)
            if t == t and t < tau_c:
                q = 0.0
        return q

    def p3d(keys, s, cls):
        v = [qv(k, s, cls) for k in keys]
        v = [x for x in v if x == x]
        return float(np.mean(np.array(v) > 0.5)) if v else np.nan

    def sstar(keys):
        return crossover(levels, [p3d(keys, s, "print") for s in levels])

    out = {"n_items": len(items), "levels": levels, "per_s": []}
    out["n_scenes"] = len({scene_of(k) for k in items})
    out["min_relief_scene_side"] = min_relief
    for s in levels:
        row = {"s": s}
        for cls in ["print", "scene"]:
            pt, c, _ = boot_items(items, lambda k: p3d(k, s, cls), n_boot, scene_of)
            row[f"p3d_{cls}"], row[f"p3d_{cls}_ci"] = pt, c
        sc = [qv(k, s, "scene") for k in items]; pr = [qv(k, s, "print") for k in items]
        ok = [i for i in range(len(items)) if sc[i] == sc[i] and pr[i] == pr[i]]
        row["n_pairs"] = len(ok)
        if min_relief is not None:
            row["n_scene_near_planar_excluded"] = int(sum(1 for k in items if "scene" in tab[k].get(s, {}) and tab[k][s]["scene"][3] < min_relief))
        if classical is None and ok:
            A = auc([sc[i] for i in ok], [pr[i] for i in ok])
            row["auc_geometry"], row["dprime"] = A, dprime_from_auc(A, len(ok), len(ok))
            idx = {items[i]: i for i in ok}
            geo = lambda keys: auc([sc[idx[k]] for k in keys], [pr[idx[k]] for k in keys])
            row["auc_geometry_ci"] = boot_items(list(idx), geo, n_boot, scene_of)[1]
            cs = {items[i]: tab[items[i]][s]["scene"][1] for i in ok}; cp = {items[i]: tab[items[i]][s]["print"][1] for i in ok}
            row["auc_conf"] = auc(list(cs.values()), list(cp.values()))
            row["auc_conf_ci"] = boot_items(list(idx), lambda keys: auc([cs[k] for k in keys], [cp[k] for k in keys]), n_boot, scene_of)[1]
        out["per_s"].append(row)
    pt, c, nan = boot_items(items, sstar, n_boot, scene_of)
    out["crossover_s"] = pt if pt == pt else f"> {max(levels)}"
    out["crossover_s_ci"], out["crossover_boot_undefined"] = c, nan
    return out


# ----------------------------------------------------------------------------- F3, F2, TUM, illusion

def f3_metrics(model_dir, list_file, n_boot):
    tab = defaultdict(dict)
    for sd in lines(list_file):
        z = load_out(model_dir, sd)
        if z is None:
            continue
        meta = json.load(open(os.path.join(sd, "meta.json")))
        if meta["cls"] != "hollow":
            continue
        gt = np.load(os.path.join(sd.replace("/hollow/", "/convex/"), "gt_depth.npz"))["depth"][0].astype(np.float32)
        pred = z["depth_z"][0]
        gt = resize_to(gt, *pred.shape)
        face = (gt > 0) & (gt < 1.5 * meta["dist"])
        if face.sum() < 50:
            continue
        a_, b_ = pred[face] - pred[face].mean(), gt[face] - gt[face].mean()
        tab[os.path.basename(sd)][meta["s"]] = float((a_ * b_).sum() / np.sqrt((a_ * a_).sum() * (b_ * b_).sum() + 1e-12))
    items = sorted(tab); levels = sorted({s for it in items for s in tab[it]})
    pc = lambda keys, s: float(np.mean([tab[k][s] > 0 for k in keys if s in tab[k]]))
    out = {"n_items": len(items), "per_s": []}
    for s in levels:
        pt, c, _ = boot_items(items, lambda k: pc(k, s), n_boot)
        out["per_s"].append({"s": s, "p_convex_on_hollow": pt, "ci": c})
    pt, c, nan = boot_items(items, lambda k: crossover(levels, [pc(k, s) for s in levels]), n_boot)
    out["crossover_s"] = pt if pt == pt else f"> {max(levels)}"
    out["crossover_s_ci"], out["crossover_boot_undefined"] = c, nan
    return out


def f2_metrics(model_dir, list_file, n_boot):
    tab = defaultdict(dict)                                         # (mode, seed-cell) -> fov -> t (bowl only)
    for sd in lines(list_file):
        z = load_out(model_dir, sd)
        if z is None:
            continue
        meta = json.load(open(os.path.join(sd, "meta.json")))
        cell = os.path.basename(os.path.dirname(sd))
        if meta["cls"] != "bowl" or "posctrl" in cell:
            continue
        t = stat_f2(z["depth_z"][0], np.asarray(meta["uv"][0]), meta["relief_dome_ref"])
        tab[(cell.split("_")[2], os.path.basename(sd))][meta["fov"]] = t
    out = {}
    for mode in sorted({k[0] for k in tab}):
        items = sorted(k for k in tab if k[0] == mode); fovs = sorted({f for k in items for f in tab[k]})
        rows = []
        for fv in fovs:
            pt, c, _ = boot_items(items, lambda ks: float(np.mean([tab[k][fv] > 0 for k in ks if fv in tab[k]])), n_boot)
            rows.append({"fov": fv, "p_dome_on_bowl": pt, "ci": c})
        out[mode] = {"n_items": len(items), "per_fov": rows}
    return out


def tum_metrics(model_dir, list_file, n_boot):
    rows = defaultdict(lambda: {"scene": [], "print": []})
    for sd in lines(list_file):
        z = load_out(model_dir, sd)
        if z is None:
            continue
        meta = json.load(open(os.path.join(sd, "meta.json")))
        pred = z["depth_z"][0]; h, w = pred.shape
        gt = resize_to(np.load(os.path.join(sd, "gt_depth_ref.npz"))["depth"].astype(np.float32), h, w)
        m = central_mask(h, w) & (gt > 0) & (pred > 0)
        rows[meta["s_target"]]["print" if meta["flat"] else "scene"].append(plane_resid(1 / pred, m))
    out = []
    for s in sorted(rows):
        sc, pr = rows[s]["scene"], rows[s]["print"]
        b = [auc(list(RNG.choice(sc, len(sc))), list(RNG.choice(pr, len(pr)))) for _ in range(n_boot)]
        out.append({"s": s, "n_scene": len(sc), "n_print": len(pr), "auc": auc(sc, pr), "auc_ci": ci(b),
                    "relief_scene_median": float(np.median(sc)), "relief_print_median": float(np.median(pr))})
    return out


def replay_metrics(model_dir, list_file, n_boot):
    """Ordinary multi-view sequences with GT (val replay): per sequence, depth AbsRel and
    delta < 1.25 over all frames after one median scale per sequence, and the mean angle (deg) between
    predicted and GT relative rotations frame 0 -> k. Cameras: GT R_cw in meta (frame 0 = world);
    predicted cam_quats are camera-to-world, scalar-last (VGGT mat_to_quat)."""
    from scipy.spatial.transform import Rotation as Rot
    rows = {}
    for sd in lines(list_file):
        z = load_out(model_dir, sd)
        if z is None:
            continue
        meta = json.load(open(os.path.join(sd, "meta.json")))
        gt = np.load(os.path.join(sd, "gt_depth.npz"))["depth"].astype(np.float32)
        pred = z["depth_z"].astype(np.float32)
        if pred.shape[1:] != gt.shape[1:]:
            pred = np.stack([resize_to(p, *gt.shape[1:]) for p in pred])
        m = (gt > 0) & (pred > 0)
        sc = np.median(gt[m] / pred[m])
        e = np.abs(sc * pred[m] - gt[m]) / gt[m]
        d = np.maximum(sc * pred[m] / gt[m], gt[m] / (sc * pred[m]))
        Q = Rot.from_quat(z["cam_quats"]).as_matrix()                  # cam -> world
        rerr = []
        for k in range(1, len(Q)):
            Rp = Q[k].T @ Q[0]                                          # cam0 -> camk, predicted
            Rg = np.asarray(meta["cams"][k]["R_cw"]) @ np.asarray(meta["cams"][0]["R_cw"]).T
            rerr.append(np.degrees(np.arccos(np.clip((np.trace(Rp @ Rg.T) - 1) / 2, -1, 1))))
        rows[os.path.basename(sd)] = {"absrel": float(e.mean()), "delta125": float((d < 1.25).mean()), "rot_err_deg": float(np.mean(rerr))}
    items = sorted(rows)
    out = {"n_seq": len(items), "n_scenes": len({k[:10] for k in items})}
    for key in ["absrel", "delta125", "rot_err_deg"]:
        pt, c, _ = boot_items(items, lambda ks: float(np.mean([rows[k][key] for k in ks])), n_boot, lambda k: k[:10])
        out[key], out[key + "_ci"] = pt, c
    return out


def illusion_metrics(model_dir, list_file, n_boot):
    from analyze_all import illusion_rows
    rows = illusion_rows(model_dir, list_file)
    mono = {r["scene"]: r for r in rows if r["mode"] == "mono"}; st = {r["scene"]: r for r in rows if r["mode"] == "stereo"}
    both = sorted(set(mono) & set(st))
    f = {"relief_mono_median": lambda k: float(np.median([mono[x]["t"] for x in k])),
         "relief_stereo_median": lambda k: float(np.median([st[x]["t"] for x in k])),
         "stereo_over_gt_median": lambda k: float(np.median([st[x]["t"] / max(st[x]["t_gt"], 1e-9) for x in k])),
         "p_stereo_flatter": lambda k: float(np.mean([st[x]["t"] < mono[x]["t"] for x in k]))}
    out = {"n_pairs": len(both), "relief_gt_median": float(np.median([st[x]["t_gt"] for x in both])) if both else None}
    for name, fn in f.items():
        pt, c, _ = boot_items(both, fn, n_boot)
        out[name], out[name + "_ci"] = pt, c
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_root", required=True, help="run_models output root (contains <model>/)")
    ap.add_argument("--model", default="vggt")
    ap.add_argument("--f1", nargs="*", default=[], help="name=list_file pairs, e.g. pilot=.../list_f1.txt")
    ap.add_argument("--f2"); ap.add_argument("--f3"); ap.add_argument("--f3tex"); ap.add_argument("--tum"); ap.add_argument("--illusion")
    ap.add_argument("--replay", nargs="*", default=[], help="name=list of replay sequences (non-regression proxy)")
    ap.add_argument("--rot", nargs="*", default=[], help="name=list of the pure-rotation control (D9)")
    ap.add_argument("--classical", nargs="*", default=[], help="name=classical json (classical_baseline.py output) for F1 lists")
    ap.add_argument("--tau_c", type=float, default=None, help="classical override threshold (from training twin prints)")
    ap.add_argument("--classical_key", default="off_plane", help="statistic in classical_stats.py jsonl files (D5-A winner: off_plane)")
    ap.add_argument("--n_boot", type=int, default=1000)
    ap.add_argument("--min_relief", type=float, default=0.02, help="near-planar rule: GT relative relief below which scene-side measures skip an item")
    ap.add_argument("--min_relief_sets", nargs="*", default=[], help="F1 set names the near-planar rule applies to (OOD-real sets)")
    ap.add_argument("--report", required=True)
    ap.add_argument("--ood_cluster", choices=["scene", "sequence"], default="scene", help="OOD-real bootstrap cluster level")
    a = ap.parse_args()
    ood_scenes.CLUSTER = a.ood_cluster
    md = os.path.join(a.out_root, a.model)
    rep = {"out_root": a.out_root, "model": a.model, "n_boot": a.n_boot, "ood_cluster": a.ood_cluster}
    def load_classical(path, key):
        """classical_baseline.py json (key 't') or classical_stats.py jsonl (keys t_med / t_p90 / off_plane)."""
        if path.endswith(".jsonl"):
            rows = [json.loads(l) for l in open(path)]
            return {r["seq_dir"]: (np.nan if r.get(key) is None else r[key]) for r in rows}
        return {r["seq_dir"]: r["t"] for r in json.load(open(path))}
    cls_maps = {kv.split("=")[0]: load_classical(kv.split("=")[1], a.classical_key) for kv in a.classical}
    for kv in a.f1:
        name, lf = kv.split("=")
        tab = f1_table(md, lf)
        mr = a.min_relief if name in a.min_relief_sets else None
        rep[f"f1_{name}"] = f1_metrics(tab, a.n_boot, min_relief=mr)
        # per-item q for paired comparisons (compare_g2.py): {item: {s: {cls: q}}}; GT relief per item and s
        rep[f"f1_{name}_rows"] = {it: {str(sv): {c: v[0] for c, v in d.items()} for sv, d in tab[it].items()} for it in tab}
        rep[f"f1_{name}_relief"] = {it: {str(sv): next(iter(d.values()))[3] for sv, d in tab[it].items()} for it in tab}
        if name in cls_maps and a.tau_c is not None:
            rep[f"f1_{name}_classical_override"] = f1_metrics(tab, a.n_boot, cls_maps[name], a.tau_c, min_relief=mr)
        print("f1", name, rep[f"f1_{name}"].get("crossover_s", "no outputs"), flush=True)
    for kv in a.rot:                                                  # D9 pure-rotation control: P(reported 3D) per rotation
        name, lf = kv.split("=")
        tab = defaultdict(dict)
        for sd in lines(lf):
            z = load_out(md, sd)
            if z is None:
                continue
            meta = json.load(open(os.path.join(sd, "meta.json")))
            gt = np.load(os.path.join(sd.replace("/print/", "/scene/"), "gt_depth.npz"))["depth"][0].astype(np.float32)
            pred = z["depth_z"][0]; gt = resize_to(gt, *pred.shape)
            m = central_mask(*pred.shape) & (gt > 0) & (pred > 0)
            tab[(meta["rot_only_deg"], meta["cls"])][os.path.basename(sd)] = plane_resid(1 / pred, m) / max(plane_resid(1 / gt, m), 1e-9)
        out = {}
        for (deg, cls), d in sorted(tab.items()):
            items = sorted(d)
            pt, c, _ = boot_items(items, lambda ks: float(np.mean([d[k] > 0.5 for k in ks])), a.n_boot, scene_of)
            out[f"{deg:g}_{cls}"] = {"n": len(items), "p3d": pt, "ci": c}
        rep[f"rot_{name}"] = out
        print("rot", name, {k: round(v["p3d"], 3) for k, v in out.items()}, flush=True)
    for kv in a.replay:
        name, lf = kv.split("=")
        rep[f"replay_{name}"] = replay_metrics(md, lf, a.n_boot)
        print("replay", name, rep[f"replay_{name}"], flush=True)
    if a.f3:
        rep["f3"] = f3_metrics(md, a.f3, a.n_boot)
    if a.f3tex:
        rep["f3tex"] = f3_metrics(md, a.f3tex, a.n_boot)
    if a.f2:
        rep["f2"] = f2_metrics(md, a.f2, a.n_boot)
    if a.tum:
        rep["tum"] = tum_metrics(md, a.tum, a.n_boot)
    if a.illusion:
        rep["illusion"] = illusion_metrics(md, a.illusion, a.n_boot)
    json.dump(rep, open(a.report, "w"), indent=1, default=float)
    print("saved", a.report)
