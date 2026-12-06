"""T5b analysis: F3 controls (upright / inverted / non-face / ICT identities) and the second pixel-
noise level (F1 held-out v2, F2 dots, F3 texture-only), per model, with bootstrap 95% CIs.

F3 (any list; texture-only or shaded): item = one seed (one convex + one hollow sequence). Statistic
t = corr(predicted frame-0 depth, convex GT depth) on the object pixels of the convex GT (as
harness_report.f3_metrics / analyze_all.f3_rows); t > 0 = convex answer.
  per s : P(hollow reported convex), P(convex reported convex), d' = sqrt2 Phi^-1(AUC(t_convex, t_hollow))
          (score.dprime_from_auc; capped at 2.90 for n = 25), each with an item-bootstrap CI (the two
          sequences of a seed are resampled together);
  s*    : crossover where P(convex | hollow) first drops below 0.5 (analyze_all.crossover, log-s
          interpolation); '> max s' when it never does; CI over the resamples where it is defined
          (the number of undefined resamples is reported);
  area  : mean over the 7 levels of P(convex | hollow) (always defined; 1 = never flips);
  paired contrasts ref vs other: seeds give the same cameras, lights and noise fields in every
          condition, so seed indices are resampled jointly: delta area (ref - other) and
          delta log10 s* (over resamples where both are defined).
F1 (noise): harness_report.f1_metrics (Hypersim-scene bootstrap, D6) + the d' = 1 threshold s with CI.
F2 (noise; dots): item = seed; per FoV P(bowl reported dome) and d' (dome vs bowl, pairs kept
          together), crossover FoV (P(dome | bowl) < 0.5) and d' = 1 threshold FoV with CIs.
"""
import argparse, json, os, re
from collections import defaultdict
import numpy as np
from analyze_all import load_out, resize_to, crossover
from harness_report import f1_table, f1_metrics, scene_of, lines, ci
from score import auc, dprime_from_auc, threshold_at, stat_f2


def boot(items, fn, n_boot, seed=0, cluster=None):
    rng = np.random.default_rng(seed)
    pt = fn(items)
    if cluster is None:
        bs = [fn([items[i] for i in rng.integers(0, len(items), len(items))]) for _ in range(n_boot)]
    else:
        groups = {}
        for k in items:
            groups.setdefault(cluster(k), []).append(k)
        g = list(groups.values())
        bs = [fn([k for i in rng.integers(0, len(g), len(g)) for k in g[i]]) for _ in range(n_boot)]
    return pt, ci(bs), int(sum(1 for b in bs if b != b))


def seed_of(item):
    return int(re.search(r"r(\d+)$", item).group(1))


# ----------------------------------------------------------------------------- F3

def f3_table(model_dir, list_file):
    """{item: {s: {cls: t}}}"""
    tab = defaultdict(lambda: defaultdict(dict))
    for sd in lines(list_file):
        z = load_out(model_dir, sd)
        if z is None:
            continue
        meta = json.load(open(os.path.join(sd, "meta.json")))
        gt = np.load(os.path.join(sd.replace("/hollow/", "/convex/"), "gt_depth.npz"))["depth"][0].astype(np.float32)
        pred = z["depth_z"][0]
        gt = resize_to(gt, *pred.shape)
        obj = (gt > 0) & (gt < 1.5 * meta["dist"])
        if obj.sum() < 50:
            continue
        a_, b_ = pred[obj] - pred[obj].mean(), gt[obj] - gt[obj].mean()
        tab[os.path.basename(sd)][meta["s"]][meta["cls"]] = float((a_ * b_).sum() / np.sqrt((a_ * a_).sum() * (b_ * b_).sum() + 1e-12))
    return tab


def _pc(tab, keys, s, cls):
    v = [tab[k][s][cls] > 0 for k in keys if cls in tab[k].get(s, {})]
    return float(np.mean(v)) if v else np.nan


def _dp(tab, keys, s):
    ok = [k for k in keys if len(tab[k].get(s, {})) == 2]
    if len(ok) < 2:
        return np.nan
    return dprime_from_auc(auc([tab[k][s]["convex"] for k in ok], [tab[k][s]["hollow"] for k in ok]), len(ok), len(ok))


def f3_summary(tab, n_boot):
    items = sorted(tab); levels = sorted({s for it in items for s in tab[it]})
    sstar = lambda ks: crossover(levels, [_pc(tab, ks, s, "hollow") for s in levels])
    area = lambda ks: float(np.nanmean([_pc(tab, ks, s, "hollow") for s in levels]))
    out = {"n_items": len(items), "levels": levels, "per_s": []}
    for s in levels:
        row = {"s": s, "n_hollow": sum(1 for k in items if "hollow" in tab[k].get(s, {}))}
        for name, fn in [("p_convex_on_hollow", lambda ks: _pc(tab, ks, s, "hollow")),
                         ("p_convex_on_convex", lambda ks: _pc(tab, ks, s, "convex")),
                         ("dprime", lambda ks: _dp(tab, ks, s))]:
            pt, c, _ = boot(items, fn, n_boot)
            row[name], row[name + "_ci"] = pt, c
        row["t_hollow_median"] = float(np.median([tab[k][s]["hollow"] for k in items if "hollow" in tab[k].get(s, {})]))
        row["t_convex_median"] = float(np.median([tab[k][s]["convex"] for k in items if "convex" in tab[k].get(s, {})]))
        out["per_s"].append(row)
    pt, c, nan = boot(items, sstar, n_boot)
    out["crossover_s"] = pt if pt == pt else f"> {max(levels)}"
    out["crossover_s_ci"], out["crossover_boot_undefined"] = c, nan
    pt, c, _ = boot(items, area, n_boot)
    out["prior_area"], out["prior_area_ci"] = pt, c
    pos = [s for s in levels if s > 0]
    pt, c, nan = boot(items, lambda ks: threshold_at(pos, [_dp(tab, ks, s) for s in pos]), n_boot)
    out["dprime1_s"], out["dprime1_s_ci"], out["dprime1_boot_undefined"] = (pt if pt == pt else None), c, nan
    return out


def f3_contrast(tab_a, tab_b, n_boot, seed=1):
    """Paired by seed index: a - b in prior area and in log10 s*."""
    ma = {seed_of(k): k for k in tab_a}; mb = {seed_of(k): k for k in tab_b}
    seeds = sorted(set(ma) & set(mb))
    levels = sorted({s for k in tab_a for s in tab_a[k]} & {s for k in tab_b for s in tab_b[k]})
    def stats(ss):
        ka = [ma[x] for x in ss]; kb = [mb[x] for x in ss]
        pa = [_pc(tab_a, ka, s, "hollow") for s in levels]; pb = [_pc(tab_b, kb, s, "hollow") for s in levels]
        xa, xb = crossover(levels, pa), crossover(levels, pb)
        return float(np.nanmean(pa) - np.nanmean(pb)), (float(np.log10(xa) - np.log10(xb)) if xa == xa and xb == xb and xa > 0 and xb > 0 else np.nan)
    rng = np.random.default_rng(seed)
    pt = stats(seeds)
    bs = [stats([seeds[i] for i in rng.integers(0, len(seeds), len(seeds))]) for _ in range(n_boot)]
    da = [b[0] for b in bs]; dl = [b[1] for b in bs]
    return {"n_seeds": len(seeds), "delta_area": pt[0], "delta_area_ci": ci(da),
            "delta_log10_sstar": pt[1] if pt[1] == pt[1] else None, "delta_log10_sstar_ci": ci(dl),
            "delta_log10_sstar_boot_undefined": int(sum(1 for x in dl if x != x))}


# ----------------------------------------------------------------------------- F1, F2 (noise)

def f1_dprime_threshold(tab, n_boot):
    items = sorted(tab); levels = sorted({s for it in items for s in tab[it]}); pos = [s for s in levels if s > 0]
    def dcurve(keys):
        out = []
        for s in pos:
            ok = [k for k in keys if "scene" in tab[k].get(s, {}) and "print" in tab[k].get(s, {})]
            out.append(dprime_from_auc(auc([tab[k][s]["scene"][0] for k in ok], [tab[k][s]["print"][0] for k in ok]), len(ok), len(ok)) if len(ok) > 1 else np.nan)
        return out
    pt, c, nan = boot(items, lambda ks: threshold_at(pos, dcurve(ks)), n_boot, cluster=scene_of)
    return {"dprime1_s": pt if pt == pt else f"> {max(pos)}", "dprime1_s_ci": c, "dprime1_boot_undefined": nan,
            "dprime_by_s": dict(zip([str(s) for s in pos], dcurve(items)))}


def f2_table(model_dir, list_file):
    """dots only: {seed_item: {fov: {cls: t}}}"""
    tab = defaultdict(lambda: defaultdict(dict))
    for sd in lines(list_file):
        cell = os.path.basename(os.path.dirname(sd))
        if "posctrl" in cell or "_dots_" not in cell:
            continue
        z = load_out(model_dir, sd)
        if z is None:
            continue
        meta = json.load(open(os.path.join(sd, "meta.json")))
        tab[os.path.basename(sd)][meta["fov"]][meta["cls"]] = stat_f2(z["depth_z"][0], np.asarray(meta["uv"][0]), meta["relief_dome_ref"])
    return tab


def f2_summary(tab, n_boot):
    items = sorted(tab); fovs = sorted({f for it in items for f in tab[it]})
    pdb = lambda ks, fv: float(np.mean([tab[k][fv]["bowl"] > 0 for k in ks if "bowl" in tab[k].get(fv, {})]))
    def dp(ks, fv):
        ok = [k for k in ks if len(tab[k].get(fv, {})) == 2]
        return dprime_from_auc(auc([tab[k][fv]["dome"] for k in ok], [tab[k][fv]["bowl"] for k in ok]), len(ok), len(ok)) if len(ok) > 1 else np.nan
    out = {"n_items": len(items), "per_fov": []}
    for fv in fovs:
        row = {"fov": fv}
        for name, fn in [("p_dome_on_bowl", lambda ks: pdb(ks, fv)), ("dprime", lambda ks: dp(ks, fv))]:
            pt, c, _ = boot(items, fn, n_boot)
            row[name], row[name + "_ci"] = pt, c
        out["per_fov"].append(row)
    pt, c, nan = boot(items, lambda ks: crossover(fovs, [pdb(ks, fv) for fv in fovs]), n_boot)
    out["crossover_fov"] = pt if pt == pt else f"> {max(fovs)}"
    out["crossover_fov_ci"], out["crossover_boot_undefined"] = c, nan
    pt, c, nan = boot(items, lambda ks: threshold_at(fovs, [dp(ks, fv) for fv in fovs]), n_boot)
    out["dprime1_fov"] = pt if pt == pt else f"> {max(fovs)}"
    out["dprime1_fov_ci"], out["dprime1_boot_undefined"] = c, nan
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_root", required=True)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--f3", nargs="*", default=[], help="name=list_f3.txt")
    ap.add_argument("--contrasts", nargs="*", default=[], help="ref:other pairs of --f3 names (paired by seed)")
    ap.add_argument("--f1", nargs="*", default=[], help="name=list_f1.txt")
    ap.add_argument("--f2", nargs="*", default=[], help="name=list_f2.txt")
    ap.add_argument("--n_boot", type=int, default=1000)
    ap.add_argument("--report", required=True)
    a = ap.parse_args()
    rep = {"out_root": a.out_root, "n_boot": a.n_boot, "models": {}}
    for m in a.models:
        md = os.path.join(a.out_root, m); r = {"f3": {}, "contrasts": {}, "f1": {}, "f2": {}}
        tabs = {}
        for kv in a.f3:
            name, lf = kv.split("=")
            tabs[name] = f3_table(md, lf)
            if tabs[name]:
                r["f3"][name] = f3_summary(tabs[name], a.n_boot)
                print(m, name, r["f3"][name]["n_items"], r["f3"][name]["crossover_s"], r["f3"][name]["crossover_s_ci"], flush=True)
        for c in a.contrasts:
            x, y = c.split(":")
            if tabs.get(x) and tabs.get(y):
                r["contrasts"][c] = f3_contrast(tabs[x], tabs[y], a.n_boot)
        for kv in a.f1:
            name, lf = kv.split("=")
            tab = f1_table(md, lf)
            if tab:
                r["f1"][name] = {**f1_metrics(tab, a.n_boot), **f1_dprime_threshold(tab, a.n_boot)}
                print(m, "f1", name, r["f1"][name]["n_items"], r["f1"][name]["crossover_s"], r["f1"][name]["dprime1_s"], flush=True)
        for kv in a.f2:
            name, lf = kv.split("=")
            tab = f2_table(md, lf)
            if tab:
                r["f2"][name] = f2_summary(tab, a.n_boot)
                print(m, "f2", name, r["f2"][name]["crossover_fov"], r["f2"][name]["dprime1_fov"], flush=True)
        rep["models"][m] = r
        json.dump(rep, open(a.report, "w"), indent=1, default=float)
    print("saved", a.report)
