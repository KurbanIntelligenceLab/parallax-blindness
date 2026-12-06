"""T5c equal-footing metric: the evidence level s at which d' = 1, per model and for the classical off-plane test.

Why: the crossover s* (P(print reported 3D) < 0.5) cannot be compared with the classical test, which almost never
calls a print 3D by construction. d' is criterion-free, so both observers are put on the same scale.

Definition. Per evidence level s > 0 and per observer, AUROC = P(stat(scene twin) > stat(print twin)) over the F1 twin
pairs of that level (Mann-Whitney over all pairs, exactly as harness_report.f1_metrics: score.auc), and
d'(s) = sqrt(2) * Phi^-1(AUROC) (score.dprime_from_auc). The statistic is the relief ratio q of the model (plane residual
of the predicted inverse depth / plane residual of the GT inverse depth, central mask; harness_report.f1_table) and the
off_plane fraction of classical_stats.py for the classical test. The threshold is the first level where d' reaches 1,
interpolated linearly in log s (score.threshold_at). It is never extrapolated: d' >= 1 already at the lowest level is
reported as "< s_min", d' < 1 at every level as "> s_max" (kind below / never), a curve with an uncomputable level that
hides a crossing as undefined.

Confidence intervals: scene-level bootstrap (harness_report.scene_of: Hypersim scene for ai_* items, physical OOD scene
via ood_scenes.py), B resamples. EVERY observer is evaluated on the same resample (one boot_items call), so ratios are
paired. Per resample and observer: the d' curve and the bracket. Reported: point estimate, 95% percentile CI over the
resamples where a crossing exists, and the number of resamples that are below / never / undefined. Ratio model /
classical: each threshold is an interval (crossing: [x, x]; below: (0, s_min]; never: [s_max, inf)); the ratio interval is
[m_lo / c_hi, m_hi / c_lo], so a classical threshold below the lowest level gives a lower bound on the ratio.

Classical NaN (too few matches / degenerate homography: 34% of the processed OOD pairs): two policies, both reported.
'classical_drop' drops the pairs where the test did not run (conditional on the test running; the precedent of
classical_curves.py); it is compared with each model on the SAME pairs (observer 'name@cs', common support), so the ratio
answers "when the classical test can speak". 'classical_nanlow' scores a failed twin as -1 (no evidence, below every valid
value) on ALL pairs, compared with the model on all pairs: it answers "counting the failures". The ratios are
name@cs / classical_drop and name / classical_nanlow.
Near-planar rule (OOD sets, --min_relief): pairs whose GT relative relief of the scene twin is below it are dropped for
EVERY observer; the relief is the median over models of the per-model value (a model-independent reference).

Two steps (the model outputs are read once):
  extract  --model_dir D --lists L [L ...] --out cache.npz        (relief-ratio table of one model)
  extract  --classical J.jsonl --lists L [L ...] --out cache.npz   (off_plane table of the classical test)
  analyze  --cache_dir C --set NAME --models a,b,c --out report.json [--md report.md] [--subset tum-]
"""
import argparse, json, os, tempfile
from collections import defaultdict
from multiprocessing import Pool
import numpy as np
import harness_report as hr
from harness_report import f1_table, scene_of, boot_items, lines
from scipy.stats import norm
from score import auc, dprime_from_auc, threshold_at
import ood_scenes

NAN_LOW = -1.0                                     # classical 'no evidence' score (off_plane is in [0, 1])


# ----------------------------------------------------------------------------- tables and caches

def pack_table(tab):
    """f1_table-like {item: {s: {cls: (q, conf, sd, rg)}}} -> dict(items, levels, qs, qp, rg, has_s, has_p): arrays
    [item, level]; q NaN = no value, has_* = the twin is in the list (a classical NaN is 'listed but failed')."""
    items = sorted(tab)
    levels = sorted({s for it in items for s in tab[it]})
    qs = np.full((len(items), len(levels)), np.nan); qp = qs.copy(); rg = qs.copy()
    has_s = np.zeros(qs.shape, bool); has_p = has_s.copy()
    for i, it in enumerate(items):
        for j, s in enumerate(levels):
            d = tab[it].get(s, {})
            if "scene" in d:
                qs[i, j], rg[i, j], has_s[i, j] = d["scene"][0], d["scene"][3], True
            if "print" in d:
                qp[i, j], has_p[i, j] = d["print"][0], True
                if "scene" not in d:
                    rg[i, j] = d["print"][3]
    return {"items": np.array(items), "levels": np.array(levels, float), "qs": qs, "qp": qp, "rg": rg, "has_s": has_s, "has_p": has_p}


def _table_chunk(args):
    model_dir, lines_ = args
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
        f.write("\n".join(lines_) + "\n")
    try:
        return {it: {s: dict(d) for s, d in t.items()} for it, t in f1_table(model_dir, f.name).items()}
    finally:
        os.unlink(f.name)


def extract_model(model_dir, list_files, workers=1):
    """f1_table over all lists (sequences split into `workers` chunks, merged by (item, s, class))."""
    seqs = [sd for lf in list_files for sd in lines(lf)]
    chunks = [seqs[i::workers] for i in range(workers)] if workers > 1 else [seqs]
    if workers > 1:
        with Pool(workers) as p:
            parts = p.map(_table_chunk, [(model_dir, c) for c in chunks])
    else:
        parts = [_table_chunk((model_dir, chunks[0]))]
    tab = {}
    for part in parts:
        for it, t in part.items():
            for s, d in t.items():
                tab.setdefault(it, {}).setdefault(s, {}).update(d)
    return pack_table(tab)


def extract_classical(list_files, jsonl, key="off_plane"):
    """Same keying as f1_table (item = basename, s and class from meta.json); value = classical statistic (None -> NaN)."""
    stats = {}
    for l in open(jsonl):
        r = json.loads(l)
        stats[r["seq_dir"]] = np.nan if r.get(key) is None else float(r[key])
    tab = defaultdict(lambda: defaultdict(dict)); n_seq = n_missing = n_nan = 0
    for lf in list_files:
        for sd in lines(lf):
            meta = json.load(open(os.path.join(sd, "meta.json")))
            v = stats.get(sd, np.nan)
            n_seq += 1; n_missing += sd not in stats; n_nan += v != v
            tab[os.path.basename(sd)][meta["s"]][meta["cls"]] = (v, 0.0, sd, np.nan)
    out = pack_table(tab)
    out.update(n_seq=np.array(n_seq), n_missing_rows=np.array(n_missing), n_nan=np.array(n_nan))
    return out


def save_cache(path, c):
    np.savez_compressed(path, **c)


def load_cache(path):
    z = np.load(path, allow_pickle=False)
    return {k: z[k] for k in z.files}


def align(c, items, levels):
    """Re-index a cache onto (items, levels); anything the cache lacks is NaN / not listed."""
    src = {"qs": c["qs"], "qp": c["qp"], "rg": c["rg"],
           "has_s": c["has_s"] if "has_s" in c else np.isfinite(c["qs"]), "has_p": c["has_p"] if "has_p" in c else np.isfinite(c["qp"])}
    ii = {k: i for i, k in enumerate(c["items"].tolist())}; jj = {round(float(s), 6): j for j, s in enumerate(c["levels"])}
    out = {k: np.full((len(items), len(levels)), np.nan) for k in ("qs", "qp", "rg")}
    out.update({k: np.zeros((len(items), len(levels)), bool) for k in ("has_s", "has_p")})
    for a, it in enumerate(items):
        if it not in ii:
            continue
        for b, s in enumerate(levels):
            j = jj.get(round(float(s), 6))
            if j is not None:
                for k in out:
                    out[k][a, b] = src[k][ii[it], j]
    return out


# ----------------------------------------------------------------------------- the metric

def dprime_levels(qs, qp, idx, min_pairs=10):
    """d'(s) and number of pairs per level over the item indices idx (repeats allowed = bootstrap).
    Pairs = rows where both twins have a value; AUROC scene vs print over all those pairs (harness_report)."""
    d, n_ok = [], []
    for j in range(qs.shape[1]):
        a, b = qs[idx, j], qp[idx, j]
        ok = np.isfinite(a) & np.isfinite(b)
        n = int(ok.sum()); n_ok.append(n)
        d.append(dprime_from_auc(auc(a[ok], b[ok]), n, n) if n >= min_pairs else np.nan)
    return np.array(d), np.array(n_ok)


def bracket(levels, d, target=1.0):
    """Threshold of one d'(s) curve -> dict(kind, value, lo, hi); lo/hi = interval the true threshold lies in.
    crossing: first level interval where d' goes from < target to >= target (score.threshold_at, log s);
    below: d' >= target at the lowest level (threshold < s_min); never: d' < target at every level (> s_max);
    undefined: a level is uncomputable and no crossing is found (cannot decide)."""
    levels = np.asarray(levels, float); d = np.asarray(d, float)
    if len(d) == 0 or not np.isfinite(d[0]):
        return {"kind": "undefined", "value": np.nan, "lo": np.nan, "hi": np.nan}
    if d[0] >= target:
        return {"kind": "below", "value": float(levels[0]), "lo": 0.0, "hi": float(levels[0])}
    t = threshold_at(levels, d, target, log=True)
    if t == t:
        return {"kind": "crossing", "value": t, "lo": t, "hi": t}
    if np.all(np.isfinite(d)):
        return {"kind": "never", "value": float(levels[-1]), "lo": float(levels[-1]), "hi": np.inf}
    return {"kind": "undefined", "value": np.nan, "lo": np.nan, "hi": np.nan}


def ratio_interval(m, c):
    """model / classical threshold interval [m_lo / c_hi, m_hi / c_lo] from two brackets (nan if either undefined)."""
    if m["kind"] == "undefined" or c["kind"] == "undefined":
        return np.nan, np.nan
    lo = m["lo"] / c["hi"] if c["hi"] > 0 else np.inf
    with np.errstate(divide="ignore"):
        hi = m["hi"] / c["lo"] if c["lo"] > 0 else np.inf
    return float(lo), float(hi)


def fmt_val(v, digits=3):
    return "n/a" if v is None or v != v else ("inf" if np.isinf(v) else f"{v:.{digits}g}")


def fmt_threshold(b, levels):
    k = b["kind"]
    return f"{b['value']:.3g}" if k == "crossing" else f"< {levels[0]:g}" if k == "below" else f"> {levels[-1]:g}" if k == "never" else "undefined"


def fmt_ratio(lo, hi):
    if lo != lo or hi != hi:
        return "undefined"
    if lo == 0 and np.isinf(hi):
        return "undetermined"
    if np.isinf(hi):
        return f">= {lo:.3g}"
    if lo == 0:
        return f"<= {hi:.3g}"
    return f"{lo:.3g}" if abs(hi - lo) <= 1e-9 * max(1.0, abs(lo)) else f"{lo:.3g} .. {hi:.3g}"


def pct(vals, q, method):
    v = np.asarray([x for x in vals if x == x], float)
    return float(np.percentile(v, q, method=method)) if len(v) else np.nan


# ----------------------------------------------------------------------------- bootstrap over scenes

def run_bootstrap(methods, items, levels, n_boot, seed=0, min_pairs=10, cluster=scene_of):
    """methods {name: (qs, qp)} aligned on items x levels. One boot_items call: every observer sees the same resample.
    Returns (point, reps): per record {name: (d curve, n pairs)}; reps has n_boot records (scene-level resamples)."""
    idx_of = {k: i for i, k in enumerate(items)}
    rec, keylog = [], []

    def fn(keys):
        idx = np.fromiter((idx_of[k] for k in keys), int, len(keys))
        rec.append({name: dprime_levels(qs, qp, idx, min_pairs) for name, (qs, qp) in methods.items()})
        keylog.append(idx)
        return 0.0
    hr.RNG = np.random.default_rng(seed)
    boot_items(list(items), fn, n_boot, cluster)
    return rec[0], rec[1:], keylog[1:]


def summarize(levels, methods_names, point, reps, ratio_pairs):
    """Point estimates, per-s CIs, threshold brackets with CI and counts, paired ratios."""
    levels = np.asarray(levels, float)
    out = {"levels": levels.tolist(), "methods": {}, "ratios": {}}
    # an observer is only judged on the levels where it was measured (n pairs > 0 at the point estimate): the classical test
    # may have extra low levels the models were never run on
    act = {n: point[n][1] > 0 for n in methods_names}
    brk = {n: [bracket(levels[act[n]], r[n][0][act[n]]) for r in reps] for n in methods_names}
    pbrk = {n: bracket(levels[act[n]], point[n][0][act[n]]) for n in methods_names}
    for n in methods_names:
        d, npairs = point[n]
        dc = np.array([r[n][0] for r in reps])                                  # [B, levels]
        cr = [b["value"] for b in brk[n] if b["kind"] == "crossing"]
        kinds = [b["kind"] for b in brk[n]]
        out["methods"][n] = {
            "n_pairs": npairs.tolist(), "dprime": [None if x != x else float(x) for x in d],
            "auroc": [None if x != x else float(norm.cdf(x / np.sqrt(2))) for x in d],
            "dprime_ci": [[pct(dc[:, j], 2.5, "linear"), pct(dc[:, j], 97.5, "linear")] for j in range(len(levels))],
            "dprime_boot_undefined": [int(np.isnan(dc[:, j]).sum()) for j in range(len(levels))],
            "monotone_point": bool(np.all(np.diff(d[np.isfinite(d)]) >= -1e-9)),
            "threshold": {"kind": pbrk[n]["kind"], "value": None if pbrk[n]["value"] != pbrk[n]["value"] else pbrk[n]["value"],
                          "text": fmt_threshold(pbrk[n], levels[act[n]]),
                          "ci": [pct(cr, 2.5, "linear"), pct(cr, 97.5, "linear")] if cr else None,
                          "n_boot": len(reps), "n_boot_crossing": len(cr), "n_boot_below": kinds.count("below"),
                          "n_boot_never": kinds.count("never"), "n_boot_undefined": kinds.count("undefined")}}
    for m, c in ratio_pairs:
        rr = [ratio_interval(brk[m][i], brk[c][i]) for i in range(len(reps))]
        p = ratio_interval(pbrk[m], pbrk[c])
        ok = [(lo, hi) for lo, hi in rr if lo == lo and hi == hi]
        lo_ci = pct([a for a, b in ok], 2.5, "lower"); hi_ci = pct([b for a, b in ok], 97.5, "higher")
        inf_str = lambda v: None if v != v or np.isinf(v) else v
        out["ratios"][f"{m}/{c}"] = {
            "point_lo": inf_str(p[0]), "point_hi": inf_str(p[1]), "point_hi_inf": bool(np.isinf(p[1])), "text": fmt_ratio(*p),
            "ci_lo": inf_str(lo_ci), "ci_hi": inf_str(hi_ci), "ci_hi_inf": bool(np.isinf(hi_ci)),
            "ci_text": ("[" + fmt_val(lo_ci) + ", " + ("no upper bound" if np.isinf(hi_ci) else fmt_val(hi_ci)) + "]") if ok else "n/a",
            "n_boot_defined": len(ok), "n_boot_undefined": len(reps) - len(ok)}
    return out


# ----------------------------------------------------------------------------- analysis driver

def analyze(model_caches, classical_cache, subset="", min_relief=None, n_boot=2000, seed=0, min_pairs=10,
            classical_name="classical", min_level_pairs=20):
    """model_caches {name: cache}, classical_cache: cache of the classical statistic. Returns the report dict.
    A level with fewer than min_level_pairs pairs (any model, or the classical NaN-low variant) is dropped from the curve
    (reported in levels_dropped): d' from a handful of pairs is not an estimate and would fake the 'lowest level'."""
    allc = list(model_caches.values()) + [classical_cache]
    items = sorted({it for c in allc for it in c["items"].tolist() if it.startswith(subset)})
    levels = sorted({round(float(s), 6) for c in allc for s in c["levels"] if s > 0})
    al = {n: align(c, items, levels) for n, c in model_caches.items()}
    cl = align(classical_cache, items, levels)
    rg_ref = np.nanmedian(np.stack([a["rg"] for a in al.values()]), axis=0) if al else np.full((len(items), len(levels)), np.nan)
    excl = np.isfinite(rg_ref) & (rg_ref < min_relief) if min_relief is not None else np.zeros_like(rg_ref, bool)
    drop = lambda qs: np.where(excl, np.nan, qs)
    methods = {n: (drop(a["qs"]), a["qp"]) for n, a in al.items()}
    methods[classical_name + "_drop"] = (drop(cl["qs"]), cl["qp"])
    # NaN-low variant: a twin that is in the list but whose test failed scores NAN_LOW; near-planar and unlisted pairs stay out
    low = lambda q, has: np.where(has & np.isnan(q), NAN_LOW, q)
    methods[classical_name + "_nanlow"] = (drop(low(cl["qs"], cl["has_s"])), low(cl["qp"], cl["has_p"]))
    cs_ok = np.isfinite(methods[classical_name + "_drop"][0]) & np.isfinite(methods[classical_name + "_drop"][1])    # classical ran on both twins
    for n in list(al):
        methods[n + "@cs"] = (np.where(cs_ok, methods[n][0], np.nan), np.where(cs_ok, methods[n][1], np.nan))
    n_all = np.array([(np.isfinite(q[0]) & np.isfinite(q[1])).sum(0) for n_, q in methods.items()
                      if n_ != classical_name + "_drop" and not n_.endswith("@cs")])
    n_meas = np.where(n_all > 0, n_all, 10 ** 9)                                  # unmeasured (0 pairs) observers do not veto a level
    keep = (n_meas.min(0) >= min_level_pairs) & (n_all.max(0) > 0)
    assert keep.any(), "no level has enough pairs"
    dropped = [levels[j] for j in range(len(levels)) if not keep[j]]
    full_levels = levels
    levels = [levels[j] for j in range(len(levels)) if keep[j]]
    methods = {n: (q[0][:, keep], q[1][:, keep]) for n, q in methods.items()}
    excl, rg_ref, cl = excl[:, keep], rg_ref[:, keep], {k: v[:, keep] for k, v in cl.items()}
    point, reps, keylog = run_bootstrap(methods, items, levels, n_boot, seed, min_pairs)
    names = list(methods)
    ratio_pairs = [(n + "@cs", classical_name + "_drop") for n in model_caches] + [(n, classical_name + "_nanlow") for n in model_caches]
    rep = summarize(levels, names, point, reps, ratio_pairs)
    rep.update({"subset": subset, "n_items": len(items), "n_scenes": len({scene_of(k) for k in items}), "n_boot": n_boot,
                "seed": seed, "min_pairs": min_pairs, "min_level_pairs": min_level_pairs, "levels_dropped": dropped,
                "min_relief": min_relief, "ood_cluster": ood_scenes.CLUSTER,
                "n_near_planar_excluded_pairs": [int((excl[:, j] & np.isfinite(rg_ref[:, j])).sum()) for j in range(len(levels))],
                "classical_pairs_listed": [int((cl["has_s"][:, j] & cl["has_p"][:, j]).sum()) for j in range(len(levels))],
                "classical_nan_pairs": [int((cl["has_s"][:, j] & cl["has_p"][:, j] & (np.isnan(cl["qs"][:, j]) | np.isnan(cl["qp"][:, j]))).sum()) for j in range(len(levels))]})
    # diagnostic: pairs where a single model's own relief would disagree with the common reference rule
    if min_relief is not None:
        rep["per_model_rule_disagreements"] = {n: int((np.isfinite(a["rg"][:, keep]) & ((a["rg"][:, keep] < min_relief) != excl)).sum()) for n, a in al.items()}
    return rep


def to_markdown(rep, title, flags=None):
    flags = flags or {}
    lv = rep["levels"]; M = rep["methods"]
    models = [n for n in M if not n.startswith("classical") and not n.endswith("@cs")]
    cell = lambda t: (t["text"] + (f" [{fmt_val(t['ci'][0])}, {fmt_val(t['ci'][1])}]" if t["ci"] and t["n_boot_crossing"] >= 0.5 * t["n_boot"] else "")
                      + f" ({t['n_boot_crossing']}/{t['n_boot_below']}/{t['n_boot_never']}/{t['n_boot_undefined']})")
    L = [f"### {title}", "",
         f"n items {rep['n_items']}, scenes (bootstrap clusters) {rep['n_scenes']}, B = {rep['n_boot']}, min relief {rep['min_relief']}, "
         f"levels dropped (< {rep['min_level_pairs']} pairs): {rep['levels_dropped'] or 'none'}. Classical test did not run on "
         f"{sum(rep['classical_nan_pairs'])} of {sum(rep['classical_pairs_listed'])} listed pairs (per level {rep['classical_nan_pairs']} of {rep['classical_pairs_listed']}).", "",
         "d' = 1 threshold s [95% CI over the resamples with a crossing]; in brackets: resamples crossing / below / never / undefined. "
         "'on classical-valid pairs' = the model scored only on the pairs where the classical test ran. Ratios = model / classical, paired resamples.", "",
         "| Observer | threshold, all pairs | threshold, classical-valid pairs | ratio, common support (vs classical on valid pairs) | ratio, all pairs (classical failure = no evidence) |", "|---|---|---|---|---|"]
    rr = lambda r: (r["text"] + " " + r["ci_text"] + f" ({r['n_boot_undefined']} undef.)") if r else "-"
    for n in models:
        L.append(f"| {n}{(' (' + flags[n] + ')') if n in flags else ''} | {cell(M[n]['threshold'])} | {cell(M[n + '@cs']['threshold'])} | "
                 f"{rr(rep['ratios'].get(n + '@cs/classical_drop'))} | {rr(rep['ratios'].get(n + '/classical_nanlow'))} |")
    for n in ("classical_drop", "classical_nanlow"):
        L.append(f"| {n} | {cell(M[n]['threshold']) if n == 'classical_nanlow' else '-'} | {cell(M[n]['threshold']) if n == 'classical_drop' else '-'} | - | - |")
    L += ["", "d'(s) [95% CI] (n pairs):", "", "| Observer | " + " | ".join(f"s = {s:g}" for s in lv) + " |", "|---|" + "---|" * len(lv)]
    for n in M:
        cells = []
        for j in range(len(lv)):
            d, c = M[n]["dprime"][j], M[n]["dprime_ci"][j]
            cells.append("n/a" if d is None else f"{d:.2f} [{fmt_val(c[0], 2)}, {fmt_val(c[1], 2)}] ({M[n]['n_pairs'][j]})")
        L.append(f"| {n} | " + " | ".join(cells) + " |")
    return "\n".join(L) + "\n"


# ----------------------------------------------------------------------------- CLI

def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract")
    e.add_argument("--model_dir"); e.add_argument("--classical"); e.add_argument("--classical_key", default="off_plane")
    e.add_argument("--lists", nargs="+", required=True); e.add_argument("--out", required=True)
    e.add_argument("--workers", type=int, default=1)
    a_ = sub.add_parser("analyze")
    a_.add_argument("--cache_dir", required=True); a_.add_argument("--set", required=True, help="cache prefix: <cache_dir>/<set>_<model>.npz, <set>_classical.npz")
    a_.add_argument("--models", required=True); a_.add_argument("--subset", default="", help="item-name prefix, e.g. tum- or eth-")
    a_.add_argument("--min_relief", type=float, default=None); a_.add_argument("--n_boot", type=int, default=2000)
    a_.add_argument("--seed", type=int, default=0); a_.add_argument("--min_pairs", type=int, default=10)
    a_.add_argument("--min_level_pairs", type=int, default=20, help="drop levels with fewer pairs (any model) from the curve")
    a_.add_argument("--ood_cluster", choices=["scene", "sequence"], default="scene")
    a_.add_argument("--flags", nargs="*", default=[], help="model=text, e.g. mast3r=INVALID")
    a_.add_argument("--title", default=None); a_.add_argument("--out", required=True); a_.add_argument("--md")
    a = ap.parse_args()
    if a.cmd == "extract":
        c = extract_model(a.model_dir, a.lists, a.workers) if a.model_dir else extract_classical(a.lists, a.classical, a.classical_key)
        save_cache(a.out, c)
        print("saved", a.out, "items", len(c["items"]), "levels", c["levels"].tolist(),
              "finite scene/print:", int(np.isfinite(c["qs"]).sum()), int(np.isfinite(c["qp"]).sum()),
              {k: int(c[k]) for k in ("n_seq", "n_missing_rows", "n_nan") if k in c})
        return
    ood_scenes.CLUSTER = a.ood_cluster
    models = a.models.split(",")
    mc = {m: load_cache(os.path.join(a.cache_dir, f"{a.set}_{m}.npz")) for m in models}
    rep = analyze(mc, load_cache(os.path.join(a.cache_dir, f"{a.set}_classical.npz")), a.subset, a.min_relief, a.n_boot, a.seed, a.min_pairs,
                  min_level_pairs=a.min_level_pairs)
    rep["set"] = a.set; rep["flags"] = dict(f.split("=", 1) for f in a.flags)
    json.dump(rep, open(a.out, "w"), indent=1, default=float)
    if a.md:
        open(a.md, "w").write(to_markdown(rep, a.title or f"{a.set} {a.subset}", rep["flags"]))
    print("saved", a.out)


if __name__ == "__main__":
    main()
