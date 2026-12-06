"""Rigour tables for RBA-select (R9): all dev variants on test, sensitivity bands, detection view, runtime, per-model diagnostics,
environment-level bootstrap. Works on the compact tables of rigor_extract.py (decision-free fields) and the base harness reports,
no GPU. The harness score q (predicted relief over the scene twin's GT relief; 3D when q > 0.5) is exact for the switch rules:
a flat switch makes frame 0 a plane in inverse depth, q = 0; a kept (or flipped) model keeps the base q (as in rba_sweep.py).

Sections (python rigor_tables.py --data DIR --out DIR --section dev|variants|sens|detect|runtime|permodel|env|richness|all):
  dev       re-run the pre-registered dev selections of every variant on the saved dev fields; compare with the ops/LOG.md numbers
  variants  every variant at its dev-picked parameter on the OOD v2 test sets (TUM, ETH3D): print P(3D) per s, scene drop, paired CI
  sens      one-at-a-time grids of the constants of the frozen rule (tau, lam_max, region minimum, three gate margins) on test
  detect    ROC / AUC of the switch decision, operating point, relief error, abstention (flag 0 / 2 / 3) breakdown
  runtime   per-sequence run time of the RBA stage (median, p90) per model
  permodel  frozen rule on the six other models; why MapAnything / CUT3R lose more scenes on ETH3D
  env       paired CIs clustered by recording / scene (ood_scenes.py) / environment, per-environment effects, leave-one-environment-out
  richness  print flattening vs number of region gains K (needs the Quartz runs of rigor_richness_prep.py; K = 1 and 9 exist already)
The pre-registered dev criterion (LOG 23 Oct 01:15): scene P(3D) (GT relief >= 0.02) drops by <= 0.02 pooled over s > 0 and <= 0.05 at
any s level with >= 30 scenes; then the lowest print P(3D) pooled over s >= 0.04."""
import argparse, csv, json, os, sys
import numpy as np
from scipy.stats import rankdata

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ood_scenes import ood_scene

MODELS = ["vggt", "pi3", "pi3x", "mapanything", "da3", "cut3r", "dust3r"]
TAU, LAM_MAX, MIN_PTS, ROT_ABS, ROT_MARGIN, FIT_MAX = 5000.0, 0.3, 100, 0.8, 0.3, 1.5     # the frozen rule (LOG 23 Oct 03:30)
B_BOOT = 2000

# environment (physical place) of a recording, from the contact sheet ops/reports/scratch_results/rigor/montage.png and the
# dataset pages: TUM by freiburg session (fr1 office, fr2 hall, fr3 structure/texture + household objects); ETH3D by what the frames
# show (red sofa + round white table room; mannequin corner with the black curtain; outdoors; Vicon / lab / other)
ETH_ENV = {"mannequin": "eth-mannequin-corner", "sfmbench": "eth-outdoor", "sfmgarden": "eth-outdoor", "sfmhouseloop": "eth-outdoor",
           "ceiling": "eth-lab", "viconlight": "eth-lab", "sfmlabroom": "eth-lab", "kidnap": "eth-lab", "reflective": "eth-lab",
           "planar": "eth-lab"}


def env_of(rec):
    if rec.startswith("tum-"):
        return "tum-" + rec.split("-")[1]
    import re
    base = re.sub(r"\d+$", "", rec[4:])
    for k, v in ETH_ENV.items():
        if base.startswith(k):
            return v
    return "eth-sofa-table-room"


# ----------------------------------------------------------------------------- loading

def load_table(npz_path, report_path, dev=False):
    Z = np.load(npz_path)
    rep = json.load(open(report_path))
    rows = {k[3:-5]: rep[k] for k in rep if k.startswith("f1_ood") and k.endswith("_rows")}
    rel = {k: rep[f"f1_{k}_relief"] for k in rows}
    keep, qv, rv, st = [], [], [], []
    for i in range(len(Z["item"])):
        item, s = str(Z["item"][i]), float(Z["s"][i])
        sname = "ooddev" if dev else f"ood{'tum' if item.startswith('tum-') else 'eth'}" + ("" if Z["proc"][i] == "rn" else "_raw")
        if sname not in rows or item not in rows[sname]:
            continue
        key = next((k for k in rows[sname][item] if abs(float(k) - s) < 1e-9), None)
        if key is None or str(Z["cls"][i]) not in rows[sname][item][key]:
            continue
        keep.append(i); st.append(sname)
        qv.append(float(rows[sname][item][key][str(Z["cls"][i])])); rv.append(float(rel[sname][item][key]))
    keep = np.array(keep)
    T = {k: Z[k][keep] for k in Z.files if len(Z[k]) == len(Z["item"])}
    T["q"], T["rel"], T["set"] = np.array(qv), np.array(rv), np.array(st)
    T["rec"] = np.array([it.rsplit("_", 1)[0] for it in T["item"]])
    T["scene"] = np.array([ood_scene(r) for r in T["rec"]])
    T["env"] = np.array([env_of(r) for r in T["rec"]])
    T["lr0"], T["lrm"] = T["hyp"][:, 5], T["hyp"][:, 6]
    T["rot"] = np.nanmax(T["info"][:, :, 1], axis=1)
    T["lam"], T["se"] = T["lam_se"][:, 0], T["lam_se"][:, 1]
    T["n"] = len(keep)
    return T


def sub(T, m):
    return {k: (v[m] if isinstance(v, np.ndarray) and len(v) == T["n"] else v) for k, v in T.items()} | {"n": int(m.sum())}


# ----------------------------------------------------------------------------- rules (each returns q after the rule)

def gate_of(T, A=ROT_ABS, M=ROT_MARGIN, F=FIT_MAX):
    rot, fit = T["info"][:, :, 1], T["info"][:, :, 2]
    evid = (rot > A) & (rot > fit + M)
    return evid.any(1) & (np.median(fit, 1) <= F)


def rmax_of(T, min_pts=MIN_PTS):
    lam, n = T["regions"][:, :, 0], T["regions"][:, :, 1]
    ok = n >= min_pts
    m = np.where(ok, lam, -np.inf).max(1)
    m[~ok.any(1)] = np.nan
    return m


def support_of(T, thr=0.5):
    lam, n = T["regions"][:, :, 0], T["regions"][:, :, 1]
    return np.nansum(np.where(lam >= thr, n, 0), 1) / np.maximum(np.nansum(n, 1), 1)


def flat_final(T, tau=TAU, lam_max=LAM_MAX, min_pts=MIN_PTS, g=None):
    g = gate_of(T) if g is None else g
    return g & (T["lr0"] > tau) & (T["lr0"] >= T["lrm"]) & (rmax_of(T, min_pts) < lam_max)


def flat_lr(T, tau, g=None):
    g = T["gate"] == 1 if g is None else g
    return g & (T["lr0"] > tau) & (T["lr0"] >= T["lrm"])


def flat_single(T, tau, P):
    return flat_lr(T, tau) & (T["rot"] >= P)


def flat_se(T, z):
    return (T["gate"] == 1) & (T["lam"] + z * T["se"] < 0.5) & (T["lam"] >= -0.5)


def flat_support(T, fmax, tau, P):
    return flat_lr(T, tau) & (T["rot"] >= P) & (support_of(T) < fmax)


def flat_and_classical(T, tc, tau, P):
    return flat_lr(T, tau) & (T["rot"] >= P) & (T["sift_opf"] < tc)


def flat_classical_gate(T, tc):
    return (T["gate"] == 1) & (T["sift_opf"] < tc)


def flat_classical(T, tc):
    return T["sift_opf"] < tc


def q_flat(T, flat):
    return np.where(flat, 0.0, T["q"])


def q_free_lam(T):
    return np.where(T["gate"] == 1, T["q"] * np.abs(T["lam"]), T["q"])


# ----------------------------------------------------------------------------- metrics

def is_scene(T):
    return (T["cls"] == "scene") & (T["rel"] >= 0.02)


def p3d(q3, m):
    return float(q3[m].mean()) if m.any() else np.nan


def dev_summary(T, qout):
    """rba_sweep.py summary(): (pooled scene drop over s > 0, worst level drop with >= 30 scenes, print P(3D) pooled over s >= 0.04)."""
    b3, o3 = T["q"] > 0.5, qout > 0.5
    sc, pr, s = is_scene(T), T["cls"] == "print", T["s"]
    levels = sorted(set(s)); pos = [x for x in levels if x > 0]
    n_sc = {x: int((sc & (s == x)).sum()) for x in levels}
    drop = {x: p3d(b3, sc & (s == x)) - p3d(o3, sc & (s == x)) for x in pos if n_sc[x]}
    pooled = sum(drop[x] * n_sc[x] for x in drop) / max(sum(n_sc[x] for x in drop), 1)
    worst = max([drop[x] for x in drop if n_sc[x] >= 30] or [0.0])
    return pooled, worst, p3d(o3, pr & (s >= 0.04))


def passes(summ):
    return summ[0] <= 0.02 and summ[1] <= 0.05


def test_metrics(T, qout):
    """Per-s print / scene P(3D), pooled print (s >= 0.04), scene drop pooled (s > 0) and worst level (>= 30 scenes)."""
    b3, o3 = T["q"] > 0.5, qout > 0.5
    sc, pr, s = is_scene(T), T["cls"] == "print", T["s"]
    levels = sorted(set(s)); out = {"levels": levels, "print": {}, "scene": {}, "print_base": {}, "scene_base": {}, "n_print": {}, "n_scene": {}}
    for x in levels:
        for nm, m in (("print", pr & (s == x)), ("scene", sc & (s == x))):
            out[nm][x], out[nm + "_base"][x], out["n_" + nm][x] = p3d(o3, m), p3d(b3, m), int(m.sum())
    hi = pr & (s >= 0.04); pos = sc & (s > 0)
    out["print_hi"], out["print_hi_base"], out["n_print_hi"] = p3d(o3, hi), p3d(b3, hi), int(hi.sum())
    out["scene_pos"], out["scene_pos_base"], out["n_scene_pos"] = p3d(o3, pos), p3d(b3, pos), int(pos.sum())
    out["scene_drop"] = out["scene_pos_base"] - out["scene_pos"]
    dr = [out["scene_base"][x] - out["scene"][x] for x in levels if x > 0 and out["n_scene"][x] >= 30]
    out["scene_drop_worst"] = max(dr) if dr else 0.0
    return out


class Boot:
    """Cluster bootstrap (resample clusters with replacement, B draws) for paired mean differences on a row subset."""

    def __init__(self, labels, B=B_BOOT, seed=0):
        u = sorted(set(labels)); self.C = len(u); idx = {c: i for i, c in enumerate(u)}
        self.cid = np.array([idx[c] for c in labels]); self.draws = np.random.default_rng(seed).integers(0, self.C, size=(B, self.C))

    def diff(self, mask, a, b):
        a, b = a.astype(float), b.astype(float)
        n_c = np.bincount(self.cid[mask], minlength=self.C).astype(float)
        sa = np.bincount(self.cid[mask], weights=a[mask], minlength=self.C); sb = np.bincount(self.cid[mask], weights=b[mask], minlength=self.C)
        N = n_c[self.draws].sum(1); D = (sa[self.draws].sum(1) - sb[self.draws].sum(1)) / np.maximum(N, 1)
        lo, hi = np.percentile(D[N > 0], [2.5, 97.5])
        return {"diff": float(a[mask].mean() - b[mask].mean()), "lo": float(lo), "hi": float(hi), "n": int(mask.sum()),
                "n_clusters": int((n_c > 0).sum())}


def paired_vs_base(T, qout, boot):
    """Paired differences rule - base for prints (s >= 0.04, s = 0.08) and scenes (s > 0), clustered by `boot`."""
    b3, o3 = T["q"] > 0.5, qout > 0.5
    pr, sc, s = T["cls"] == "print", is_scene(T), T["s"]
    return {"print_hi": boot.diff(pr & (s >= 0.04), o3, b3), "print_s0.08": boot.diff(pr & (s == 0.08), o3, b3),
            "scene_pos": boot.diff(sc & (s > 0), o3, b3)}


# ----------------------------------------------------------------------------- dev selections (pre-registered criterion)

TAUS = [0, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 100000]
ZS = [0, 0.5, 1, 1.5, 2, 3, 4, 6, 8]
PS = [0, 1, 2, 3, 4, 5, 6]
TCS = [0.01, 0.02, 0.05, 0.08, 0.1, 0.1259, 0.15, 0.2, 0.3, 0.5]


def best_eligible(Td, cands):
    """cands: list of (params, flat-or-qout fn). Pick the eligible one with the lowest dev print P(3D) (ties: smaller scene drop)."""
    res = []
    for par, fn in cands:
        summ = dev_summary(Td, fn())
        res.append((par, summ))
    ok = [r for r in res if passes(r[1])]
    pick = min(ok, key=lambda r: (r[1][2], r[1][0])) if ok else None
    return pick, res


def dev_selections(Td):
    """Re-run every variant's dev selection. Returns {variant: dict(pick params, summary (pooled drop, worst, print), rule builder)}."""
    out = {}
    base = dev_summary(Td, Td["q"])
    out["base"] = {"params": "-", "summ": base}
    out["free lam (continuous)"] = {"params": "-", "summ": dev_summary(Td, q_free_lam(Td))}
    # LR only: smallest tau that passes, else 1e5 (rba_sweep.py)
    ok = [t for t in TAUS if passes(dev_summary(Td, q_flat(Td, flat_lr(Td, t))))]
    t = ok[0] if ok else TAUS[-1]
    out["LR only"] = {"params": f"tau={t:g}", "summ": dev_summary(Td, q_flat(Td, flat_lr(Td, t))), "fn": (lambda T, t=t: q_flat(T, flat_lr(T, t)))}
    ok = [z for z in ZS if passes(dev_summary(Td, q_flat(Td, flat_se(Td, z))))]
    z = ok[0] if ok else ZS[-1]
    out["cluster-robust SE"] = {"params": f"z={z:g}" + ("" if ok else " (none passes; last of grid)"),
                                "summ": dev_summary(Td, q_flat(Td, flat_se(Td, z))), "fn": (lambda T, z=z: q_flat(T, flat_se(T, z)))}
    pick, _ = best_eligible(Td, [((t, P), (lambda t=t, P=P: q_flat(Td, flat_single(Td, t, P)))) for t in TAUS for P in PS])
    (t, P), summ = pick
    out["LR + floor"] = {"params": f"tau={t:g}, P={P:g} px", "summ": summ, "fn": (lambda T, t=t, P=P: q_flat(T, flat_single(T, t, P)))}
    pick, _ = best_eligible(Td, [((tc, t, P), (lambda tc=tc, t=t, P=P: q_flat(Td, flat_and_classical(Td, tc, t, P))))
                                 for tc in TCS for t in TAUS for P in PS])
    (tc, t, P), summ = pick
    out["AND classical"] = {"params": f"tau_c={tc:g}, tau={t:g}, P={P:g} px", "summ": summ,
                            "fn": (lambda T, tc=tc, t=t, P=P: q_flat(T, flat_and_classical(T, tc, t, P)))}
    pick, _ = best_eligible(Td, [((fm, t, P), (lambda fm=fm, t=t, P=P: q_flat(Td, flat_support(Td, fm, t, P))))
                                 for fm in (0.1, 0.2, 0.3, 0.4) for t in (0, 1000, 5000) for P in (0, 2, 3)])
    (fm, t, P), summ = pick
    out["relief support"] = {"params": f"f_max={fm:g}, tau={t:g}, P={P:g} px", "summ": summ,
                             "fn": (lambda T, fm=fm, t=t, P=P: q_flat(T, flat_support(T, fm, t, P)))}
    pick, _ = best_eligible(Td, [((lm, t, P), (lambda lm=lm, t=t, P=P: q_flat(Td, flat_final(Td, t, lm) & (Td["rot"] >= P))))
                                 for lm in (0.3, 0.5, 0.7) for t in TAUS for P in (0, 2, 3)])
    (lm, t, P), summ = pick
    out["region max (grid pick)"] = {"params": f"lam_max={lm:g}, tau={t:g}, P={P:g} px", "summ": summ}
    out["region max (final)"] = {"params": "lam_max=0.3, tau=5000 (frozen)", "summ": dev_summary(Td, q_flat(Td, flat_final(Td))),
                                 "fn": (lambda T: q_flat(T, flat_final(T)))}
    # classical baselines of the same dev sweeps
    ok = [(tc, dev_summary(Td, q_flat(Td, flat_classical_gate(Td, tc)))) for tc in TCS]
    el = [r for r in ok if passes(r[1])]
    if el:
        tc, summ = min(el, key=lambda r: (r[1][2], r[1][0]))
        out["classical + our gate"] = {"params": f"tau_c={tc:g}", "summ": summ, "fn": (lambda T, tc=tc: q_flat(T, flat_classical_gate(T, tc)))}
    ok = [(tc, dev_summary(Td, q_flat(Td, flat_classical(Td, tc)))) for tc in TCS]
    el = [r for r in ok if passes(r[1])]
    if el:
        tc, summ = min(el, key=lambda r: (r[1][2], r[1][0]))
        out["classical alone"] = {"params": f"tau_c={tc:g}", "summ": summ, "fn": (lambda T, tc=tc: q_flat(T, flat_classical(T, tc)))}
    return out


# ----------------------------------------------------------------------------- output helpers

def write_csv(path, header, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f); w.writerow(header); w.writerows(rows)


def fmt(x, nd=3):
    return "-" if x is None or (isinstance(x, float) and x != x) else f"{x:.{nd}f}"


def ci_str(d, nd=3):
    return f"{d['diff']:+.{nd}f} [{d['lo']:+.{nd}f}, {d['hi']:+.{nd}f}]"


# ----------------------------------------------------------------------------- sections

def sec_dev(A):
    Td = load_table(f"{A.data}/tables/dev_vggt.npz", f"{A.data}/base/report_dev_v3_vggt.json", dev=True)
    # consistency: recomputed gate vs saved gate
    print(f"[dev] rows {Td['n']}; gate recomputed == saved: {float((gate_of(Td) == (Td['gate'] == 1)).mean()):.5f}")
    sel = dev_selections(Td)
    lines = ["variant | dev pick | scene drop pooled | worst level | print P(3D) s>=0.04"]
    for k, v in sel.items():
        lines.append(f"{k} | {v['params']} | {v['summ'][0]:+.3f} | {v['summ'][1]:+.3f} | {v['summ'][2]:.3f}")
    print("\n".join(lines))
    write_csv(f"{A.out}/dev_selection.csv", ["variant", "params", "scene_drop_pooled", "scene_drop_worst", "print_p3d_s>=0.04"],
              [[k, v["params"], *[round(x, 4) for x in v["summ"]]] for k, v in sel.items()])
    return Td, sel


def load_test(A, model="vggt"):
    return load_table(f"{A.data}/tables/test_{model}.npz", f"{A.data}/base/report_v3_{model}.json")


def variant_rules(sel):
    """(name, q-after function) for every variant at its dev-picked parameter, in the order of the LOG."""
    rules = [("base model", lambda T: T["q"]), ("free lam (continuous)", q_free_lam)]
    for nm in ("LR only", "cluster-robust SE", "LR + floor", "AND classical", "relief support"):
        rules.append((nm, sel[nm]["fn"]))
    rules.append(("region max (final)", sel["region max (final)"]["fn"]))
    rules.append(("LR only, tau = 5000 (frozen tau, no region / floor)", lambda T: q_flat(T, flat_lr(T, 5000))))
    t, lm = 2000, 0.3
    rules.append(("region max, tau = 2000 (full-grid dev optimum)", lambda T: q_flat(T, flat_final(T, t, lm))))
    for nm in ("classical + our gate", "classical alone"):
        if nm in sel:
            rules.append((nm, sel[nm]["fn"]))
    return rules


def sec_variants(A):
    Td, sel = sec_dev(A)
    T = load_test(A, "vggt")
    rules = variant_rules(sel)
    long_rows, summ_rows, md = [], [], []
    for st in ("oodtum", "oodeth", "oodtum_raw", "oodeth_raw"):
        Ts = sub(T, T["set"] == st)
        boot = Boot(Ts["scene"])
        for nm, fn in rules:
            q = fn(Ts); M = test_metrics(Ts, q); P = paired_vs_base(Ts, q, boot)
            for x in M["levels"]:
                long_rows.append([nm, st, x, "print", M["print"][x], M["n_print"][x], M["print_base"][x]])
                long_rows.append([nm, st, x, "scene", M["scene"][x], M["n_scene"][x], M["scene_base"][x]])
            summ_rows.append([nm, st, M["print_hi_base"], M["print_hi"], M["scene_drop"], M["scene_drop_worst"],
                              P["print_hi"]["diff"], P["print_hi"]["lo"], P["print_hi"]["hi"], P["scene_pos"]["diff"], P["scene_pos"]["lo"],
                              P["scene_pos"]["hi"], P["print_hi"]["n_clusters"]])
    hdr = ["variant", "set", "print_base_s>=0.04", "print_rule_s>=0.04", "scene_drop_pooled", "scene_drop_worst", "print_diff", "print_lo", "print_hi",
           "scene_diff", "scene_lo", "scene_hi", "n_clusters"]
    write_csv(f"{A.out}/variants_summary.csv", hdr, [[r[0], r[1]] + [round(x, 4) if isinstance(x, float) else x for x in r[2:]] for r in summ_rows])
    write_csv(f"{A.out}/variants_per_s.csv", ["variant", "set", "s", "class", "p3d", "n", "p3d_base"],
              [[r[0], r[1], r[2], r[3], round(r[4], 4), r[5], round(r[6], 4)] for r in long_rows])
    for st in ("oodtum", "oodeth", "oodtum_raw", "oodeth_raw"):
        print(f"== {st}")
        for r in summ_rows:
            if r[1] == st:
                print(f"  {r[0]:52s} print {r[2]:.3f}->{r[3]:.3f} [{r[6]:+.3f} ({r[7]:+.3f},{r[8]:+.3f})]  scene drop {r[4]:+.3f} worst {r[5]:+.3f} [{r[9]:+.3f} ({r[10]:+.3f},{r[11]:+.3f})]")
    return Td, sel, T


SENS = {   # constant -> (grid, builder(T, value) -> flat); the frozen value is marked in the output
    "tau (LR0 >)": ([0, 100, 500, 1000, 2000, 3000, 5000, 7500, 10000, 20000, 50000, 100000], 5000,
                    lambda T, v: flat_final(T, tau=v)),
    "lam_max (region gain <)": ([0.1, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.7, 1.0, 1.5], 0.3, lambda T, v: flat_final(T, lam_max=v)),
    "region minimum (points)": ([1, 25, 50, 100, 150, 200, 300, 450, 600], 100, lambda T, v: flat_final(T, min_pts=v)),
    "gate: rotation misfit > (px)": ([0.4, 0.6, 0.8, 1.0, 1.2, 1.6, 2.0, 3.0], 0.8, lambda T, v: flat_final(T, g=gate_of(T, A=v))),
    "gate: margin over fit (px)": ([0.0, 0.15, 0.3, 0.5, 0.75, 1.0, 1.5], 0.3, lambda T, v: flat_final(T, g=gate_of(T, M=v))),
    "gate: median fit <= (px)": ([0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 5.0], 1.5, lambda T, v: flat_final(T, g=gate_of(T, F=v))),
}


def sec_sens(A, Td=None, T=None):
    if Td is None:
        Td = load_table(f"{A.data}/tables/dev_vggt.npz", f"{A.data}/base/report_dev_v3_vggt.json", dev=True)
    if T is None:
        T = load_test(A, "vggt")
    long_rows, summ_rows = [], []
    for name, (grid, frozen, build) in SENS.items():
        for v in grid:
            dsum = dev_summary(Td, q_flat(Td, build(Td, v)))
            for st in ("oodtum", "oodeth"):
                Ts = sub(T, T["set"] == st)
                flat = build(Ts, v); q = q_flat(Ts, flat); M = test_metrics(Ts, q)
                for x in M["levels"]:
                    long_rows.append([name, v, int(v == frozen), st, x, "print", round(M["print"][x], 4), M["n_print"][x]])
                    long_rows.append([name, v, int(v == frozen), st, x, "scene", round(M["scene"][x], 4), M["n_scene"][x]])
                pr, sc = Ts["cls"] == "print", is_scene(Ts)
                summ_rows.append([name, v, int(v == frozen), st, round(M["print_hi"], 4), round(M["scene_drop"], 4), round(M["scene_drop_worst"], 4),
                                  round(float(flat[pr & (Ts["s"] >= 0.04)].mean()), 4), round(float(flat[sc & (Ts["s"] > 0)].mean()), 4),
                                  round(dsum[2], 4), round(dsum[0], 4), round(dsum[1], 4), int(passes(dsum))])
    write_csv(f"{A.out}/sens_per_s.csv", ["constant", "value", "frozen", "set", "s", "class", "p3d", "n"], long_rows)
    write_csv(f"{A.out}/sens_summary.csv", ["constant", "value", "frozen", "set", "test_print_p3d_s>=0.04", "test_scene_drop_pooled",
                                            "test_scene_drop_worst", "switch_rate_print_s>=0.04", "switch_rate_scene_s>0", "dev_print_p3d",
                                            "dev_scene_drop_pooled", "dev_scene_drop_worst", "dev_criterion_pass"], summ_rows)
    # joint tau x lam_max grid (test and dev pass)
    joint = []
    for t in (500, 1000, 2000, 3000, 5000, 10000, 20000):
        for lm in (0.2, 0.3, 0.4, 0.5, 0.7):
            dsum = dev_summary(Td, q_flat(Td, flat_final(Td, t, lm)))
            for st in ("oodtum", "oodeth"):
                Ts = sub(T, T["set"] == st); M = test_metrics(Ts, q_flat(Ts, flat_final(Ts, t, lm)))
                joint.append([t, lm, st, round(M["print_hi"], 4), round(M["scene_drop"], 4), round(M["scene_drop_worst"], 4), round(dsum[2], 4),
                              round(dsum[0], 4), round(dsum[1], 4), int(passes(dsum))])
    write_csv(f"{A.out}/sens_joint_tau_lammax.csv", ["tau", "lam_max", "set", "test_print_p3d_s>=0.04", "test_scene_drop_pooled",
                                                      "test_scene_drop_worst", "dev_print_p3d", "dev_scene_drop_pooled", "dev_scene_drop_worst",
                                                      "dev_criterion_pass"], joint)
    print("[sens] constant | value | TUM print / scene drop / worst | ETH print / scene drop / worst | dev print / drop (pass)")
    byk = {}
    for r in summ_rows:
        byk.setdefault((r[0], r[1]), {})[r[3]] = r
    for (name, v), d in byk.items():
        a, b = d["oodtum"], d["oodeth"]
        print(f"  {name:30s} {v:>8g}{'*' if a[2] else ' '} TUM {a[4]:.3f} {a[5]:+.3f} {a[6]:+.3f} | ETH {b[4]:.3f} {b[5]:+.3f} {b[6]:+.3f} | dev {a[9]:.3f} {a[10]:+.3f} ({'ok' if a[12] else 'fail'})")
    return Td, T


def auc_ties(pos, neg):
    """P(score_pos > score_neg) + 0.5 P(equal) (Mann-Whitney); scores may contain -inf ties."""
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    r = rankdata(np.r_[pos, neg])
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def roc_points(pos, neg):
    """(threshold, FPR, TPR) for 'switch when score >= thr' over the distinct score values (descending)."""
    thr = np.unique(np.r_[pos, neg])[::-1]
    return [(float(t), float((neg >= t).mean()), float((pos >= t).mean())) for t in thr]


def tpr_at_fpr(pos, neg, f):
    pts = [(fp, tp) for _, fp, tp in roc_points(pos, neg) if fp <= f + 1e-12]
    return max([tp for _, tp in pts] or [0.0])


def detection_scores(T):
    """name -> score vector (higher = more print-like; -inf = never switched)."""
    g = T["gate"] == 1; rm = rmax_of(T)
    ninf = -np.inf
    sc = {"RBA: LR0 (gate, LR order, region rule)": np.where(g & (T["lr0"] >= T["lrm"]) & (rm < LAM_MAX), T["lr0"], ninf),
          "RBA: -max region gain (gate, LR0 > tau)": np.where(g & (T["lr0"] > TAU) & (T["lr0"] >= T["lrm"]) & (rm == rm), -np.nan_to_num(rm, nan=9), ninf),
          "base model relief ratio q (-q)": -T["q"],
          "SIFT off-plane fraction (-)": np.where(np.isnan(T["sift_opf"]), ninf, -T["sift_opf"])}
    if not np.isnan(T["cls_stats"]).all():
        k = np.nanargmax(np.where(np.isnan(T["info"][:, :, 1]), -1, T["info"][:, :, 1]), axis=1)
        cs = T["cls_stats"][np.arange(T["n"]), k]
        opf = np.where(np.isnan(cs[:, 5]), ninf, -cs[:, 5])
        sc["RAFT off-plane fraction (-)"] = opf
        sc["RAFT off-plane + our gate"] = np.where(g, opf, ninf)
        sc["RAFT GRIC(H)-GRIC(F) (-)"] = np.where(np.isnan(cs[:, 3]), ninf, -cs[:, 3])
        sc["RAFT homography inlier ratio"] = np.where(np.isnan(cs[:, 0]), ninf, cs[:, 0])
    return sc


def sec_detect(A, T=None):
    if T is None:
        T = load_test(A, "vggt")
    rng = np.random.default_rng(1)
    auc_rows, op_rows, roc_rows, err_rows, abst_rows = [], [], [], [], []
    for st in ("oodtum", "oodeth"):
        Ts = sub(T, T["set"] == st)
        scores = detection_scores(Ts)
        pr, sc_m, s = Ts["cls"] == "print", is_scene(Ts), Ts["s"]
        flat = flat_final(Ts)
        scenes = sorted(set(Ts["scene"])); cl = np.array([scenes.index(x) for x in Ts["scene"]])
        groups = [("s=%g" % x, s == x) for x in sorted(set(s))] + [("s>=0.04", s >= 0.04), ("s>0", s > 0)]
        for gname, gm in groups:
            P_, N_ = pr & gm, sc_m & gm
            if not P_.any() or not N_.any():
                continue
            fpr_star, tpr_star = float(flat[N_].mean()), float(flat[P_].mean())
            op_rows.append([st, gname, int(P_.sum()), int(N_.sum()), round(tpr_star, 4), round(fpr_star, 4)])
            for nm, v in scores.items():
                a = auc_ties(v[P_], v[N_])
                # cluster bootstrap of the AUC
                bs = []
                for _ in range(300):
                    pick = rng.integers(0, len(scenes), len(scenes))
                    idx = np.concatenate([np.nonzero(cl == c)[0] for c in pick])
                    bs.append(auc_ties(v[idx][P_[idx]], v[idx][N_[idx]]))
                lo, hi = np.nanpercentile(bs, [2.5, 97.5])
                auc_rows.append([st, gname, nm, round(a, 4), round(float(lo), 4), round(float(hi), 4), round(tpr_at_fpr(v[P_], v[N_], fpr_star), 4)])
            if gname == "s>=0.04":
                for nm in ("RBA: LR0 (gate, LR order, region rule)", "RBA: -max region gain (gate, LR0 > tau)", "SIFT off-plane fraction (-)"):
                    for thr, fp, tp in roc_points(scores[nm][P_], scores[nm][N_]):
                        roc_rows.append([st, nm, thr, round(fp, 5), round(tp, 5)])
        # relief error before / after (target 1 for scenes with GT relief >= 0.02, 0 for prints), clipped at 2
        for x in sorted(set(s)):
            for cname, m, tgt in (("print", pr & (s == x), 0.0), ("scene", sc_m & (s == x), 1.0)):
                if not m.any():
                    continue
                e0 = np.abs(Ts["q"][m] - tgt); e1 = np.abs(q_flat(Ts, flat)[m] - tgt)
                err_rows.append([st, x, cname, int(m.sum()), round(float(np.median(e0)), 4), round(float(np.median(e1)), 4),
                                 round(float(np.minimum(e0, 2).mean()), 4), round(float(np.minimum(e1, 2).mean()), 4)])
        # abstention breakdown of the frozen rule
        g = Ts["gate"] == 1; fl = Ts["flag"]
        order = (Ts["lr0"] > TAU) & (Ts["lr0"] >= Ts["lrm"]); reg = rmax_of(Ts) < LAM_MAX
        cats = {"flat": flat, "keep_LR": g & ~order, "keep_region": g & order & ~reg, "abstain_poor_fit(flag2)": fl == 2,
                "abstain_no_evidence(flag0)": fl == 0}
        for x in sorted(set(s)):
            for cname, m in (("print", pr & (s == x)), ("scene", sc_m & (s == x)), ("scene_near_planar", (Ts["cls"] == "scene") & (Ts["rel"] < 0.02) & (s == x))):
                if m.any():
                    abst_rows.append([st, x, cname, int(m.sum())] + [round(float(v[m].mean()), 4) for v in cats.values()])
    # calibration transfer: threshold set on one set (FPR <= 1% on its scenes with s >= 0.04), applied to the other set
    xfer = []
    names = ["RAFT homography inlier ratio", "RAFT off-plane fraction (-)", "RAFT off-plane + our gate", "SIFT off-plane fraction (-)",
             "RBA: LR0 (gate, LR order, region rule)", "RBA: -max region gain (gate, LR0 > tau)"]
    sets = {st: sub(T, T["set"] == st) for st in ("oodtum", "oodeth")}
    scs = {st: detection_scores(Ts) for st, Ts in sets.items()}
    for src, dst in (("oodtum", "oodeth"), ("oodeth", "oodtum")):
        Ss, Sd = sets[src], sets[dst]
        for nm in names:
            if nm not in scs[src]:
                continue
            vs, vd = scs[src][nm], scs[dst][nm]
            Ps, Ns = (Ss["cls"] == "print") & (Ss["s"] >= 0.04), is_scene(Ss) & (Ss["s"] >= 0.04)
            ok = [(t, fp, tp) for t, fp, tp in roc_points(vs[Ps], vs[Ns]) if fp <= 0.01]
            thr = min(ok, key=lambda r: r[0])[0] if ok else np.inf
            Pd, Nd = (Sd["cls"] == "print") & (Sd["s"] >= 0.04), is_scene(Sd) & (Sd["s"] >= 0.04)
            N_small = is_scene(Sd) & (Sd["s"] > 0) & (Sd["s"] < 0.04); N0 = (Sd["cls"] == "scene") & (Sd["rel"] >= 0.02) & (Sd["s"] == 0)
            xfer.append([src, dst, nm, thr if np.isfinite(thr) else "inf", round(float((vd[Pd] >= thr).mean()), 4), round(float((vd[Nd] >= thr).mean()), 4),
                         round(float((vd[N_small] >= thr).mean()), 4), round(float((vd[N0] >= thr).mean()), 4)])
    write_csv(f"{A.out}/detect_transfer.csv", ["calibrated_on", "applied_to", "score", "threshold", "tpr_prints_s>=0.04", "fpr_scenes_s>=0.04",
                                              "fpr_scenes_0<s<0.04", "fpr_scenes_s=0"], xfer)
    print("[detect] calibration transfer (threshold at FPR<=1% on the source set, applied to the target):")
    for r in xfer:
        print("   ", r)
    write_csv(f"{A.out}/detect_auc.csv", ["set", "group", "score", "auc", "auc_lo", "auc_hi", "tpr_at_frozen_fpr"], auc_rows)
    write_csv(f"{A.out}/detect_operating_point.csv", ["set", "group", "n_print", "n_scene", "tpr_prints_switched", "fpr_scenes_switched"], op_rows)
    write_csv(f"{A.out}/detect_roc_s_ge_0.04.csv", ["set", "score", "threshold", "fpr", "tpr"], roc_rows)
    write_csv(f"{A.out}/detect_relief_error.csv", ["set", "s", "class", "n", "median_err_base", "median_err_rba", "mean_clipped_err_base",
                                                    "mean_clipped_err_rba"], err_rows)
    write_csv(f"{A.out}/detect_abstention.csv", ["set", "s", "class", "n", "flat", "keep_LR", "keep_region", "abstain_poor_fit_flag2",
                                                   "abstain_no_evidence_flag0"], abst_rows)
    for st in ("oodtum", "oodeth"):
        print(f"[detect] {st}: AUC (s>=0.04 / s=0.08) and TPR at the frozen rule's FPR")
        for r in auc_rows:
            if r[0] == st and r[1] in ("s>=0.04",):
                r8 = next(x for x in auc_rows if x[0] == st and x[1] == "s=0.08" and x[2] == r[2])
                print(f"   {r[2]:44s} AUC {r[3]:.3f} [{r[4]:.3f},{r[5]:.3f}]  s=0.08 {r8[3]:.3f}  TPR@FPR* {r[6]:.3f}")
        print("   operating point:", [(r[1], r[4], r[5]) for r in op_rows if r[0] == st])
    return T


def sec_runtime(A):
    rows = []
    for m in MODELS:
        T = load_test(A, m)
        T = sub(T, np.isin(T["set"], ["oodtum", "oodeth"]))          # the processed (h2 sigma2) copy once; raw copies are the same runs again
        r = T["runtime"][(T["has_rba"] == 1) & np.isfinite(T["runtime"])]
        mr = T["model_runtime"][np.isfinite(T["model_runtime"])]
        rows.append([m, len(r), round(float(np.median(r)), 2), round(float(np.percentile(r, 90)), 2), round(float(np.percentile(r, 99)), 2),
                     round(float(r.mean()), 2), round(float(r.max()), 1), round(float(np.median(mr)), 2) if len(mr) else None])
        for st in ("oodtum", "oodeth"):
            rr = T["runtime"][(T["set"] == st) & (T["has_rba"] == 1) & np.isfinite(T["runtime"])]
            rows.append([f"{m}/{st}", len(rr), round(float(np.median(rr)), 2), round(float(np.percentile(rr, 90)), 2), round(float(np.percentile(rr, 99)), 2),
                         round(float(rr.mean()), 2), round(float(rr.max()), 1), None])
    write_csv(f"{A.out}/runtime.csv", ["model", "n_sequences", "median_s", "p90_s", "p99_s", "mean_s", "max_s", "model_inference_median_s"], rows)
    print("[runtime] model n median p90 p99 mean max | base-model inference median")
    for r in rows:
        print("  ", r)
    return rows


def sec_permodel(A):
    out_rows, md = [], []
    tabs = {m: load_test(A, m) for m in MODELS}
    for m, T in tabs.items():
        for st in ("oodtum", "oodeth"):
            Ts = sub(T, T["set"] == st)
            flat = flat_final(Ts); q = q_flat(Ts, flat); M = test_metrics(Ts, q); P = paired_vs_base(Ts, q, Boot(Ts["scene"]))
            scp_, prh = is_scene(Ts) & (Ts["s"] > 0), (Ts["cls"] == "print") & (Ts["s"] >= 0.04)
            err = lambda qq, tgt, mm: float(np.minimum(np.abs(qq[mm] - tgt), 2).mean())          # continuous relief error, clipped at 2
            out_rows.append([m, st, M["print_base"][0.08], M["print"][0.08], M["print_hi_base"], M["print_hi"], M["scene_pos_base"], M["scene_pos"],
                             M["scene_drop"], M["scene_drop_worst"], P["scene_pos"]["lo"], P["scene_pos"]["hi"], P["print_hi"]["diff"], P["print_hi"]["lo"],
                             P["print_hi"]["hi"], float(flat[prh].mean()), float(flat[scp_].mean()), int(Ts["n"]),
                             err(Ts["q"], 1.0, scp_), err(q, 1.0, scp_), err(Ts["q"], 0.0, prh), err(q, 0.0, prh),
                             float((Ts["q"][scp_ & (Ts["q"] > 0.5)] > 1.5).mean())])
    hdr = ["model", "set", "print_s0.08_base", "print_s0.08_rule", "print_hi_base", "print_hi_rule", "scene_pos_base", "scene_pos_rule", "scene_drop_pooled",
           "scene_drop_worst", "scene_drop_ci_lo(diff)", "scene_drop_ci_hi(diff)", "print_diff", "print_lo", "print_hi", "switch_rate_prints_s>=0.04",
           "switch_rate_scenes_s>0", "n_rows", "scene_relief_err_base", "scene_relief_err_rule", "print_relief_err_base", "print_relief_err_rule",
           "share_3D_scenes_with_q>1.5"]
    write_csv(f"{A.out}/permodel_summary.csv", hdr, [[r[0], r[1]] + [round(x, 4) if isinstance(x, float) else x for x in r[2:]] for r in out_rows])
    print("[permodel] model set | print s=0.08 base->rule | print s>=0.04 base->rule | scene drop pooled / worst | switch prints / scenes")
    for r in out_rows:
        print(f"   {r[0]:12s} {r[1]:7s} {r[2]:.3f}->{r[3]:.3f} | {r[4]:.3f}->{r[5]:.3f} | {r[8]:+.3f} / {r[9]:+.3f} | {r[15]:.3f} / {r[16]:.3f}")
    # diagnostics of the extra scene loss on ETH3D
    diag = {}
    V = sub(tabs["vggt"], tabs["vggt"]["set"] == "oodeth")
    vkey = {(it, float(s), c): i for i, (it, s, c) in enumerate(zip(V["item"], V["s"], V["cls"]))}
    vflat = flat_final(V)
    for m in ("mapanything", "cut3r", "pi3", "pi3x", "da3", "dust3r", "vggt"):
        T = tabs[m]; Ts = sub(T, T["set"] == "oodeth")
        flat = flat_final(Ts); b3 = Ts["q"] > 0.5
        sc = is_scene(Ts) & (Ts["s"] > 0)
        lost = sc & b3 & flat                                   # scenes the rule turns from 3D to flat (the drop in P(3D))
        kept = sc & b3 & ~flat
        d = {"n_scene_rows_3D_in_base": int((sc & b3).sum()), "lost": int(lost.sum()), "lost_rate": float(lost.sum() / max((sc & b3).sum(), 1))}
        recs = {}
        for r_, s_ in zip(Ts["rec"][lost], Ts["s"][lost]):
            recs.setdefault(r_, []).append(float(s_))
        n_rec_base = {r_: int((sc & b3 & (Ts["rec"] == r_)).sum()) for r_ in recs}
        d["lost_by_recording"] = sorted([(r_, len(v), n_rec_base[r_], round(len(v) / n_rec_base[r_], 3), sorted(set(v))) for r_, v in recs.items()],
                                        key=lambda x: -x[1])[:12]
        tot = lost.sum()
        top3 = sum(x[1] for x in d["lost_by_recording"][:3])
        d["top3_recordings_share_of_lost"] = float(top3 / max(tot, 1))
        d["lost_by_s"] = {float(x): int((lost & (Ts["s"] == x)).sum()) for x in sorted(set(Ts["s"])) if x > 0}
        d["lost_rate_by_s"] = {float(x): round(float((lost & (Ts["s"] == x)).sum() / max((sc & b3 & (Ts["s"] == x)).sum(), 1)), 4) for x in sorted(set(Ts["s"])) if x > 0}
        rm = rmax_of(Ts)
        fs1 = Ts["hyp_params"][:, 0, 3]                          # focal scale of the lam = 1 (model) hypothesis
        def stat(mask):
            if not mask.any():
                return None
            return {"n": int(mask.sum()), "gate": 1.0, "lr0_median": float(np.median(Ts["lr0"][mask])), "lr0_p10_p90": np.percentile(Ts["lr0"][mask], [10, 90]).round(1).tolist(),
                    "rmax_median": float(np.nanmedian(rm[mask])), "rel_median": float(np.median(Ts["rel"][mask])), "q_median": float(np.median(Ts["q"][mask])),
                    "z_med_median": float(np.median(Ts["zmed"][mask])), "rot_deg_median": float(np.nanmedian(Ts["rot_max"][mask])),
                    "fs_model_at_bound": float(np.mean((fs1[mask] < 0.805) | (fs1[mask] > 1.245))),
                    "fit_err_median": float(np.nanmedian(np.nanmedian(Ts["info"][mask][:, :, 2], 1))), "rot_err_max_median": float(np.median(Ts["rot"][mask])),
                    "cost1_median": float(np.median(Ts["hyp"][mask][:, 1])), "cost0_median": float(np.median(Ts["hyp"][mask][:, 2])),
                    "sigma_median": float(np.median(Ts["hyp"][mask][:, 4]))}
        d["stats_lost"], d["stats_kept_gate_open"] = stat(lost), stat(kept & (Ts["gate"] == 1))
        base3 = sc & b3
        d["lost_rate_by_q"] = {lab: [int(lost[base3 & (Ts["q"] >= lo) & (Ts["q"] < hi)].sum()), int((base3 & (Ts["q"] >= lo) & (Ts["q"] < hi)).sum())]
                               for lab, lo, hi in (("q<1.2", 0.5, 1.2), ("1.2-1.5", 1.2, 1.5), ("1.5-2", 1.5, 2.0), (">=2", 2.0, 1e9))}
        d["lost_rate_by_gt_relief"] = {lab: [int(lost[base3 & (Ts["rel"] >= lo) & (Ts["rel"] < hi)].sum()), int((base3 & (Ts["rel"] >= lo) & (Ts["rel"] < hi)).sum())]
                                       for lab, lo, hi in (("rel<0.05", 0.0, 0.05), ("0.05-0.10", 0.05, 0.10), (">=0.10", 0.10, 9.0))}
        d["lost_relief_err_before_after"] = [float(np.abs(Ts["q"][lost] - 1).mean()) if lost.any() else None, 1.0 if lost.any() else None]
        if m != "vggt":
            idx = [vkey.get((it, float(s_), "scene")) for it, s_ in zip(Ts["item"][lost], Ts["s"][lost])]
            same = [vflat[i] for i in idx if i is not None]
            d["lost_also_flattened_by_vggt"] = float(np.mean(same)) if same else None
            d["n_matched_in_vggt"] = len(same)
            # VGGT's own rate on the same items (both 3D in the base model, same keys)
            allk = [vkey.get((it, float(s_), "scene")) for it, s_ in zip(Ts["item"][sc & b3], Ts["s"][sc & b3])]
            vs = [vflat[i] for i in allk if i is not None]
            d["vggt_flat_rate_on_same_items"] = float(np.mean(vs)) if vs else None
        # model-specific tau that would bring the scene drop under 2 points
        taus = [5000, 7500, 10000, 15000, 20000, 30000, 50000, 100000]
        d["scene_drop_vs_tau"] = {t: round(test_metrics(Ts, q_flat(Ts, flat_final(Ts, tau=t)))["scene_drop"], 4) for t in taus}
        d["print_hi_vs_tau"] = {t: round(test_metrics(Ts, q_flat(Ts, flat_final(Ts, tau=t)))["print_hi"], 4) for t in taus}
        diag[m] = d
    json.dump(diag, open(f"{A.out}/permodel_eth_diagnostics.json", "w"), indent=1, default=float)
    for m, d in diag.items():
        print(f"[permodel/{m}] ETH lost {d['lost']}/{d['n_scene_rows_3D_in_base']} = {d['lost_rate']:.3f}; top3 recordings share {d['top3_recordings_share_of_lost']:.2f}; by s {d['lost_rate_by_s']}")
        print("     top recordings:", d["lost_by_recording"][:6])
        print("     lost:", d["stats_lost"]); print("     kept(gate open):", d["stats_kept_gate_open"])
        if "lost_also_flattened_by_vggt" in d:
            print(f"     lost also flattened by VGGT: {d['lost_also_flattened_by_vggt']} (n {d['n_matched_in_vggt']}); VGGT flat rate on the same 3D items {d['vggt_flat_rate_on_same_items']}")
        print("     scene drop vs tau:", d["scene_drop_vs_tau"], "print_hi:", d["print_hi_vs_tau"])
    return tabs, diag


def sec_env(A, T=None):
    if T is None:
        T = load_test(A, "vggt")
    rows, per_env = [], []
    levels = [("recording", "rec"), ("scene (ood_scenes.py, as reported)", "scene"), ("environment (coarse)", "env")]
    for st in ("oodtum", "oodeth", "both"):
        Ts = sub(T, np.isin(T["set"], ["oodtum", "oodeth"]) if st == "both" else T["set"] == st)
        q = q_flat(Ts, flat_final(Ts))
        for lname, key in levels:
            boot = Boot(Ts[key], B=10000)
            P = paired_vs_base(Ts, q, boot)
            for k in ("print_hi", "print_s0.08", "scene_pos"):
                rows.append([st, lname, k, boot.C, round(P[k]["diff"], 4), round(P[k]["lo"], 4), round(P[k]["hi"], 4), P[k]["n"]])
    write_csv(f"{A.out}/env_bootstrap.csv", ["set", "cluster_level", "metric", "n_clusters", "diff", "lo", "hi", "n_rows"], rows)
    # per-environment effects and leave-one-environment-out
    Ts = sub(T, np.isin(T["set"], ["oodtum", "oodeth"]))
    flat = flat_final(Ts); q = q_flat(Ts, flat); b3, o3 = Ts["q"] > 0.5, q > 0.5
    pr, sc, s = Ts["cls"] == "print", is_scene(Ts), Ts["s"]
    envs = sorted(set(Ts["env"]))
    for e in envs:
        m = Ts["env"] == e
        hi, pos = m & pr & (s >= 0.04), m & sc & (s > 0)
        per_env.append([e, len(set(Ts["rec"][m])), len(set(Ts["scene"][m])), int(hi.sum()), round(float(b3[hi].mean()), 4), round(float(o3[hi].mean()), 4),
                        round(float(o3[hi].mean() - b3[hi].mean()), 4), int(pos.sum()), round(float(b3[pos].mean() - o3[pos].mean()), 4)])
    write_csv(f"{A.out}/env_per_environment.csv", ["environment", "n_recordings", "n_scenes", "n_prints_s>=0.04", "print_base", "print_rule", "print_diff",
                                                    "n_scenes_s>0", "scene_drop"], per_env)
    loeo = []
    for e in envs:
        m = Ts["env"] != e
        hi, pos = m & pr & (s >= 0.04), m & sc & (s > 0)
        loeo.append([e, round(float(o3[hi].mean() - b3[hi].mean()), 4), round(float(b3[pos].mean() - o3[pos].mean()), 4)])
    write_csv(f"{A.out}/env_leave_one_out.csv", ["left_out", "print_diff", "scene_drop"], loeo)
    # membership table (for the author to correct)
    members = sorted({(e_, r_, sc_) for e_, r_, sc_ in zip(Ts["env"], Ts["rec"], Ts["scene"])})
    write_csv(f"{A.out}/env_membership.csv", ["environment", "recording", "scene_cluster"], members)
    print("[env] set | level | metric | clusters | diff [lo, hi]")
    for r in rows:
        print("   ", r)
    print("[env] per environment:"); [print("   ", r) for r in per_env]
    print("[env] leave-one-environment-out print diff range:", min(x[1] for x in loeo), max(x[1] for x in loeo), "scene drop range:", min(x[2] for x in loeo), max(x[2] for x in loeo))
    return rows


def richness_flat(T, G, tau, lam_max):
    """Relief-richness rule with K = G*G region gains: gate, LR0 > tau, LR0 >= LR-1, every region with >= 900 / K points has gain < lam_max
    (K = 9 gives the frozen 100-point minimum; G = 1 uses the single free-fit gain)."""
    K = G * G
    if G == 1:
        return flat_lr(T, tau) & (T["lam"] < lam_max)
    lam, n = T["regions"][:, :K, 0], T["regions"][:, :K, 1]
    ok = n >= max(1, int(round(900 / K)))
    rm = np.where(ok, lam, -np.inf).max(1); rm[~ok.any(1)] = np.nan
    return flat_lr(T, tau) & (rm < lam_max)


def sec_richness(A):
    """Print flattening at the dev scene criterion vs the number of region gains K in {1, 4, 9, 16, 36}. K = 1 and 9 come from the existing runs
    (restricted to the subset of the new runs); K = 4, 16, 36 need tables/rich_G{2,4,6}_{dev,test}.npz (rigor_extract.py --kmax 36 on the Quartz
    runs of rigor_richness_prep.py). Dev picks (tau, lam_max in {0.3, 0.5, 0.7}) by the pre-registered criterion, applied once to test; paired CI of
    every K against K = 9 on the same test items (scene-cluster bootstrap). tables/rich_G3_dev.npz (G = 3 rerun on dev) measures the run-to-run noise
    of the decision (the RBA subsamples 1500 points with a per-process seed)."""
    Td = load_table(f"{A.data}/tables/dev_vggt.npz", f"{A.data}/base/report_dev_v3_vggt.json", dev=True)
    Tt = load_test(A, "vggt"); Tt = sub(Tt, np.isin(Tt["set"], ["oodtum", "oodeth"]))
    ex = lambda G, nm: os.path.exists(f"{A.data}/tables/rich_G{G}_{nm}.npz")
    have = {G: ex(G, "dev") and ex(G, "test") for G in (2, 4, 6)}
    if not any(have.values()):
        print("[richness] new runs (G = 2, 4, 6) not available: waiting for Quartz (rigor_richness_prep.py prints the sbatch lines); K = 1 and 9 only")
    key = lambda T_: [(it, round(float(x), 4), c) for it, x, c in zip(T_["item"], T_["s"], T_["cls"])]
    keys = None
    if any(have.values()):
        G0 = [G for G in have if have[G]][0]
        Tk = load_table(f"{A.data}/tables/rich_G{G0}_test.npz", f"{A.data}/base/report_v3_vggt.json")
        keys = set(key(Tk))
    tabs = {}
    for G in (1, 2, 3, 4, 6):
        if G in (2, 4, 6) and not have[G]:
            continue
        D = Td if G in (1, 3) else load_table(f"{A.data}/tables/rich_G{G}_dev.npz", f"{A.data}/base/report_dev_v3_vggt.json", dev=True)
        Tg = Tt if G in (1, 3) else load_table(f"{A.data}/tables/rich_G{G}_test.npz", f"{A.data}/base/report_v3_vggt.json")
        if G in (1, 3) and keys is not None:
            Tg = sub(Tg, np.array([k in keys for k in key(Tg)]))
        tabs[G] = (D, Tg)
    picks = {}
    for G, (D, Tg) in tabs.items():
        res = [((t, lm), dev_summary(D, q_flat(D, richness_flat(D, G, t, lm)))) for t in TAUS for lm in (0.3, 0.5, 0.7)]
        ok = [r for r in res if passes(r[1])]
        picks[G] = (min(ok, key=lambda r: (r[1][2], r[1][0])) if ok else None)
    # reference K = 9 on the test subset, indexed by key
    D9, T9 = tabs[3]
    t9, lm9 = picks[3][0]
    q9 = q_flat(T9, richness_flat(T9, 3, t9, lm9)); idx9 = {k: i for i, k in enumerate(key(T9))}
    rows = []

    def add_row(label, pick_txt, ds, Tg, qg_all):
        row = [label, pick_txt, round(ds[2], 4), round(ds[0], 4), round(ds[1], 4)]
        kg = key(Tg)
        for st in ("oodtum", "oodeth"):
            m = Tg["set"] == st
            Ts = sub(Tg, m); M = test_metrics(Ts, qg_all[m])
            sel = np.array([i for i in range(Tg["n"]) if m[i] and kg[i] in idx9]); ref = np.array([idx9[kg[i]] for i in sel])
            boot = Boot([Tg["scene"][i] for i in sel]); pr = (Tg["cls"][sel] == "print") & (Tg["s"][sel] >= 0.04)
            d = boot.diff(pr, qg_all[sel] > 0.5, q9[ref] > 0.5)
            row += [round(M["print_hi"], 4), round(M["scene_drop"], 4), f"{d['diff']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}]"]
        rows.append(row)

    for G, (D, Tg) in tabs.items():
        if picks[G] is None:
            rows.append([G * G, "none passes"]); continue
        (t, lm), ds = picks[G]
        add_row(G * G, f"tau={t:g}, lam_max={lm:g}", ds, Tg, q_flat(Tg, richness_flat(Tg, G, t, lm)))
    # references on the same items: the frozen rule (K = 9, tau 5000) and a single gain with the 3 px observability floor
    add_row("9 (frozen)", "tau=5000, lam_max=0.3", dev_summary(Td, q_flat(Td, flat_final(Td))), T9, q_flat(T9, flat_final(T9)))
    add_row("1 + 3 px floor", "tau=5000, P=3 px", dev_summary(Td, q_flat(Td, flat_single(Td, 5000, 3))), T9, q_flat(T9, flat_single(T9, 5000, 3)))
    write_csv(f"{A.out}/richness.csv", ["K", "dev_pick", "dev_print_p3d", "dev_scene_drop", "dev_scene_drop_worst", "test_TUM_print_p3d", "test_TUM_scene_drop",
                                       "test_TUM_print_diff_vs_K9", "test_ETH_print_p3d", "test_ETH_scene_drop", "test_ETH_print_diff_vs_K9"], rows)
    for r in rows:
        print("[richness]", r)
    # noise control: the frozen rule on the G = 3 rerun of dev vs the stored dev run
    if ex(3, "dev"):
        C = load_table(f"{A.data}/tables/rich_G3_dev.npz", f"{A.data}/base/report_dev_v3_vggt.json", dev=True)
        io = {k: i for i, k in enumerate(key(Td))}
        pairs = [(i, io[k]) for i, k in enumerate(key(C)) if k in io]
        a = np.array([p_[0] for p_ in pairs]); b = np.array([p_[1] for p_ in pairs])
        fc, fo = flat_final(C)[a], flat_final(Td)[b]
        ok_ = np.isfinite(C["lr0"][a]) & np.isfinite(Td["lr0"][b])
        rho = float(np.corrcoef(rankdata(C["lr0"][a][ok_]), rankdata(Td["lr0"][b][ok_]))[0, 1])      # Spearman rank correlation of LR0
        sc_c, sc_o = dev_summary(C, q_flat(C, flat_final(C))), dev_summary(Td, q_flat(Td, flat_final(Td)))
        print(f"[richness/noise] G=3 rerun vs stored dev run: {len(pairs)} sequences, frozen-rule decision identical {float((fc == fo).mean()):.4f} "
              f"({int((fc != fo).sum())} differ), gate identical {float((C['gate'][a] == Td['gate'][b]).mean()):.4f}, Spearman of LR0 {rho:.4f} ({int((~ok_).sum())} non-finite); "
              f"dev (pooled drop, worst, print) rerun {tuple(round(x, 4) for x in sc_c)} vs stored {tuple(round(x, 4) for x in sc_o)}")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="dir with tables/*.npz and base/report_*.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--section", default="all")
    A = ap.parse_args()
    os.makedirs(A.out, exist_ok=True)
    if A.section == "dev":
        sec_dev(A)
    if A.section in ("variants", "all"):
        sec_variants(A)
    if A.section in ("sens", "all"):
        sec_sens(A)
    if A.section in ("detect", "all"):
        sec_detect(A)
    if A.section in ("runtime", "all"):
        sec_runtime(A)
    if A.section in ("permodel", "all"):
        sec_permodel(A)
    if A.section in ("env", "all"):
        sec_env(A)
    if A.section in ("richness", "all"):
        sec_richness(A)


if __name__ == "__main__":
    main()
