"""H8 / H13 / H14 (advisor review 8 Nov): the numbers of Table 1 under the final rule K2, with intervals, from the saved
decision-free RBA tables. CPU only, no new model run.

K2 (author decision 24 Oct 16:39, ops/reports/F9_fitcheck.md): the frozen rule with fit-check fix (a) at c = 0. A frame is
usable when it has >= 30 RAFT matches (rotation misfit rho_k = info[k, 1] > 0 and a finite fit error); the window needs
>= min(2, nf) usable frames (nf = non-reference frames); the translation gate (rho > 0.8 px and rho > e + 0.3 px) and the fit
check (median fit error over usable frames <= 1.5 px) use usable frames only; the switch (LR0 > 5000, LR0 >= LR-1, every 3x3
region with >= 100 points has gain < 0.3) is unchanged. At c = 0 the per-frame threshold max(1.5 px, c * D_k) of
f9_fitcheck.gate_f9 is 1.5 px, so the model cameras (f9_extract_cams.py) are not needed: gate_k2() below is
gate_f9(T, 0, "min2nf") without the camera join. The unit test checks bit-identity on VGGT, the only model with a camera file;
this is what lets K2 run on the six other models.

Per model and test set (OOD v2 processed twins, TUM and ETH3D; scenes = scene twins with GT relief >= 0.02, as everywhere):
  print P(3D) at s = 0.08 (base, K2) and over s >= 0.04; scene cost = drop of scene P(3D) over s > 0, pooled (row-weighted, the
  R9 test_metrics definition) and at the worst level with >= 30 scenes; real scenes flattened (%) = share of scene rows the
  rule switches to flat (pooled over s > 0, and by band). Intervals: 95% percentile cluster bootstrap with
  rigor_tables.Boot (2,000 draws, seed 0, the draws of R9 / F9 / Supp. A); clusters = ood_scenes.py physical scenes (primary,
  as in the paper) and recordings (secondary). Worst-level intervals are for the drop at the level that is worst in the
  sample (the level is not re-picked per draw).
Also: Wilson score intervals for count results, what the K2 fit check closes (Supp. ablation), one-at-a-time sensitivity of
tau and lam_max under K2 (dev and test), and the dev-grid optimum tau = 2000 under K2.

Usage: python h13_table1_k2.py --data ops/reports/scratch_results/rigor --out ops/reports/H13_data
       (--data holds tables/test_<model>.npz, tables/dev_vggt.npz, base/report_v3_<model>.json, base/report_dev_v3_vggt.json)
"""
import argparse, csv, json, os, sys, warnings
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rigor_tables import (load_table, sub, flat_final, is_scene, Boot, MODELS, ROT_ABS, ROT_MARGIN, FIT_MAX, TAU, LAM_MAX,
                          test_metrics, q_flat, dev_summary, passes)

SETS = ("oodtum", "oodeth")
Z95 = 1.959963984540054


# ----------------------------------------------------------------------------------------------------------------- rule
def gate_parts(T):
    """(enough usable frames, translation evidence on a usable frame, fit check passes) of K2 at c = 0."""
    rot, fit = T["info"][:, :, 1], T["info"][:, :, 2]
    use = np.isfinite(rot) & (rot > 0) & np.isfinite(fit)
    need = np.minimum(2, np.isfinite(T["info"][:, :, 0]).sum(1))
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        evid = (rot > ROT_ABS) & (rot > fit + ROT_MARGIN) & use
        med = np.nanmedian(np.where(use, fit / FIT_MAX, np.nan), axis=1)      # gate_f9 at c = 0: threshold max(1.5, 0 * D_k) = 1.5 px
    return use.sum(1) >= need, evid.any(1), med <= 1.0


def gate_k2(T):
    a, b, c = gate_parts(T)
    return a & b & c


def flat_k2(T, tau=TAU, lam_max=LAM_MAX):
    return flat_final(T, tau, lam_max, g=gate_k2(T))


# ----------------------------------------------------------------------------------------------------------------- stats
def wilson(k, n, z=Z95):
    """Wilson score interval for k successes in n trials (Wilson 1927)."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def bmean(boot, m, a):
    """Cluster-bootstrap mean of a over rows m (Boot.diff against zeros); None if m is empty."""
    if not m.any():
        return None
    return boot.diff(m, a.astype(float), np.zeros(len(a)))


def bdiff(boot, m, a, b):
    if not m.any():
        return None
    return boot.diff(m, a.astype(float), b.astype(float))


def cells(T, flat, key="scene"):
    """Table 1 cells (and the H14 column) for one model and set, with cluster-bootstrap intervals over T[key]."""
    boot = Boot(T[key])
    b3, o3 = T["q"] > 0.5, np.where(flat, 0.0, T["q"]) > 0.5
    pr, sc, s = T["cls"] == "print", is_scene(T), T["s"]
    p08 = pr & np.isclose(s, 0.08)
    out = {"n_rows": int(T["n"]), "n_clusters": boot.C,
           "print_s0.08_base": bmean(boot, p08, b3), "print_s0.08_rule": bmean(boot, p08, o3), "print_s0.08_diff": bdiff(boot, p08, o3, b3),
           "print_hi_base": bmean(boot, pr & (s >= 0.04), b3), "print_hi_rule": bmean(boot, pr & (s >= 0.04), o3),
           "scene_cost_pooled": bdiff(boot, sc & (s > 0), b3, o3)}
    lev = [x for x in sorted(set(s)) if x > 0 and (sc & (s == x)).sum() >= 30]
    drops = {x: b3[sc & (s == x)].mean() - o3[sc & (s == x)].mean() for x in lev}
    xw = max(drops, key=lambda x: (drops[x], -x)) if drops else None
    out["scene_cost_worst"] = None if xw is None else bdiff(boot, sc & (s == xw), b3, o3) | {"s": float(xw)}
    for nm, m in (("pooled", sc & (s > 0)), ("small", sc & (s > 0) & (s < 0.04)), ("hi", sc & (s >= 0.04)), ("s0", sc & (s == 0))):
        out[f"scenes_flat_{nm}"] = bmean(boot, m, flat)
        out[f"n_flat_{nm}"] = int((flat & m).sum())
    out["prints_flat_hi"] = bmean(boot, pr & (s >= 0.04), flat)
    return out


# ----------------------------------------------------------------------------------------------------------------- analyses
def load_test(data, model):
    return load_table(f"{data}/tables/test_{model}.npz", f"{data}/base/report_v3_{model}.json")


def load_dev(data):
    return load_table(f"{data}/tables/dev_vggt.npz", f"{data}/base/report_dev_v3_vggt.json", dev=True)


def table1(data):
    """{model: {set: {rule: {cluster level: cells}}}} for rule in (frozen, k2)."""
    out = {}
    for m in MODELS:
        T = load_test(data, m); out[m] = {}
        for st in SETS:
            Ts = sub(T, T["set"] == st); out[m][st] = {}
            for rule, fl in (("frozen", flat_final(Ts)), ("k2", flat_k2(Ts))):
                out[m][st][rule] = {"scene": cells(Ts, fl, "scene"), "recording": cells(Ts, fl, "rec")}
    return out


def fitcheck_effect(T):
    """What the K2 fit check closes on one set: windows with enough usable frames and translation evidence but a failed fit
    check, and how many of them the switch would flatten without the check, by class and s."""
    a, b, c = gate_parts(T)
    closed = a & b & ~c
    would = flat_final(T, g=a & b) & closed
    pr, sc, s = T["cls"] == "print", is_scene(T), T["s"]
    rows = []
    for x in sorted(set(s)):
        for nm, m in (("print", pr), ("scene", sc)):
            mm = m & (s == x)
            rows.append(dict(s=float(x), cls=nm, n=int(mm.sum()), closed=int((closed & mm).sum()), would_flatten=int((would & mm).sum()),
                             flat_k2=int((flat_k2(T) & mm).sum()), flat_no_fitcheck=int((flat_final(T, g=a & b) & mm).sum())))
    return dict(closed=int(closed.sum()), would_flatten=int(would.sum()), per_s=rows)


TAU_GRID = [0, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000]
LAM_GRID = [0.25, 0.3, 0.35, 0.4, 0.5, 0.7]


def sensitivity(data):
    """One constant at a time (tau over TAU_GRID, lam_max over LAM_GRID; the rest at K2), test (TUM, ETH3D) and dev."""
    T = load_test(data, "vggt"); Td = load_dev(data)
    rows = []
    for name, grid in (("tau", TAU_GRID), ("lam_max", LAM_GRID)):
        for v in grid:
            kw = {"tau": v} if name == "tau" else {"lam_max": v}
            r = dict(constant=name, value=v)
            for st in SETS:
                Ts = sub(T, T["set"] == st); M = test_metrics(Ts, q_flat(Ts, flat_k2(Ts, **kw)))
                r[f"{st}_print_hi"], r[f"{st}_scene_pooled"], r[f"{st}_scene_worst"] = M["print_hi"], M["scene_drop"], M["scene_drop_worst"]
            d = dev_summary(Td, q_flat(Td, flat_k2(Td, **kw)))
            r["dev_scene_pooled"], r["dev_scene_worst"], r["dev_print_hi"], r["dev_pass"] = d[0], d[1], d[2], bool(passes(d))
            rows.append(r)
    return rows


def write_csv(path, header, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f); w.writerow(header); w.writerows(rows)


def pc(d, k="diff"):
    return None if d is None else round(100 * d[k], 2)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    A = ap.parse_args()
    os.makedirs(A.out, exist_ok=True)
    tab = table1(A.data)
    json.dump(tab, open(f"{A.out}/table1_k2_cells.json", "w"), indent=1, default=float)
    hdr = ["model", "set", "rule", "clusters", "n_clusters", "print_s0.08_base", "lo", "hi", "n", "print_s0.08_rule", "lo", "hi",
           "print_hi_base", "print_hi_rule", "scene_cost_pooled_pp", "lo", "hi", "n_scenes_s>0", "worst_s", "scene_cost_worst_pp", "lo", "hi",
           "n_worst", "scenes_flat_pooled_pct", "lo", "hi", "n_flat_pooled", "scenes_flat_small_pct", "lo", "hi", "n_flat_small", "n_small",
           "scenes_flat_hi_pct", "n_flat_hi", "scenes_flat_s0_pct", "n_flat_s0", "n_s0"]
    rows = []
    for m in MODELS:
        for st in SETS:
            for rule in ("frozen", "k2"):
                for lv in ("scene", "recording"):
                    c = tab[m][st][rule][lv]
                    rows.append([m, st, rule, lv, c["n_clusters"],
                                 pc(c["print_s0.08_base"]), pc(c["print_s0.08_base"], "lo"), pc(c["print_s0.08_base"], "hi"), c["print_s0.08_base"]["n"],
                                 pc(c["print_s0.08_rule"]), pc(c["print_s0.08_rule"], "lo"), pc(c["print_s0.08_rule"], "hi"),
                                 pc(c["print_hi_base"]), pc(c["print_hi_rule"]),
                                 pc(c["scene_cost_pooled"]), pc(c["scene_cost_pooled"], "lo"), pc(c["scene_cost_pooled"], "hi"), c["scene_cost_pooled"]["n"],
                                 c["scene_cost_worst"]["s"], pc(c["scene_cost_worst"]), pc(c["scene_cost_worst"], "lo"), pc(c["scene_cost_worst"], "hi"),
                                 c["scene_cost_worst"]["n"],
                                 pc(c["scenes_flat_pooled"]), pc(c["scenes_flat_pooled"], "lo"), pc(c["scenes_flat_pooled"], "hi"), c["n_flat_pooled"],
                                 pc(c["scenes_flat_small"]), pc(c["scenes_flat_small"], "lo"), pc(c["scenes_flat_small"], "hi"), c["n_flat_small"],
                                 c["scenes_flat_small"]["n"], pc(c["scenes_flat_hi"]), c["n_flat_hi"], pc(c["scenes_flat_s0"]), c["n_flat_s0"],
                                 c["scenes_flat_s0"]["n"]])
    write_csv(f"{A.out}/table1_k2.csv", hdr, rows)
    print("[table1] model set rule(scene clusters): print s=0.08 base -> rule [CI] | scene cost pooled [CI] | worst s [CI] | scenes flattened s>0 [CI]")
    for r in rows:
        if r[3] == "scene":
            print(f"  {r[0]:12s} {r[1]} {r[2]:6s} {r[5]:5.1f} [{r[6]:.1f},{r[7]:.1f}] -> {r[9]:5.1f} [{r[10]:.1f},{r[11]:.1f}] | {r[14]:5.2f} [{r[15]:.2f},{r[16]:.2f}]"
                  f" | s={r[18]:g} {r[19]:5.2f} [{r[20]:.2f},{r[21]:.2f}] | {r[23]:5.2f} [{r[24]:.2f},{r[25]:.2f}] ({r[26]}/{r[17]})")
    # phone counts (Table 4 / Sec. 5.4; counts from E1_print_twins_1106.md and A6b_real_captures.md)
    ph = {"prints flattened": (13, 16), "real rooms flattened": (0, 16), "screens flattened": (8, 17)}
    phone = {k: dict(k=v[0], n=v[1], p=v[0] / v[1], ci=wilson(*v)) for k, v in ph.items()}
    for k, v in phone.items():
        print(f"[wilson] {k}: {v['k']}/{v['n']} = {100 * v['p']:.1f}% [{100 * v['ci'][0]:.1f}, {100 * v['ci'][1]:.1f}]")
    # fit check (Supp. ablation) and sensitivity, VGGT
    T = load_test(A.data, "vggt")
    fce = {st: fitcheck_effect(sub(T, T["set"] == st)) for st in SETS}
    for st, d in fce.items():
        print(f"[fitcheck] {st}: K2 fit check closes {d['closed']} windows (usable + evidence); the switch would flatten {d['would_flatten']} of them")
    sens = sensitivity(A.data)
    write_csv(f"{A.out}/sens_k2.csv", list(sens[0].keys()), [list(r.values()) for r in sens])
    for r in sens:
        print(f"[sens] {r['constant']:7s} {r['value']:>6g} TUM {r['oodtum_print_hi']:.3f} {r['oodtum_scene_pooled']:+.4f} {r['oodtum_scene_worst']:+.4f} | "
              f"ETH {r['oodeth_print_hi']:.3f} {r['oodeth_scene_pooled']:+.4f} {r['oodeth_scene_worst']:+.4f} | dev {r['dev_print_hi']:.3f} "
              f"{r['dev_scene_pooled']:+.4f} {r['dev_scene_worst']:+.4f} {'pass' if r['dev_pass'] else 'fail'}")
    json.dump(dict(phone=phone, fitcheck=fce, sens=sens), open(f"{A.out}/h13_extras.json", "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
