"""D8: one-at-a-time ablation of the frozen RBA-select rule (VGGT; OOD v2 test, TUM / ETH3D), and what the flipped-relief
condition (LR0 >= LR-1, i.e. D_0 >= D_-1) does.

Descriptive analysis of the saved compact tables (rigor_extract.py) on the local CPU. No rule is selected and no threshold of the
method changes: this is exploration on a test set that was already read many times.

Frozen rule (Table 2's RBA-select row = F9 gate at c = 0, f9_fitcheck.gate_f9; LOG 23 Oct 03:30 and 24 Oct 11:39): flatten frame 0 iff
  U  >= min(2, nf) usable frames (>= 30 RAFT matches; F9 fix (a), K2 reading; = ">= 2" on every OOD window, nf = 3)
  E  translation evidence on a usable frame: pure-rotation misfit > 0.8 px and > joint-fit error + 0.3 px
  F  fit check: median joint-fit error over the usable frames <= 1.5 px
  LR0 > tau (5000);  LR0 >= LR-1 (flipped relief);  every 3x3 region with >= 100 points has gain < 0.3.
The F9 gate is U & E & F. At c = 0 it needs no camera field (gate_parts below; checked equal to gate_f9 on VGGT), so the other six
models (no F9 camera file) use the same gate. Table 3 used the pre-F9 gate (rigor_tables.gate_of); it is reported next to it.

Variants (each removes one part, everything else frozen):
  1  full rule
  2  without the flipped-relief condition (drop LR0 >= LR-1)
  3a without regional gains, Table 2's row (R9 "LR only": tau = 1e5 picked on ooddev without regions, pre-F9 gate)
  3b without regional gains, tau 5000 and F9 gate kept (the strict one-part removal; the "some region has >= 100 points"
     requirement goes with it)
  4  tau = 0 (deviance threshold off; LR0 > 0, LR0 >= LR-1, regions, gate kept)
  5  without the fit check (gate = U & E)
  6a without the translation gate, fit check kept (gate = U & F: F9 runs the fit check only on windows with >= 2 usable
     frames, so U stays with F)
  6b no gate at all (U, E and F all dropped)
Table 2's units: prints read as 3D (%) at 0 < s < 0.04 and s >= 0.04; scene cost (pp) = P(3D) drop of real scenes (GT relief >= 0.02)
pooled over s > 0 and at s = 0.01; rotation-only real scenes (s = 0, GT relief >= 0.02) flattened (%). CIs: 95 %, bootstrap over
physical scenes (ood_scenes.py clusters, per dataset), 2,000 draws, seed 0, the same draws for every variant (paired differences).

Usage: python3 d8_ablation.py [--data DIR] [--out DIR] [--boot 2000]"""
import argparse, json, os, sys, warnings
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import rigor_tables as R                                                        # noqa: E402
from f9_fitcheck import add_cams, gate_f9, usable_of, nf_of, table_from_fc, load_fc    # noqa: E402
import d1_curves as D1                                                          # noqa: E402
from a6_common import seq_key                                                   # noqa: E402

ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
SETS = ("oodtum", "oodeth")
SNAME = {"oodtum": "TUM", "oodeth": "ETH3D", "oodtum_raw": "TUM raw", "oodeth_raw": "ETH3D raw", "ooddev": "ooddev"}
COLS = ("print3d_small", "print3d_large", "scene_cost_pooled", "scene_cost_s0.01", "rot_flattened")
TABLE2_RBA = [(65, 47), (19, 17), (0.8, 0.5), (1.9, 4.1), (0, 0.6)]
TABLE2_NOREG = [(84, 78), (50, 49), (0.1, 0.0), (0.0, 0.0), (0, 0)]
TABLE3_VGGT = {"oodtum": (84, 16), "oodeth": (75, 15), "pooled": (0.7, 0.4), "worst": (1.9, 4.1)}


# ----------------------------------------------------------------------------- rule parts

def gate_parts(T):
    """(U, E, F) of the F9 gate at c = 0 (K2 reading of (a)); U & E & F == f9_fitcheck.gate_f9(T, 0, "min2nf")."""
    rot, fit = T["info"][:, :, 1], T["info"][:, :, 2]
    use = usable_of(T)
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        E = ((rot > R.ROT_ABS) & (rot > fit + R.ROT_MARGIN) & use).any(1)
        F = np.nanmedian(np.where(use, fit, np.nan), axis=1) <= R.FIT_MAX
    U = use.sum(1) >= np.minimum(2, nf_of(T))
    return {"U": U, "E": E, "F": F}


def rule(T, P, tau=R.TAU, flip=True, regions=True, gate="UEF"):
    g = np.ones(T["n"], bool)
    for k in gate:
        g &= P[k]
    with np.errstate(invalid="ignore"):
        f = g & (T["lr0"] > tau)
        if flip:
            f &= T["lr0"] >= T["lrm"]
        if regions:
            f &= R.rmax_of(T) < R.LAM_MAX
    return f


VARIANTS = [
    ("1", "full rule", lambda T, P: rule(T, P)),
    ("2", "without flipped relief (no LR0 >= LR-1)", lambda T, P: rule(T, P, flip=False)),
    ("3a", "without regional gains, Table 2 row (tau 1e5 dev pick, pre-F9 gate)",
     lambda T, P: R.flat_lr(T, 1e5, g=(T["gate"] == 1) if "gate" in T else R.gate_of(T))),
    ("3b", "without regional gains (tau 5000, F9 gate)", lambda T, P: rule(T, P, regions=False)),
    ("4", "tau = 0", lambda T, P: rule(T, P, tau=0.0)),
    ("5", "without fit check", lambda T, P: rule(T, P, gate="UE")),
    ("6a", "without translation gate, fit check kept", lambda T, P: rule(T, P, gate="UF")),
    ("6b", "no gate at all", lambda T, P: rule(T, P, gate="")),
]


# ----------------------------------------------------------------------------- metrics

def col_masks(Ts):
    s, pr, sc = Ts["s"], Ts["cls"] == "print", R.is_scene(Ts)
    return {"print3d_small": pr & (s > 0) & (s < 0.04), "print3d_large": pr & (s >= 0.04), "scene_cost_pooled": sc & (s > 0),
            "scene_cost_s0.01": sc & (s == 0.01), "rot_flattened": sc & (s == 0)}


def col_values(Ts, flat):
    """Per-window 0/1 values whose mean over col_masks is the Table 2 entry (x 100): print still 3D; scene 3D in base and flattened
    (= base P(3D) - rule P(3D)); rotation scene flattened."""
    b3 = Ts["q"] > 0.5
    o3 = (b3 & ~flat).astype(float); cost = (b3 & flat).astype(float); fl = flat.astype(float)
    return {"print3d_small": o3, "print3d_large": o3, "scene_cost_pooled": cost, "scene_cost_s0.01": cost, "rot_flattened": fl}


def change_counts(Ts, flat, ref):
    """Windows flattened by this variant and not by the full rule (+) and the reverse (-), per class."""
    s, pr, sc = Ts["s"], Ts["cls"] == "print", R.is_scene(Ts)
    out = {}
    for nm, m in (("prints_s>0", pr & (s > 0)), ("scenes_s>0", sc & (s > 0)), ("rotations_s0", sc & (s == 0))):
        out[nm] = (int((m & flat).sum()), int((m & flat & ~ref).sum()), int((m & ref & ~flat).sum()))
    return out


# ----------------------------------------------------------------------------- loading

def load_vggt(A):
    T = R.load_test(A, "vggt")
    T = add_cams(T, A.cams)
    assert T["cams_missing"] == 0, T["cams_missing"]
    return T


def load_dev(A):
    D = add_cams(R.load_table(f"{A.data}/tables/dev_vggt.npz", f"{A.data}/base/report_dev_v3_vggt.json", dev=True), A.cams_dev)
    assert D["cams_missing"] == 0, D["cams_missing"]
    return D


# ----------------------------------------------------------------------------- 0. reproduction

def reproduce(T, log):
    rows, ok = [], True
    for i, st in enumerate(SETS):
        Ts = R.sub(T, T["set"] == st); P = gate_parts(Ts)
        g9 = gate_f9(Ts, 0.0)[0]
        same = bool((g9 == (P["U"] & P["E"] & P["F"])).all()) and bool((gate_f9(Ts, 0.0, "min2nf")[0] == g9).all())
        log.append(f"{st}: gate_parts U&E&F == gate_f9(c=0) literal == min2nf on all {Ts['n']} windows: {same}")
        ok &= same
        for name, flat, tab in (("RBA-select (Table 2)", rule(Ts, P), TABLE2_RBA), ("Deviance test without regional gains (Table 2)", R.flat_lr(Ts, 1e5), TABLE2_NOREG)):
            m = D1.t2_metrics(Ts, flat)
            mine = [m[c] for c in COLS]
            good = all(abs(round(x, 1 if j >= 2 else 0) - tab[j][i]) <= (0.051 if j >= 2 else 0.5) for j, x in enumerate(mine))
            if name.startswith("RBA-select"):
                ok &= good                    # the stop condition; a mismatch of the no-regions row is reported, not fatal
            rows.append([name, st] + [tab[j][i] for j in range(5)] + [round(x, 2) for x in mine] + [good])
            log.append(f"  {name}: Table 2 {[tab[j][i] for j in range(5)]} | D8 {[round(x, 2) for x in mine]} | match {good}")
        # Table 3 (R9 permodel, pre-F9 gate): VGGT prints s = 0.08 base -> rule, scene cost pooled / worst
        fl = R.flat_final(Ts); M = R.test_metrics(Ts, R.q_flat(Ts, fl))
        t3 = [100 * M["print_base"][0.08], 100 * M["print"][0.08], 100 * M["scene_drop"], 100 * M["scene_drop_worst"]]
        ref3 = [TABLE3_VGGT[st][0], TABLE3_VGGT[st][1], TABLE3_VGGT["pooled"][i], TABLE3_VGGT["worst"][i]]
        good = all(abs(a - b) <= (0.5 if j < 2 else 0.051) for j, (a, b) in enumerate(zip(t3, ref3)))
        ok &= good
        rows.append(["Table 3 VGGT (pre-F9 gate): print s=0.08 base, rule; cost pooled, worst", st] + ref3 + [""] + [round(x, 2) for x in t3] + ["", good])
        log.append(f"  Table 3 VGGT {ref3} | D8 {[round(x, 2) for x in t3]} | match {good}")
    return rows, ok


# ----------------------------------------------------------------------------- 1. ablation table

def ablation(T, rot, A, log):
    rows = []
    for st in SETS:
        Ts = R.sub(T, T["set"] == st); P = gate_parts(Ts)
        bt = R.Boot(Ts["scene"], B=A.boot, seed=0)
        cm = col_masks(Ts)
        flats = {vid: fn(Ts, P) for vid, _, fn in VARIANTS}
        ref = flats["1"]; vref = col_values(Ts, ref)
        zero = np.zeros(Ts["n"])
        for vid, vname, _ in VARIANTS:
            fl = flats[vid]; v = col_values(Ts, fl); m = D1.t2_metrics(Ts, fl)
            row = [vid, vname, st]
            for c in COLS:
                lv = bt.diff(cm[c], v[c], zero); d = bt.diff(cm[c], v[c], vref[c])
                assert abs(100 * lv["diff"] - m[c]) < 1e-6, (vid, st, c, lv["diff"], m[c])
                row += [100 * lv["diff"], 100 * lv["lo"], 100 * lv["hi"], 100 * d["diff"], 100 * d["lo"], 100 * d["hi"]]
            ch = change_counts(Ts, fl, ref)
            for k in ("prints_s>0", "scenes_s>0", "rotations_s0"):
                row += list(ch[k])
            crit = (m["scene_cost_pooled"] <= 2 + 1e-9) and (m["scene_cost_worst"] <= 5 + 1e-9)
            row += [m["scene_cost_worst"], int(crit), rotctrl_flat(rot, vid)]
            rows.append(row)
        log.append(f"{st}: ablation done ({len(VARIANTS)} variants, {bt.C} scene clusters)")
    return rows


_RC = {}


def rotctrl_flat(rot, vid):
    """Rendered pure-rotation controls (f1_rotctrl, 2-20 deg, s = 0): real-scene twins flattened (count / n)."""
    if rot is None:
        return ""
    if not _RC:
        _RC["P"] = gate_parts(rot)
    fl = dict((k, fn) for k, _, fn in VARIANTS)[vid](rot, _RC["P"])
    sc = rot["cls"] == "scene"
    return f"{int(fl[sc].sum())}/{int(sc.sum())}"


# ----------------------------------------------------------------------------- 2. the flipped-relief condition

GROUPS = (("prints s>0", lambda T: (T["cls"] == "print") & (T["s"] > 0)),
          ("real scenes s>0", lambda T: R.is_scene(T) & (T["s"] > 0)),
          ("rotations (real scenes s=0)", lambda T: R.is_scene(T) & (T["s"] == 0)),
          ("prints s=0", lambda T: (T["cls"] == "print") & (T["s"] == 0)),
          ("near-planar scenes (GT relief < 0.02)", lambda T: (T["cls"] == "scene") & (T["rel"] < 0.02)))


def flip_funnel(Ts, P, groups=GROUPS):
    """Per group: n; LR-1 > LR0; and gate open; and LR0 > tau; and regions pass (= flattened only without the condition);
    of those, 3D in the base model; median LR0 and LR-1 where LR-1 > LR0."""
    g = P["U"] & P["E"] & P["F"]
    with np.errstate(invalid="ignore"):
        b = Ts["lrm"] > Ts["lr0"]; t = Ts["lr0"] > R.TAU; r = R.rmax_of(Ts) < R.LAM_MAX
    out = []
    for nm, fm in groups:
        m = fm(Ts)
        ch = m & b & g & t & r
        out.append([nm, int(m.sum()), int((m & b).sum()), int((m & b & g).sum()), int((m & b & g & t).sum()), int(ch.sum()),
                    int((ch & (Ts["q"] > 0.5)).sum()), float(np.median(Ts["lr0"][m & b])) if (m & b).any() else np.nan,
                    float(np.median(Ts["lrm"][m & b])) if (m & b).any() else np.nan, int((m & b & (Ts["lr0"] < 0)).sum())])
    return out


def flip_vggt(T, Dv, log):
    funnel, changed, byrec = [], [], []
    tabs = [(st, R.sub(T, T["set"] == st)) for st in ("oodtum", "oodeth", "oodtum_raw", "oodeth_raw")] + [("ooddev", Dv)]
    for st, Ts in tabs:
        P = gate_parts(Ts)
        for r in flip_funnel(Ts, P):
            funnel.append([st] + r)
        full, nof = rule(Ts, P), rule(Ts, P, flip=False)
        ch = nof & ~full
        rm = R.rmax_of(Ts)
        for i in np.nonzero(ch)[0]:
            cls = "print" if Ts["cls"][i] == "print" else ("scene" if Ts["rel"][i] >= 0.02 else "scene (near-planar)")
            changed.append([st, cls, Ts["item"][i], Ts["rec"][i], Ts["scene"][i], Ts["s"][i], Ts["rel"][i], Ts["q"][i], int(Ts["q"][i] > 0.5),
                            Ts["lr0"][i], Ts["lrm"][i], Ts["lrm"][i] / Ts["lr0"][i], rm[i], Ts["lam"][i]])
        log.append(f"{st}: dropping LR0 >= LR-1 changes {int(ch.sum())} of {Ts['n']} decisions (full rule flattens {int(full.sum())})")
        if st in SETS:
            g = P["U"] & P["E"] & P["F"]
            sc = R.is_scene(Ts) & (Ts["s"] > 0)
            with np.errstate(invalid="ignore"):
                b = Ts["lrm"] > Ts["lr0"]
            for rec in sorted(set(Ts["rec"][sc])):
                m = sc & (Ts["rec"] == rec)
                byrec.append([st, rec, Ts["scene"][m][0], int(m.sum()), int((m & b).sum()), int((m & b & g & (Ts["lr0"] > 0)).sum()),
                              int((m & b & g & (Ts["lr0"] > R.TAU)).sum()), int((m & ch).sum()), int((m & full).sum())])
    byrec.sort(key=lambda r: (-r[7], -r[6], -r[5], r[0], r[1]))
    return funnel, changed, byrec


def flip_models(A, log):
    """Variant 2 on the seven models: decisions changed and the Table 2 metrics, F9 gate (c = 0) and Table 3's pre-F9 gate."""
    rows = []
    for mdl in R.MODELS:
        T = R.load_test(A, mdl)
        for st in SETS:
            Ts = R.sub(T, T["set"] == st); P = gate_parts(Ts)
            bt = R.Boot(Ts["scene"], B=A.boot, seed=0); cm = col_masks(Ts)
            for gname, g in (("F9", P["U"] & P["E"] & P["F"]), ("pre-F9 (Table 3)", R.gate_of(Ts))):
                full = R.flat_final(Ts, g=g)
                with np.errstate(invalid="ignore"):
                    nof = g & (Ts["lr0"] > R.TAU) & (R.rmax_of(Ts) < R.LAM_MAX)
                    b = Ts["lrm"] > Ts["lr0"]
                vf, vn = col_values(Ts, full), col_values(Ts, nof)
                row = [mdl, st, gname, Ts["n"]]
                for nm, fm in GROUPS[:3]:
                    m = fm(Ts)
                    row += [int(m.sum()), int((m & b).sum()), int((m & full).sum()), int((m & nof & ~full).sum())]
                for c in ("print3d_large", "scene_cost_pooled"):
                    d = bt.diff(cm[c], vn[c], vf[c])
                    row += [100 * float(vf[c][cm[c]].mean()), 100 * float(vn[c][cm[c]].mean()), 100 * d["diff"], 100 * d["lo"], 100 * d["hi"]]
                M = R.test_metrics(Ts, R.q_flat(Ts, full))
                row += [100 * M["print_base"][0.08], 100 * M["print"][0.08], 100 * M["scene_drop"], 100 * M["scene_drop_worst"]]
                rows.append(row)
            log.append(f"{mdl}/{st}: decisions changed without LR0 >= LR-1 (F9 gate): {int(sum(r[7] + r[11] + r[15] for r in rows[-2:-1]))}")
    return rows


def flip_secondary(A, log):
    """Already-seen real sets with saved RBA fields (a6_data/fitcheck; VGGT): full rule vs no flipped condition, K2 gate."""
    D = os.path.join(ROOT, "ops", "reports", "a6_data")
    fc_dir = os.path.join(D, "fitcheck")
    specs = []
    ark = json.load(open(os.path.join(D, "ark_eval.json")))["rows"]
    for v in ("sq", "ns"):
        specs.append((f"ARKit TV rooms ({v}; real 3D rooms)", f"ark_{v}", [(r["sd"], float(r["level"]), "scene") for r in ark[v]]))
    for lab in ("ntex_rn", "ntex_raw"):
        rr = json.load(open(os.path.join(D, f"{lab}.json")))["rows"]
        specs.append((f"TUM floors / near-planar ({lab})", lab, [(r["sd"], float(r["s"]), "print" if "/print/" in r["sd"] else "scene") for r in rr]))
    rr = json.load(open(os.path.join(D, "co3d_eval.json")))["rows"]
    specs.append(("CO3D flat objects", "co3d", [(r["sd"], float(r["s"]), "print" if "/print/" in r["sd"] else "scene") for r in rr]))
    d3 = json.load(open(os.path.join(D, "3dvi_eval.json")))["rows"]
    specs.append(("3DVI stereo pairs (flat pictures)", "3dvi_ms", [(r["sd"], 1.0, r["cat"]) for r in d3["stereo"]]))
    specs.append(("3DVI 3-frame multi-view (flat pictures)", "3dvi_multi", [(r["sd"], 1.0, r["cat"]) for r in d3["multi"]]))
    rows, var_rows, changed = [], [], []
    for name, lab, items in specs:
        fc = load_fc(fc_dir, lab)
        it = [(sd, lev, cl) for sd, lev, cl in items if seq_key(sd) in fc]
        T = table_from_fc([fc[seq_key(sd)] for sd, _, _ in it])
        lev = np.array([x[1] for x in it]); cls = np.array([x[2] for x in it])
        P = gate_parts(T)
        assert (gate_f9(T, 0.0, "min2nf")[0] == (P["U"] & P["E"] & P["F"])).all(), lab
        full, nof = rule(T, P), rule(T, P, flip=False)
        g = P["U"] & P["E"] & P["F"]
        with np.errstate(invalid="ignore"):
            b = T["lrm"] > T["lr0"]
        for cl in sorted(set(cls)):
            m = (cls == cl) & (lev > 0)
            if not m.any():
                continue
            ch = m & nof & ~full
            rows.append([name, cl, int(m.sum()), int((m & b).sum()), int((m & b & g).sum()), int((m & b & g & (T["lr0"] > R.TAU)).sum()),
                         int((m & full).sum()), int((m & nof).sum()), int(ch.sum())])
        log.append(f"secondary {lab}: n {T['n']}, full rule flattens {int((full & (lev > 0)).sum())}, without the condition {int((nof & (lev > 0)).sum())}")
        flats = {vid: fn(T, P) for vid, _, fn in VARIANTS}
        for cl in sorted(set(cls)):
            m = (cls == cl) & (lev > 0)
            if m.any():
                var_rows.append([name, cl, int(m.sum())] + [int((m & flats[vid]).sum()) for vid, _, _ in VARIANTS])
        rm = R.rmax_of(T)
        for i in np.nonzero(nof & ~full & (lev > 0))[0]:
            changed.append([lab, cls[i], it[i][0].rstrip("/").split("/")[-1], lev[i], T["lr0"][i], T["lrm"][i], T["lrm"][i] / T["lr0"][i], rm[i]])
    return rows, var_rows, changed


def flip_rotctrl(rot):
    if rot is None:
        return []
    P = gate_parts(rot)
    full, nof = rule(rot, P), rule(rot, P, flip=False)
    with np.errstate(invalid="ignore"):
        b = rot["lrm"] > rot["lr0"]
    g = P["U"] & P["E"] & P["F"]
    return [["rotctrl (rendered pure rotation)", cl, int(m.sum()), int((m & b).sum()), int((m & b & g).sum()), int((m & full).sum()),
             int((m & nof).sum())] for cl in ("print", "scene") for m in [rot["cls"] == cl]]


# ----------------------------------------------------------------------------- outputs

def write_csv(path, header, rows):
    D1.write_csv(path, header, rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=f"{ROOT}/ops/reports/scratch_results/rigor")
    ap.add_argument("--cams", default=f"{ROOT}/ops/reports/F9_data/f9_cams_test.npz")
    ap.add_argument("--cams_dev", default=f"{ROOT}/ops/reports/F9_data/f9_cams_dev.npz")
    ap.add_argument("--rotctrl", default=f"{ROOT}/ops/reports/F9_data/rotctrl_vggt.npz")
    ap.add_argument("--out", default=f"{ROOT}/ops/reports/D8_data")
    ap.add_argument("--boot", type=int, default=2000)
    A = ap.parse_args()
    os.makedirs(A.out, exist_ok=True)
    warnings.simplefilter("ignore", RuntimeWarning)
    log = []
    T = load_vggt(A)
    rep, ok = reproduce(T, log)
    write_csv(f"{A.out}/d8_repro.csv", ["row", "set", "paper_print3d_small", "paper_print3d_large", "paper_scene_cost_pooled",
                                        "paper_scene_cost_s0.01_or_worst", "paper_rotations", "d8_1", "d8_2", "d8_3", "d8_4", "d8_5", "match"], rep)
    log.append(f"REPRODUCTION OK: {ok}")
    if not ok:
        print("\n".join(log)); sys.exit("reproduction failed: stop")
    rot = D1.load_rotctrl(A.rotctrl, A.cams) if os.path.exists(A.rotctrl) else None
    hdr = ["variant", "name", "set"]
    for c in COLS:
        hdr += [c, f"{c}_lo", f"{c}_hi", f"{c}_minus_full", f"{c}_diff_lo", f"{c}_diff_hi"]
    for k in ("prints_s>0", "scenes_s>0", "rotations_s0"):
        hdr += [f"{k}_flattened", f"{k}_flattened_only_here", f"{k}_flattened_only_by_full"]
    hdr += ["scene_cost_worst_level", "passes_house_criterion_on_test", "rotctrl_scenes_flattened"]
    write_csv(f"{A.out}/d8_ablation.csv", hdr, ablation(T, rot, A, log))
    funnel, changed, byrec = flip_vggt(T, load_dev(A), log)
    write_csv(f"{A.out}/d8_flip_funnel.csv", ["set", "group", "n", "lr_m1_gt_lr0", "and_gate_open", "and_lr0_gt_tau",
                                              "and_regions_pass_eq_changed_without_condition", "changed_and_3d_in_base",
                                              "median_lr0_where_lr_m1_gt_lr0", "median_lr_m1_where_lr_m1_gt_lr0", "lr_m1_gt_lr0_and_lr0_lt_0"], funnel)
    write_csv(f"{A.out}/d8_flip_changed_windows.csv", ["set", "class", "item", "recording", "scene_cluster", "s", "gt_relief", "base_q",
                                                       "base_3d", "lr0", "lr_m1", "lr_m1_over_lr0", "max_region_gain", "free_lam"], changed)
    write_csv(f"{A.out}/d8_flip_by_recording.csv", ["set", "recording", "scene_cluster", "n_real_scenes_s>0", "lr_m1_gt_lr0",
                                                    "and_gate_open_lr0_gt_0", "and_gate_open_lr0_gt_tau", "changed_without_condition",
                                                    "flattened_by_full_rule"], byrec)
    hdr = ["model", "set", "gate", "n"]
    for nm in ("prints_s>0", "scenes_s>0", "rotations_s0"):
        hdr += [f"{nm}_n", f"{nm}_lr_m1_gt_lr0", f"{nm}_flattened_full", f"{nm}_changed_without_condition"]
    for c in ("print3d_large", "scene_cost_pooled"):
        hdr += [f"{c}_full", f"{c}_no_flip", f"{c}_diff", f"{c}_diff_lo", f"{c}_diff_hi"]
    hdr += ["t3_print_s0.08_base", "t3_print_s0.08_rule", "t3_scene_cost_pooled", "t3_scene_cost_worst"]
    write_csv(f"{A.out}/d8_flip_models.csv", hdr, flip_models(A, log))
    sec, sec_var, sec_ch = flip_secondary(A, log)
    write_csv(f"{A.out}/d8_flip_secondary.csv", ["set", "class_or_category", "n_s>0", "lr_m1_gt_lr0", "and_gate_open", "and_lr0_gt_tau",
                                                 "flattened_full", "flattened_without_condition", "changed"], sec)
    write_csv(f"{A.out}/d8_secondary_variants.csv", ["set", "class_or_category", "n_s>0"] + [f"flattened_v{vid}" for vid, _, _ in VARIANTS], sec_var)
    write_csv(f"{A.out}/d8_flip_secondary_changed.csv", ["set", "class_or_category", "window", "level", "lr0", "lr_m1", "lr_m1_over_lr0",
                                                         "max_region_gain"], sec_ch)
    write_csv(f"{A.out}/d8_flip_rotctrl.csv", ["set", "class", "n", "lr_m1_gt_lr0", "and_gate_open", "flattened_full",
                                               "flattened_without_condition"], flip_rotctrl(rot))
    with open(f"{A.out}/d8_log.txt", "w") as f:
        f.write("\n".join(log) + "\n")
    print("\n".join(log))


if __name__ == "__main__":
    main()
