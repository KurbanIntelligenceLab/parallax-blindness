"""C5 / advisor Hoca-1: gated classical model selection against RBA-select, same flow, same gate, one threshold for every shift s.

Classical test (Torr's GRIC, model selection between a plane / pure rotation (homography H) and general motion (fundamental F)
with a complexity penalty): refine_ba.classical_stats column 3 = (GRIC(H) - GRIC(F)) / n on the 1,500 textured RAFT
correspondences of the frame with the largest pure-rotation misfit (the frame with the most translation evidence; the same frame
as Table 2's RAFT + gate and baseline_eval.py). Negative = H preferred. Rules (all flatten frame 0 to the plane, q := 0):
  GRIC + gate   paper's gate open (K2 = gate_f9 min2nf, c = 0) AND (GRIC(H) - GRIC(F)) / n <= -t        (score -GRIC >= t)
  GRIC (Torr)   gate open AND GRIC(H) < GRIC(F) (t = 0, no tuning), reported as an untuned reference
  RAFT + gate   gate open AND RAFT off-plane fraction <= -t (Table 2 / D1 family)
  SIFT + gate   gate open AND SIFT off-plane fraction <= -t (OOD v2 only; no SIFT statistic on ScanNet++)
  RBA-select    the frozen rule with the same gate (rigor_tables.flat_final(T, g=K2))
One threshold per family for every s, chosen on ooddev (2,230 windows) with the house criterion over the full sweep (scene P(3D)
drop <= 0.02 pooled over s > 0 and <= 0.05 at every level with >= 30 scenes; among passing thresholds the fewest prints 3D at
s >= 0.04; d1_curves.criterion_sweep / criterion_pick).

Modes:
  test    unit tests: synthetic H vs F on classical_stats; this file's GRIC family reproduces baseline_eval_vggt.json (frozen gate,
          its grid, OOD v2 test, 4 copies) and D1's RAFT + gate dev pick.
  dev     threshold picks on ooddev -> c5_dev.json (frozen in FREEZE_E2 section 12 before `apply` reads any E2 row).
  apply   the frozen thresholds once: OOD v2 test TUM / ETH3D (read many times before: development-informed) and ScanNet++ (E2 VGGT
          tables, never read by a classical rule): prints flattened, real scenes affected, rotations flattened, with scene-cluster
          bootstrap CIs and paired differences to RBA-select -> c5_apply.json.
  pooled  (YAPILACAKLAR 1.3) ROC pooled over all s > 0, one threshold per method: AUROC with cluster CIs and the operating points
          (dev-picked threshold; and the threshold matching RBA-select's pooled scene FPR on the same set) -> c5_pooled.json.
Usage: c5_gated.py {test,dev,apply,pooled} [--frozen c5_dev.json] [--out DIR] [--boot 2000]"""
import argparse, json, os, sys, warnings
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import rigor_tables as R                                   # noqa: E402
import d1_curves as D1                                     # noqa: E402
from f9_fitcheck import add_cams, gate_f9                  # noqa: E402

ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
RIG = f"{ROOT}/ops/reports/scratch_results/rigor"
F9D = f"{ROOT}/ops/reports/F9_data"
E2D = f"{ROOT}/ops/reports/E2_data"
NINF = -np.inf
FAMS = ("GRIC + gate", "RAFT + gate", "SIFT + gate")


# ----------------------------------------------------------------------------- scores and rules

def k2_gate(T):
    """The paper's gate: K2 = gate_f9 min2nf, c = 0 (= F9 literal for 4-frame windows, checked)."""
    g, _ = gate_f9(T, 0.0, "min2nf")
    gl, _ = gate_f9(T, 0.0, "literal")
    assert (g == gl).all(), "min2nf != literal: a window with nf != 3"
    return g


def scores(T, g):
    """Family -> score (higher = more print-like; -inf = never flattens). Flat at threshold u iff score >= u."""
    cs = D1.raft_stats(T)
    gric, opf = cs[:, 3], cs[:, 5]
    sift = T["sift_opf"] if "sift_opf" in T else np.full(T["n"], np.nan)
    with np.errstate(invalid="ignore"):
        return {"GRIC + gate": np.where(g & np.isfinite(gric), -gric, NINF),
                "RAFT + gate": np.where(g & np.isfinite(opf), -opf, NINF),
                "SIFT + gate": np.where(g & np.isfinite(sift), -sift, NINF),
                "RBA tau": D1.family_scores(T | {"sift_opf": sift}, g)["RBA tau"]}


def rules(T, g, thr):
    """Rule name -> flat mask, at the frozen thresholds thr (family -> u)."""
    sc = scores(T, g)
    out = {"RBA-select": R.flat_final(T, g=g)}
    for fam in FAMS:
        if fam in thr and np.isfinite(sc[fam]).any():
            out[f"{fam} (dev pick)"] = sc[fam] >= thr[fam]
    out["GRIC (Torr, t = 0) + gate"] = sc["GRIC + gate"] > 0
    return out


# ----------------------------------------------------------------------------- measures

def measures(T, flat, rba, boot):
    """Prints flattened and read as 3D, real scenes (GT relief >= 0.02) flattened and their P(3D) drop, rotation-only windows (s = 0)
    flattened; scene-cluster bootstrap CIs; paired differences of the flattened shares to RBA-select (this - RBA)."""
    s, pr, sc = T["s"], T["cls"] == "print", R.is_scene(T)
    z = np.zeros(T["n"])
    M = R.test_metrics(T, R.q_flat(T, flat))
    out = {}
    for nm, m in (("prints_s>=0.04", pr & (s >= 0.04)), ("prints_0<s<0.04", pr & (s > 0) & (s < 0.04)), ("prints_s>0", pr & (s > 0)),
                  ("scenes_s>0", sc & (s > 0)), ("scenes_0<s<0.04", sc & (s > 0) & (s < 0.04)), ("scenes_s>=0.04", sc & (s >= 0.04)),
                  ("scenes_s=0 (rotation only)", sc & (s == 0)), ("prints_s=0 (rotation only)", pr & (s == 0))):
        if not m.any():
            out[f"flattened {nm}"] = None
            continue
        d, p = boot.diff(m, flat, z), boot.diff(m, flat, rba)
        out[f"flattened {nm}"] = dict(share=d["diff"], ci=[d["lo"], d["hi"]], n=d["n"], n_clusters=d["n_clusters"],
                                      minus_rba=p["diff"], minus_rba_ci=[p["lo"], p["hi"]])
    b3, o3 = T["q"] > 0.5, R.q_flat(T, flat) > 0.5
    d = boot.diff(sc & (s > 0), b3, o3)
    out["scene P(3D) drop pooled s>0"] = dict(drop=M["scene_drop"], ci=[d["lo"], d["hi"]], worst_level_ge30=M["scene_drop_worst"])
    out["prints P(3D) s>=0.04"] = dict(base=M["print_hi_base"], after=M["print_hi"], n=M["n_print_hi"])
    out["per_s"] = {f"{x:g}": dict(n_print=M["n_print"][x], print_flat=float(flat[pr & (s == x)].mean()) if (pr & (s == x)).any() else None,
                                   print_p3d=M["print"][x], print_p3d_base=M["print_base"][x], n_scene=M["n_scene"][x],
                                   scene_flat=float(flat[sc & (s == x)].mean()) if (sc & (s == x)).any() else None,
                                   scene_p3d=M["scene"][x], scene_p3d_base=M["scene_base"][x]) for x in M["levels"]}
    out["house criterion holds"] = bool(M["scene_drop"] <= 0.02 + 1e-12 and M["scene_drop_worst"] <= 0.05 + 1e-12)
    return out


# ----------------------------------------------------------------------------- data

def load_dev():
    Dv = add_cams(R.load_table(f"{RIG}/tables/dev_vggt.npz", f"{RIG}/base/report_dev_v3_vggt.json", dev=True), f"{F9D}/f9_cams_dev.npz")
    assert Dv["cams_missing"] == 0
    return Dv


def load_ood():
    A = argparse.Namespace(data=RIG, cams=f"{F9D}/f9_cams_test.npz")
    return D1.load(A)                                        # {"oodtum", "oodeth"}, processed copy, cams joined


def load_rot_ood():
    return D1.load_rotctrl(f"{F9D}/rotctrl_vggt.npz", f"{F9D}/f9_cams_test.npz")


def load_spp():
    """ScanNet++ (E2) processed copy and rotation control, VGGT, joined exactly as the frozen glue does (e2_eval.join / cams_join)."""
    import e2_eval as G
    rep = json.load(open(f"{E2D}/eval/report_e2_vggt.json"))
    Z = dict(np.load(f"{E2D}/tables/rn_vggt.npz"))
    keep = np.array(["f1_e2_rn/traj/" in str(sd) for sd in Z["seq_dir"]])
    T, chk = G.join(Z, rep, "e2", keep)
    assert chk["pass"], chk
    G.cams_join(T, f"{E2D}/tables/cams_vggt.npz")
    assert T["cams_missing"] == 0
    Zr = dict(np.load(f"{E2D}/tables/rot_vggt.npz")); n = len(Zr["item"])
    Rt = {k: v for k, v in Zr.items() if isinstance(v, np.ndarray) and len(v) == n} | {"n": n}
    Rt["lr0"], Rt["lrm"] = Rt["hyp"][:, 5], Rt["hyp"][:, 6]
    add_cams(Rt, f"{E2D}/tables/cams_vggt.npz")
    return T, Rt


def rot_measures(Rt, thr):
    """Rotation-control windows (pure rotation, s = 0, both classes) flattened by each rule."""
    g = k2_gate(Rt)
    return {nm: dict(flattened=int(f.sum()), n=int(Rt["n"]), share=float(f.mean())) for nm, f in rules(Rt, g, thr).items()}


# ----------------------------------------------------------------------------- unit tests

def synth_pairs(kind, rng, n=1500, f=400.0, c=(259.0, 259.0), noise=0.3):
    K = np.array([[f, 0, c[0]], [0, f, c[1]], [0, 0, 1.0]])
    u, v = rng.uniform(20, 498, n), rng.uniform(20, 498, n)
    if kind == "plane":
        Z = 3.0 + 0.4 * (u - c[0]) / f                     # a slanted plane
    else:
        Z = rng.uniform(1.5, 6.0, n)                       # a 3D scene
    X = np.linalg.inv(K) @ np.vstack([u, v, np.ones(n)]) * Z
    a = np.deg2rad(3.0); Rm = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    t = np.zeros(3) if kind == "rotation" else np.array([0.25, 0.02, 0.05])
    x = K @ (Rm @ X + t[:, None])
    p0 = np.c_[u, v] + rng.normal(0, noise, (n, 2)); p1 = (x[:2] / x[2]).T + rng.normal(0, noise, (n, 2))
    return p0, p1, f, c


def test(_A):
    from refine_ba import classical_stats
    ok_all, log = True, []
    rng = np.random.default_rng(0)
    for kind, want in (("plane", "<0"), ("rotation", "<0"), ("scene", ">0")):
        g = [classical_stats(*synth_pairs(kind, rng))[3] for _ in range(5)]
        ok = all(x < 0 for x in g) if want == "<0" else all(x > 0 for x in g)
        ok_all &= ok; log.append(f"synthetic {kind}: (GRIC(H)-GRIC(F))/n = {np.round(g, 3).tolist()} want {want}: {ok}")
    # baseline_eval_vggt.json: gric(+gate) with the frozen gate on its grid, OOD v2 test, 4 copies
    ref = json.load(open(f"{RIG}/baseline_eval_vggt.json"))
    T = add_cams(R.load_test(argparse.Namespace(data=RIG)), f"{F9D}/f9_cams_test.npz")
    worst = 0.0; n_cmp = 0
    for fam, gated in (("gric+gate", True), ("gric", False)):
        for st, cur in ref["families"][fam]["test"].items():
            Ts = R.sub(T, T["set"] == st)
            gric = D1.raft_stats(Ts)[:, 3]
            for t, e in cur["curve"].items():
                with np.errstate(invalid="ignore"):
                    flat = np.isfinite(gric) & (gric < float(t)) & ((Ts["gate"] == 1) | (not gated))
                M = R.test_metrics(Ts, R.q_flat(Ts, flat))
                for a, b in ((M["print_hi"], e["print_p3d_s>=0.04"]), (M["scene_drop"], e["scene_drop_pooled"]),
                             (M["scene_drop_worst"], e["scene_drop_worst"])):
                    worst = max(worst, abs(a - b)); n_cmp += 1
    ok = worst < 1e-9; ok_all &= ok
    log.append(f"baseline_eval_vggt.json gric / gric+gate reproduced on {n_cmp} values (4 copies x 13 thresholds x 3): max abs diff {worst:.2e}: {ok}")
    Dv = load_dev()
    thr = D1.criterion_pick(D1.criterion_sweep(Dv, scores(Dv, k2_gate(Dv))["RAFT + gate"]))
    ok = abs(-thr - 0.006) < 5e-6; ok_all &= ok
    log.append(f"D1 RAFT + gate dev pick reproduced: off-plane <= {-thr:.5f} (D1 0.00600): {ok}")
    print("\n".join(log)); print(f"[test] PASS={ok_all}")
    if not ok_all:
        raise SystemExit(1)


# ----------------------------------------------------------------------------- dev picks

def dev(A):
    Dv = load_dev(); g = k2_gate(Dv); sc = scores(Dv, g)
    res = {"set": "ooddev", "n": int(Dv["n"]), "gate": "K2 (gate_f9 min2nf, c = 0)", "criterion": "scene P(3D) drop <= 0.02 pooled s>0 and "
           "<= 0.05 at every level with >= 30 scenes; fewest prints 3D at s >= 0.04", "families": {}}
    cols = ("prints3D_0<s<0.04_pct", "prints3D_s>=0.04_pct", "scene_drop_pooled_pp", "scene_drop_s0.01_pp", "scene_drop_worst_pp",
            "rot_s0_flattened_pct", "rot_s0_p3d_drop_pp", "passes")
    for fam in ("GRIC + gate", "RAFT + gate", "SIFT + gate", "RBA tau"):
        sw = D1.criterion_sweep(Dv, sc[fam]); thr = D1.criterion_pick(sw)
        e = {"threshold_u": thr, "n_thresholds": int(len(sw["u"])), "n_passing": int(sw["ok"].sum()),
             "at_pick": dict(zip(cols, D1.criterion_apply(sw, thr)))}
        if fam == "GRIC + gate":
            e["rule"] = f"flatten iff gate AND (GRIC(H) - GRIC(F)) / n <= {-thr!r}"
            u0 = sw["u"][sw["u"] > 0]
            e["torr_t0_at_dev"] = dict(zip(cols, D1.criterion_apply(sw, float(u0.min())))) if len(u0) else None
        if fam == "RAFT + gate":
            e["rule"] = f"flatten iff gate AND RAFT off-plane fraction <= {-thr!r}"
        if fam == "SIFT + gate":
            e["rule"] = f"flatten iff gate AND SIFT off-plane fraction <= {-thr!r}"
        if fam == "RBA tau":
            e["note"] = "reference only: the frozen rule is tau = 5000 (picked on a grid on 23 Oct), not this full-sweep pick"
        res["families"][fam] = e
    out = os.path.join(A.out, "c5_dev.json")
    json.dump(res, open(out, "w"), indent=1, default=float)
    print(json.dumps(res, indent=1, default=float)); print("wrote", out)


# ----------------------------------------------------------------------------- apply (once, after the freeze)

def frozen_thresholds(path):
    F = json.load(open(path))
    return {fam: float(F["families"][fam]["threshold_u"]) for fam in FAMS}


def apply(A):
    thr = frozen_thresholds(A.frozen)
    Dv = load_dev(); sc = scores(Dv, k2_gate(Dv))            # the frozen file must equal a fresh dev pick
    for fam in FAMS:
        assert D1.criterion_pick(D1.criterion_sweep(Dv, sc[fam])) == thr[fam], fam
    res = {"thresholds_u": thr, "sets": {}}
    S = load_ood()
    for st, Ts in S.items():
        g = k2_gate(Ts); rl = rules(Ts, g, thr); boot = R.Boot(Ts["scene"])
        res["sets"][st] = {nm: measures(Ts, f, rl["RBA-select"], boot) for nm, f in rl.items()}
    res["sets"]["ood_rotation_control"] = rot_measures(load_rot_ood(), thr)
    T, Rt = load_spp()
    g = k2_gate(T); rl = rules(T, g, thr); boot = R.Boot(T["scene"])
    res["sets"]["scannetpp"] = {nm: measures(T, f, rl["RBA-select"], boot) for nm, f in rl.items()}
    res["sets"]["scannetpp_rotation_control"] = rot_measures(Rt, thr)
    out = os.path.join(A.out, "c5_apply.json")
    json.dump(res, open(out, "w"), indent=1, default=float)
    for st in ("oodtum", "oodeth", "scannetpp"):
        print(f"== {st}")
        for nm, m in res["sets"][st].items():
            fp, fs, fr = m["flattened prints_s>0"], m["flattened scenes_s>0"], m["flattened scenes_s=0 (rotation only)"]
            print(f"  {nm:28s} prints flat s>0 {100 * fp['share']:5.1f} [{100 * fp['ci'][0]:.1f}, {100 * fp['ci'][1]:.1f}]"
                  f" | scenes flat s>0 {100 * fs['share']:4.1f} [{100 * fs['ci'][0]:.1f}, {100 * fs['ci'][1]:.1f}]"
                  f" | rot s=0 scenes flat {100 * fr['share']:4.1f} | crit {m['house criterion holds']}")
    for st in ("ood_rotation_control", "scannetpp_rotation_control"):
        print(f"== {st}: " + "; ".join(f"{nm} {v['flattened']}/{v['n']}" for nm, v in res["sets"][st].items()))
    print("wrote", out)


# ----------------------------------------------------------------------------- 1.3: pooled s > 0, one threshold per method

def auc_boot(score, pos, neg, cid, C, W):
    """AUROC (ties half) per bootstrap row of W from the per-cluster ROC counts; the never-flatten group (-inf) closes at (1, 1)."""
    cur = D1.Curve(score, pos, neg, cid, C)
    if cur.U == 0:
        return np.full(len(W), 0.5)
    TP, FP, P, N = cur.counts(W)
    with np.errstate(invalid="ignore", divide="ignore"):
        tpr = np.c_[np.zeros(len(W)), TP / P[:, None], np.ones(len(W))]
        fpr = np.c_[np.zeros(len(W)), FP / N[:, None], np.ones(len(W))]
    return np.sum((fpr[:, 1:] - fpr[:, :-1]) * (tpr[:, 1:] + tpr[:, :-1]) / 2, axis=1)


def pooled(A):
    thr = frozen_thresholds(A.frozen) if A.frozen else None
    sets = dict(load_ood())
    if A.with_spp:
        sets["scannetpp"] = load_spp()[0]
    res = {"note": "exploration: OOD v2 test was read many times; ScanNet++ only with --with_spp after the section 12 freeze", "sets": {}}
    for st, Ts in sets.items():
        g = k2_gate(Ts); sc = scores(Ts, g); s = Ts["s"]
        pos, neg = (Ts["cls"] == "print") & (s > 0), R.is_scene(Ts) & (s > 0)
        u = sorted(set(Ts["scene"])); cid = np.array([u.index(x) for x in Ts["scene"]]); C = len(u)
        W = D1.boot_weights(C, A.boot); W1 = np.ones((1, C))
        rba = R.flat_final(Ts, g=g)
        fpr_rba = float(rba[neg].mean())
        out = {"n_prints_s>0": int(pos.sum()), "n_scenes_s>0": int(neg.sum()), "n_clusters": C, "families": {}}
        for fam in ("RBA tau", "GRIC + gate", "RAFT + gate", "SIFT + gate"):
            v = sc[fam]
            if not np.isfinite(v[pos | neg]).any():
                continue
            a1, ab = auc_boot(v, pos, neg, cid, C, W1)[0], auc_boot(v, pos, neg, cid, C, W)
            e = {"auroc_pooled_s>0": float(a1), "auroc_ci": list(D1.ci(ab)), "auroc_ties_half_check": float(R.auc_ties(v[pos], v[neg]))}
            cur = D1.Curve(v, pos, neg, cid, C)
            tp, fp, t_m = cur.at_fpr(W1, fpr_rba)
            e["at_rba_pooled_fpr"] = dict(target_fpr=fpr_rba, threshold=float(t_m[0]), tpr=float(tp[0]), fpr=float(fp[0]),
                                          tpr_small=float((v[pos & (s < 0.04)] >= t_m[0]).mean()), tpr_large=float((v[pos & (s >= 0.04)] >= t_m[0]).mean()),
                                          fpr_small=float((v[neg & (s < 0.04)] >= t_m[0]).mean()), fpr_large=float((v[neg & (s >= 0.04)] >= t_m[0]).mean()))
            if fam == "RBA tau":
                f = rba
                e["frozen_rule"] = dict(tpr=float(f[pos].mean()), fpr=float(f[neg].mean()), tpr_small=float(f[pos & (s < 0.04)].mean()),
                                        tpr_large=float(f[pos & (s >= 0.04)].mean()), fpr_small=float(f[neg & (s < 0.04)].mean()),
                                        fpr_large=float(f[neg & (s >= 0.04)].mean()))
            elif thr is not None and fam in thr:
                f = v >= thr[fam]
                e["dev_pick"] = dict(threshold=thr[fam], tpr=float(f[pos].mean()), fpr=float(f[neg].mean()), tpr_small=float(f[pos & (s < 0.04)].mean()),
                                     tpr_large=float(f[pos & (s >= 0.04)].mean()), fpr_small=float(f[neg & (s < 0.04)].mean()),
                                     fpr_large=float(f[neg & (s >= 0.04)].mean()))
            out["families"][fam] = e
        res["sets"][st] = out
    out = os.path.join(A.out, "c5_pooled.json" if not A.with_spp else "c5_pooled_with_spp.json")
    json.dump(res, open(out, "w"), indent=1, default=float)
    for st, o in res["sets"].items():
        print(f"== {st} (prints {o['n_prints_s>0']}, scenes {o['n_scenes_s>0']}, clusters {o['n_clusters']})")
        for fam, e in o["families"].items():
            m = e["at_rba_pooled_fpr"]; dp = e.get("dev_pick") or e.get("frozen_rule")
            print(f"  {fam:12s} AUROC {e['auroc_pooled_s>0']:.3f} [{e['auroc_ci'][0]:.3f}, {e['auroc_ci'][1]:.3f}] | at RBA FPR {100 * m['target_fpr']:.2f}%: "
                  f"TPR {100 * m['tpr']:.1f} (small {100 * m['tpr_small']:.1f}, large {100 * m['tpr_large']:.1f}; scene FPR small {100 * m['fpr_small']:.2f})"
                  + (f" | own single threshold: TPR {100 * dp['tpr']:.1f} FPR {100 * dp['fpr']:.2f} (small FPR {100 * dp['fpr_small']:.2f})" if dp else ""))
    print("wrote", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["test", "dev", "apply", "pooled"])
    ap.add_argument("--frozen", default=None, help="c5_dev.json as frozen in FREEZE_E2 section 12")
    ap.add_argument("--out", default=f"{ROOT}/ops/reports/C5_data")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--with_spp", action="store_true", help="pooled: add ScanNet++ (only after the section 12 freeze)")
    A = ap.parse_args()
    os.makedirs(A.out, exist_ok=True)
    warnings.simplefilter("ignore", RuntimeWarning)
    {"test": test, "dev": dev, "apply": apply, "pooled": pooled}[A.mode](A)


if __name__ == "__main__":
    main()
