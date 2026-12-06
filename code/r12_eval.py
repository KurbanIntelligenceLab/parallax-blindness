"""R12 evaluation: RBA-select with a classical matcher vs RAFT, as pre-registered in ops/LOG.md (24 Oct 01:58).

Inputs: compact tables (rigor_extract.py / r12_extract.py) of the decision-free fields and the base harness reports.
  RAFT (stored runs): <rigor>/tables/dev_vggt.npz (rba_dev4_raw), test_vggt.npz (rba_sel4_raw; processed copy used)
  classical (refine_ba_match.py): <r12>/tables/{lk,sift}_{dev,test}.npz (end to end), lkraft_{dev,test}_{raft,lk}.npz (B)
Rule: the frozen RBA-select rule (LOG 23 Oct 03:30), applied offline with the SAVED gate (rba_apply.py logic: gate AND LR0 >
5000 AND LR0 >= LR-1 AND max 3x3 region gain < 0.3 over regions with >= 100 points). Flat -> q = 0, else the base q (exact).
Sections:
  dev   frozen-rule dev summary per matcher, the pre-registered tau re-pick (end-to-end matchers), decision agreement and the
        parallax diagnostics on ooddev; writes <out>/dev.json and <out>/dev_picks.json (no test file is opened)
  test  needs <out>/dev_picks.json and --dev_picks_logged: per test set (TUM, ETH3D) print P(3D) per s and pooled s >= 0.04,
        scene drop pooled / per s / worst, agreement with RAFT, paired scene-cluster bootstrap classical - RAFT (prints s >= 0.04,
        prints 0 < s < 0.04, scenes s > 0, s = 0.01, s = 0.02, s = 0), the same at the re-picked tau, the common-support subset,
        SIFT region density, and the diagnostics; writes <out>/test.json and CSVs."""
import argparse, json, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rigor_tables as rt

TAU, LAM, MINP = 5000.0, 0.3, 100
SMALL_S = (0.01, 0.02, 0.04)
SETS = ("oodtum", "oodeth")


# ----------------------------------------------------------------------------- tables

def take(T, idx):
    n = T["n"]
    out = {k: (v[idx] if isinstance(v, np.ndarray) and len(v) == n else v) for k, v in T.items()}
    out["n"] = len(idx)
    return out


def align(TR, TM):
    """Rows of both tables with the same seq_dir, in one order. Returns (TR', TM', n_only_R, n_only_M)."""
    iR = {str(s): i for i, s in enumerate(TR["seq_dir"])}
    iM = {str(s): i for i, s in enumerate(TM["seq_dir"])}
    keys = sorted(set(iR) & set(iM))
    return take(TR, np.array([iR[k] for k in keys], int)), take(TM, np.array([iM[k] for k in keys], int)), len(iR) - len(keys), len(iM) - len(keys)


def flat(T, tau=TAU):
    g = T["gate"] == 1
    with np.errstate(invalid="ignore"):
        return rt.flat_final(T, tau, LAM, MINP, g=g)


def rot_of(T):
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return np.nanmax(T["info"][:, :, 1], axis=1), np.nanmedian(T["info"][:, :, 2], axis=1)


def support(T, n_min=100):
    mn = T["match_n"][:, :, 3]
    return np.all(np.nan_to_num(mn, nan=0) >= n_min, axis=1)


# ----------------------------------------------------------------------------- statistics

def boot_medians(boot, vals_masks):
    """Cluster bootstrap of medians: vals_masks = [(v, mask), ...] share the same cluster draws. Returns, per entry, the median
    and a 95 % CI, plus the CI of entry 0 minus entry 1 when two are given."""
    C, cid, draws = boot.C, boot.cid, boot.draws
    prep = []
    for v, m in vals_masks:
        m = m & np.isfinite(v)
        o = np.argsort(v[m]); prep.append((v[m][o], cid[m][o]))
    meds = [[] for _ in prep]
    for d in draws:
        cnt = np.bincount(d, minlength=C)
        for j, (vv, cc) in enumerate(prep):
            w = cnt[cc].astype(float)
            if len(vv) == 0 or w.sum() == 0:
                meds[j].append(np.nan); continue
            cw = np.cumsum(w); meds[j].append(vv[np.searchsorted(cw, 0.5 * cw[-1])])
    meds = [np.array(x) for x in meds]
    out = []
    for (vv, _), mb in zip(prep, meds):
        ok = np.isfinite(mb)
        out.append({"median": float(np.median(vv)) if len(vv) else None, "n": int(len(vv)),
                    "ci": [float(np.percentile(mb[ok], 2.5)), float(np.percentile(mb[ok], 97.5))] if ok.any() else None})
    if len(prep) == 2:
        dd = meds[0] - meds[1]; ok = np.isfinite(dd)
        md = (out[0]["median"] - out[1]["median"]) if out[0]["median"] is not None and out[1]["median"] is not None else None
        out.append({"diff": md, "ci": [float(np.percentile(dd[ok], 2.5)), float(np.percentile(dd[ok], 97.5))] if ok.any() else None})
    return out


def r4(x):
    return None if x is None or (isinstance(x, float) and x != x) else round(float(x), 4)


def agreement(fa, fb, T):
    s, cls = T["s"], T["cls"]
    tab = {}
    for c in ("print", "scene"):
        for x in sorted(set(s)):
            m = (cls == c) & (s == x)
            if m.any():
                tab[f"{c}_{x:g}"] = [r4(float((fa[m] == fb[m]).mean())), int(m.sum()), int(fa[m].sum()), int(fb[m].sum())]
    return {"overall": r4(float((fa == fb).mean())), "n": int(len(fa)), "flat_a": int(fa.sum()), "flat_b": int(fb.sum()),
            "a_only": int((fa & ~fb).sum()), "b_only": int((fb & ~fa).sum()), "per_class_s": tab}


def summary_metrics(T, fl):
    M = rt.test_metrics(T, rt.q_flat(T, fl))
    return {"print_hi": r4(M["print_hi"]), "print_hi_base": r4(M["print_hi_base"]), "n_print_hi": M["n_print_hi"],
            "scene_drop": r4(M["scene_drop"]), "scene_drop_worst": r4(M["scene_drop_worst"]), "n_scene_pos": M["n_scene_pos"],
            "per_s": {f"{x:g}": {"print": r4(M["print"][x]), "print_base": r4(M["print_base"][x]), "n_print": M["n_print"][x],
                                 "scene": r4(M["scene"][x]), "scene_base": r4(M["scene_base"][x]), "n_scene": M["n_scene"][x]}
                      for x in M["levels"]},
            "flat_print_hi": r4(float(fl[(T["cls"] == "print") & (T["s"] >= 0.04)].mean())),
            "flat_scene_pos": r4(float(fl[rt.is_scene(T) & (T["s"] > 0)].mean()))}


def paired(T, fa, fb, boot):
    """Paired cluster-bootstrap differences a - b of P(3D) after the rules."""
    qa, qb = rt.q_flat(T, fa) > 0.5, rt.q_flat(T, fb) > 0.5
    pr, sc, s = T["cls"] == "print", rt.is_scene(T), T["s"]
    masks = {"prints s>=0.04": pr & (s >= 0.04), "prints 0<s<0.04": pr & (s > 0) & (s < 0.04), "scenes s>0": sc & (s > 0),
             "scenes s=0.01": sc & (s == 0.01), "scenes s=0.02": sc & (s == 0.02), "scenes s=0": sc & (s == 0)}
    out = {}
    for nm, m in masks.items():
        if m.any():
            d = boot.diff(m, qa, qb)
            out[nm] = {"a": r4(float(qa[m].mean())), "b": r4(float(qb[m].mean())), "diff": r4(d["diff"]), "ci": [r4(d["lo"]), r4(d["hi"])],
                       "n": d["n"], "n_clusters": d["n_clusters"]}
    return out


def diagnostics(TR, TM, boot):
    """Paired per-sequence parallax diagnostics RAFT vs classical (end-to-end tables or the B tables)."""
    rotR, fitR = rot_of(TR); rotM, fitM = rot_of(TM)
    s, sc, pr = TR["s"], rt.is_scene(TR), TR["cls"] == "print"
    groups = {"scenes s=0.01-0.04": sc & np.isin(s, SMALL_S), "prints s=0.01-0.04": pr & np.isin(s, SMALL_S), "all s=0": s == 0}
    for x in SMALL_S:
        groups[f"scenes s={x:g}"] = sc & (s == x); groups[f"prints s={x:g}"] = pr & (s == x)
    with np.errstate(all="ignore"):
        lrat = np.log(rotM / rotR)
    out = {}
    for g, m in groups.items():
        e = {"n": int(m.sum())}
        for nm, vR, vM in (("rot", rotR, rotM), ("fit", fitR, fitM), ("lr0", TR["lr0"], TM["lr0"]), ("sigma", TR["hyp"][:, 4], TM["hyp"][:, 4])):
            okR, okM = m & np.isfinite(vR), m & np.isfinite(vM)
            e[nm] = [r4(float(np.median(vR[okR]))) if okR.any() else None, r4(float(np.median(vM[okM]))) if okM.any() else None]
        e["gate"] = [r4(float((TR["gate"][m] == 1).mean())), r4(float((TM["gate"][m] == 1).mean()))]
        e["lr0>5000"] = [r4(float((np.nan_to_num(TR["lr0"][m], nan=-1e30) > TAU).mean())), r4(float((np.nan_to_num(TM["lr0"][m], nan=-1e30) > TAU).mean()))]
        e["log_rot_ratio"] = boot_medians(boot, [(lrat, m)])[0]
        out[g] = e
    out["scenes-prints log_rot_ratio"] = boot_medians(boot, [(lrat, groups["scenes s=0.01-0.04"]), (lrat, groups["prints s=0.01-0.04"])])[2]
    return out


def gamma_diag(TL, boot):
    """B tables: per-sequence medians over frames of the parallax gain gamma, the displacement gap and the rotation misfits."""
    pp = TL["pp_frame"]                                                    # [n, 3, 8]
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gam = np.nanmedian(pp[:, :, 6], axis=1); gap = np.nanmedian(pp[:, :, 3], axis=1)
        rr, rl, mr = np.nanmax(pp[:, :, 4], axis=1), np.nanmax(pp[:, :, 5], axis=1), np.nanmedian(pp[:, :, 7], axis=1)
        gam_big = np.nanmedian(np.where(pp[:, :, 7] >= 0.5, pp[:, :, 6], np.nan), axis=1)
        keep = np.nanmedian(pp[:, :, 2] / pp[:, :, 1], axis=1)
    s, sc, pr = TL["s"], rt.is_scene(TL), TL["cls"] == "print"
    groups = {"scenes s=0.01-0.04": sc & np.isin(s, SMALL_S), "prints s=0.01-0.04": pr & np.isin(s, SMALL_S), "all s=0": s == 0}
    for x in (0.01, 0.02, 0.04, 0.08):
        groups[f"scenes s={x:g}"] = sc & (s == x); groups[f"prints s={x:g}"] = pr & (s == x)
    out = {}
    for g, m in groups.items():
        if not m.any():
            continue
        b = boot_medians(boot, [(gam, m)])[0]
        out[g] = {"n": int(m.sum()), "gamma": b, "gamma_rRAFT>=0.5px": boot_medians(boot, [(gam_big, m)])[0],
                  "disp_gap_px": r4(float(np.nanmedian(gap[m]))), "rot_raft": r4(float(np.nanmedian(rr[m]))),
                  "rot_lk": r4(float(np.nanmedian(rl[m]))), "med_r_raft": r4(float(np.nanmedian(mr[m]))),
                  "lk_keep_share": r4(float(np.nanmedian(keep[m])))}
    out["scenes-prints gamma"] = boot_medians(boot, [(gam, groups["scenes s=0.01-0.04"]), (gam, groups["prints s=0.01-0.04"])])[2]
    return out


# ----------------------------------------------------------------------------- dev

def dev_pick(Td):
    rows = []
    for t in rt.TAUS:
        sm = rt.dev_summary(Td, rt.q_flat(Td, flat(Td, t)))
        rows.append({"tau": t, "scene_drop_pooled": r4(sm[0]), "scene_drop_worst": r4(sm[1]), "print_hi": r4(sm[2]), "pass": bool(rt.passes(sm))})
    ok = [r for r in rows if r["pass"]]
    pick = min(ok, key=lambda r: (r["print_hi"], r["scene_drop_pooled"], -r["tau"])) if ok else None
    return pick, rows


def sec_dev(A):
    rep = f"{A.rigor}/base/report_dev_v3_vggt.json"
    TRd = rt.load_table(f"{A.rigor}/tables/dev_vggt.npz", rep, dev=True)
    res, picks = {}, {}
    fr = flat(TRd); sm = rt.dev_summary(TRd, rt.q_flat(TRd, fr))
    res["raft_frozen_full"] = {"n": TRd["n"], "summary": [r4(x) for x in sm],
                               "gate_recomputed_equals_saved": r4(float((rt.gate_of(TRd) == (TRd["gate"] == 1)).mean()))}
    print(f"[dev] RAFT frozen (all {TRd['n']}): drop {sm[0]:+.3f} worst {sm[1]:+.3f} print {sm[2]:.3f}  (LOG: 0.013 / 0.028 / 0.229)")
    for m in ("lk", "sift"):
        f = f"{A.r12}/tables/{m}_dev.npz"
        if not os.path.exists(f):
            print(f"[dev] {m}: no table"); continue
        TM = rt.load_table(f, rep, dev=True)
        TR, TM, oR, oM = align(TRd, TM)
        boot = rt.Boot(TR["scene"])
        fR, fM = flat(TR), flat(TM)
        smR, smM = rt.dev_summary(TR, rt.q_flat(TR, fR)), rt.dev_summary(TM, rt.q_flat(TM, fM))
        pick, grid = dev_pick(TM)
        picks[m] = pick
        rot = TM["match_n"]
        res[m] = {"n": TM["n"], "only_raft": oR, "only_matcher": oM, "raft": [r4(x) for x in smR], "matcher": [r4(x) for x in smM],
                  "tau_grid": grid, "tau_pick": pick, "agreement": agreement(fR, fM, TR),
                  "points_used_median": [r4(float(np.nanmedian(rot[:, j, 3]))) for j in range(3)],
                  "points_after_check_median": [r4(float(np.nanmedian(rot[:, j, 2]))) for j in range(3)],
                  "support_share": r4(float(support(TM).mean())), "diagnostics": diagnostics(TR, TM, boot)}
        print(f"[dev] {m}: n {TM['n']} (only RAFT {oR}, only {m} {oM}); frozen RAFT drop {smR[0]:+.3f} worst {smR[1]:+.3f} print {smR[2]:.3f} | "
              f"{m} drop {smM[0]:+.3f} worst {smM[1]:+.3f} print {smM[2]:.3f}; agreement {res[m]['agreement']['overall']}; "
              f"tau pick {pick}")
    # B: LK at RAFT's points (S7 dev subset)
    fr_, fl_ = f"{A.r12}/tables/lkraft_dev_raft.npz", f"{A.r12}/tables/lkraft_dev_lk.npz"
    if os.path.exists(fr_) and os.path.exists(fl_):
        TR, TL, oR, oL = align(rt.load_table(fr_, rep, dev=True), rt.load_table(fl_, rep, dev=True))
        boot = rt.Boot(TR["scene"]); fR, fL = flat(TR), flat(TL)
        res["lk_at_raft"] = {"n": TR["n"], "only_raft": oR, "only_lk": oL, "agreement": agreement(fR, fL, TR),
                             "raft": [r4(x) for x in rt.dev_summary(TR, rt.q_flat(TR, fR))],
                             "lk": [r4(x) for x in rt.dev_summary(TL, rt.q_flat(TL, fL))],
                             "diagnostics": diagnostics(TR, TL, boot), "gamma": gamma_diag(TL, boot)}
        print(f"[dev] lk_at_raft: n {TR['n']}; agreement {res['lk_at_raft']['agreement']['overall']}; "
              f"gamma scenes {res['lk_at_raft']['gamma']['scenes s=0.01-0.04']['gamma']}, prints {res['lk_at_raft']['gamma']['prints s=0.01-0.04']['gamma']}")
    os.makedirs(A.out, exist_ok=True)
    json.dump(res, open(f"{A.out}/dev.json", "w"), indent=1)
    json.dump(picks, open(f"{A.out}/dev_picks.json", "w"), indent=1)
    print(f"[dev] wrote {A.out}/dev.json, dev_picks.json")


# ----------------------------------------------------------------------------- test

def sec_test(A):
    assert A.dev_picks_logged, "log the dev picks in ops/LOG.md first, then pass --dev_picks_logged"
    picks = json.load(open(f"{A.out}/dev_picks.json"))
    rep = f"{A.rigor}/base/report_v3_vggt.json"
    TRall = rt.load_table(f"{A.rigor}/tables/test_vggt.npz", rep)
    res = {"picks": picks}
    for m in ("lk", "sift"):
        f = f"{A.r12}/tables/{m}_test.npz"
        if not os.path.exists(f):
            continue
        TMall = rt.load_table(f, rep)
        res[m] = {}
        for st in SETS:
            TR, TM, oR, oM = align(rt.sub(TRall, TRall["set"] == st), rt.sub(TMall, TMall["set"] == st))
            boot = rt.Boot(TR["scene"])
            fR, fM = flat(TR), flat(TM)
            e = {"n": TM["n"], "only_raft": oR, "only_matcher": oM, "base_raft_frozen": summary_metrics(TR, fR),
                 "matcher_frozen": summary_metrics(TM, fM), "agreement": agreement(fR, fM, TR), "paired_matcher_minus_raft": paired(TR, fM, fR, boot),
                 "paired_raft_minus_base": paired(TR, fR, np.zeros(TR["n"], bool), boot),
                 "paired_matcher_minus_base": paired(TR, fM, np.zeros(TR["n"], bool), boot)}
            if picks.get(m):
                t = picks[m]["tau"]; fP = flat(TM, t)
                e["matcher_repick"] = {"tau": t, **summary_metrics(TM, fP)}
                e["paired_repick_minus_raft"] = paired(TR, fP, fR, boot)
            sup = support(TM)
            e["support_share"] = r4(float(sup.mean()))
            if sup.any():
                TRs, TMs = take(TR, np.where(sup)[0]), take(TM, np.where(sup)[0])
                bs = rt.Boot(TRs["scene"])
                e["support"] = {"n": int(sup.sum()), "raft": summary_metrics(TRs, flat(TRs)), "matcher": summary_metrics(TMs, flat(TMs)),
                                "agreement": agreement(flat(TRs), flat(TMs), TRs), "paired_matcher_minus_raft": paired(TRs, flat(TMs), flat(TRs), bs)}
            rmx = rt.rmax_of(TM, MINP)
            has = TM["has_rba"] == 1
            e["no_region_share"] = r4(float((~np.isfinite(rmx[has])).mean())) if has.any() else None
            e["no_rba_share"] = r4(float((~has).mean()))
            e["points_used_median"] = [r4(float(np.nanmedian(TM["match_n"][:, j, 3]))) for j in range(3)]
            e["points_after_check_median_per_s"] = {f"{x:g}": r4(float(np.nanmedian(TM["match_n"][TM["s"] == x][:, :, 2]))) for x in sorted(set(TM["s"]))}
            e["diagnostics"] = diagnostics(TR, TM, boot)
            res[m][st] = e
            pm = e["paired_matcher_minus_raft"]
            print(f"== {m} {st}: n {TM['n']} agreement {e['agreement']['overall']} | prints s>=0.04 RAFT {e['base_raft_frozen']['print_hi']} "
                  f"{m} {e['matcher_frozen']['print_hi']} (base {e['base_raft_frozen']['print_hi_base']}) | scene drop RAFT {e['base_raft_frozen']['scene_drop']} "
                  f"{m} {e['matcher_frozen']['scene_drop']}")
            for nm, d in pm.items():
                print(f"     {m}-RAFT {nm:16s} {d['a']:.3f} vs {d['b']:.3f}  {d['diff']:+.4f} [{d['ci'][0]:+.4f}, {d['ci'][1]:+.4f}] n={d['n']}")
    fr_, fl_ = f"{A.r12}/tables/lkraft_test_raft.npz", f"{A.r12}/tables/lkraft_test_lk.npz"
    if os.path.exists(fr_) and os.path.exists(fl_):
        TRb, TLb = rt.load_table(fr_, rep), rt.load_table(fl_, rep)
        s7 = json.load(open(A.s7_ref)) if A.s7_ref and os.path.exists(A.s7_ref) else {}
        res["lk_at_raft"] = {}
        for st in SETS:
            TR, TL, oR, oL = align(rt.sub(TRb, TRb["set"] == st), rt.sub(TLb, TLb["set"] == st))
            boot = rt.Boot(TR["scene"]); fR, fL = flat(TR), flat(TL)
            e = {"n": TR["n"], "only_raft": oR, "only_lk": oL, "raft_common": summary_metrics(TR, fR), "lk_common": summary_metrics(TL, fL),
                 "agreement": agreement(fR, fL, TR), "paired_lk_minus_raft": paired(TR, fL, fR, boot),
                 "diagnostics": diagnostics(TR, TL, boot), "gamma": gamma_diag(TL, boot)}
            if s7:
                ref = np.array([bool(s7.get(str(sd), {}).get("switch", False)) for sd in TR["seq_dir"]])
                have = np.array([str(sd) in s7 for sd in TR["seq_dir"]])
                e["s7_ref_vs_raft_common"] = agreement(ref[have], fR[have], take(TR, np.where(have)[0]))
            res["lk_at_raft"][st] = e
            g = e["gamma"]
            print(f"== lk_at_raft {st}: n {TR['n']} agreement {e['agreement']['overall']} | gamma scenes {g['scenes s=0.01-0.04']['gamma']} "
                  f"prints {g['prints s=0.01-0.04']['gamma']} diff {g['scenes-prints gamma']}")
            for nm, d in e["paired_lk_minus_raft"].items():
                print(f"     LK-RAFT {nm:16s} {d['a']:.3f} vs {d['b']:.3f}  {d['diff']:+.4f} [{d['ci'][0]:+.4f}, {d['ci'][1]:+.4f}] n={d['n']}")
    json.dump(res, open(f"{A.out}/test.json", "w"), indent=1)
    # long CSV of per-s P(3D)
    rows = []
    for m in ("lk", "sift"):
        for st in SETS:
            e = res.get(m, {}).get(st)
            if not e:
                continue
            for x, v in e["base_raft_frozen"]["per_s"].items():
                w = e["matcher_frozen"]["per_s"][x]
                rows.append([m, st, x, v["print_base"], v["print"], w["print"], v["n_print"], v["scene_base"], v["scene"], w["scene"], v["n_scene"]])
    rt.write_csv(f"{A.out}/test_per_s.csv", ["matcher", "set", "s", "print_base", "print_raft", "print_matcher", "n_print", "scene_base",
                                             "scene_raft", "scene_matcher", "n_scene"], rows)
    print(f"[test] wrote {A.out}/test.json, test_per_s.csv")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--section", choices=["dev", "test"], required=True)
    ap.add_argument("--rigor", default="ops/reports/scratch_results/rigor")
    ap.add_argument("--r12", default="ops/reports/R12_data")
    ap.add_argument("--out", default="ops/reports/R12_data")
    ap.add_argument("--s7_ref", default="ops/reports/R12_data/s7_ref_switch.json")
    ap.add_argument("--dev_picks_logged", action="store_true")
    A = ap.parse_args()
    {"dev": sec_dev, "test": sec_test}[A.section](A)


if __name__ == "__main__":
    main()
