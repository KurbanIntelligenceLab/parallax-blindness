"""A6c: why the RBA fit check (median free-fit residual <= 1.5 px) fails on real data. Analysis of saved fields only.

Inputs (no model is run, nothing on the cluster is read here):
  ops/reports/a6_data/fitcheck/fc_<label>.json.gz   a6c_fitcheck_extract.py (rba_info, rba_hyp, cls_stats, ... per sequence)
  ops/reports/a6_data/{ntex_rn,ntex_raw,v2flat,ark_eval,co3d_eval}.json   A6 / A6b rows (level, achieved s, scene, outcome)

The rule, the fit check and the thresholds are not touched. Everything printed here is descriptive.

Usage: python a6c_fitcheck_analyze.py [--what all|outcomes|scale|frames|hyp|finl|pose|sqns|g2c] [--json out.json]
"""
import argparse, gzip, json, math, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from a6_common import seq_key

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "ops", "reports", "a6_data")
FC = os.path.join(D, "fitcheck")
FIT_MAX = 1.5
LEVELS = [0.01, 0.02, 0.04, 0.08, 0.16, 0.32]


def load_fc(label):
    z = json.load(gzip.open(os.path.join(FC, f"fc_{label}.json.gz"), "rt"))
    return {r["key"]: r for r in z["rows"] if "error" not in r}


def nanmed(x):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    return float(np.median(x)) if len(x) else float("nan")


def build_sets():
    """name -> list of window dicts joined with the extracted fields."""
    sets = {}
    def fam_rec(rec):
        p_ = rec.split("-")
        return "-".join(p_[:2]) if p_[0] == "tum" else p_[0]
    for lab in ("ntex_rn", "ntex_raw"):
        d = json.load(open(os.path.join(D, f"{lab}.json")))
        sets[lab] = [dict(sd=r["sd"], level=r["s"], s=r["s_ach"], group=r["src"], outcome=r["outcome"], fc=lab, rel=r["r_pred"], fam="tum-fr3 floor") for r in d["rows"]]
    d = json.load(open(os.path.join(D, "v2flat.json")))
    sets["v2flat"] = [dict(sd=r["sd"], level=r["s"], s=r["s_ach"], group=r["scene"], outcome=r["outcome"], fc="v2flat", rel=r["r_pred"], fam=fam_rec(r["rec"])) for r in d["flat_rows"]]
    sets["v2ctrl"] = [dict(sd=r["sd"], level=r["s"], s=r["s_ach"], group=r["scene"], outcome=r["outcome"], fc="v2flat", rel=r["r_pred"], fam=fam_rec(r["rec"])) for r in d["control_rows"]]
    d = json.load(open(os.path.join(D, "ark_eval.json")))
    for v in ("sq", "ns"):
        sets[f"ark_{v}"] = [dict(sd=r["sd"], level=r["level"], s=r["s"], group=r["scene"], outcome=r["outcome"], fc=f"ark_{v}", name=r["name"], rel=r["r_out"], fam="ark") for r in d["rows"][v]]
    d = json.load(open(os.path.join(D, "co3d_eval.json")))
    sets["co3d"] = [dict(sd=r["sd"], level=r["s"], s=r["s_ach"], group=r["src"], outcome=r["outcome"], fc="co3d", rel=r["r_pred"], fam=r["item"].split("-")[1]) for r in d["rows"]]
    fcs = {}
    out = {}
    for name, ws in sets.items():
        lab = ws[0]["fc"]
        if lab not in fcs:
            try:
                fcs[lab] = load_fc(lab)
            except FileNotFoundError:
                fcs[lab] = None
        if fcs[lab] is None:
            continue
        rows = []
        for w in ws:
            f = fcs[lab].get(seq_key(w["sd"]))
            if f is None or not f.get("info"):
                continue
            rows.append(derive(w, f))
        out[name] = rows
    return out


def derive(w, f):
    info = np.array(f["info"], float).reshape(-1, 4)
    errs, rotm, ev = info[:, 2], info[:, 1], info[:, 3] > 0.5
    n_nan = int(np.isnan(errs).sum())
    med_all = float(np.median(errs))                     # what refine_ba.py compares with fit_max_px (NaN if any frame has no points)
    med_fin = nanmed(errs)
    any_ev = bool(ev.any())
    w = dict(w)
    w.update(key=f["key"], nf=len(info), errs=errs, rotm=rotm, ev=ev, n_nan=n_nan, med_all=med_all, med_fin=med_fin, any_ev=any_ev, gate=int(f["gate"]),
             poor=bool(any_ev and not int(f["gate"])), fc_row=f)
    w["cls"] = np.array(f["cls"], float).reshape(len(info), -1) if f.get("cls") else None
    w["rot_deg"] = np.array(f["rot_deg"], float) if f.get("rot_deg") else None
    dm = f.get("depth_med")
    w["s_model"] = (np.array(f["tnorm"], float) / dm) if (f.get("tnorm") and dm) else None
    w["nan_driven"] = w["poor"] and n_nan > 0
    w["genuine"] = w["poor"] and n_nan == 0
    w["nan_only"] = w["nan_driven"] and (med_fin <= FIT_MAX)       # would pass if the NaN frames were ignored
    return w


def pct(a, b):
    return 100.0 * a / b if b else float("nan")


def boot_group(vals, groups, stat=np.median, n=1000, seed=0):
    v = np.asarray(vals, float); g = np.asarray(groups)
    keep = ~np.isnan(v); v, g = v[keep], g[keep]
    if len(v) < 5:
        return [float("nan")] * 2
    ug = sorted(set(g.tolist())); idx = {u: np.nonzero(g == u)[0] for u in ug}
    rng = np.random.default_rng(seed)
    dr = [stat(np.concatenate([v[idx[ug[i]]] for i in rng.integers(0, len(ug), len(ug))])) for _ in range(n)]
    return [float(np.percentile(dr, 2.5)), float(np.percentile(dr, 97.5))]


# ----------------------------------------------------------------------------------------------------------------------
def t_outcomes(sets, res):
    print("\n## 1. Abstention decomposition (poor_fit = evidence present and the gate closed by the fit check), % of all windows, s > 0")
    print("%-9s %5s | %6s %6s %6s %6s | %-s" % ("set", "n", "poor", "NaN", "NaNonly", "genuine", "NaN = a frame without correspondences makes the median NaN (comparison False)"))
    res["outcomes"] = {}
    for name, rows in sets.items():
        ws = [w for w in rows if w["level"] > 0]
        n = len(ws)
        if not n:
            continue
        poor = sum(w["poor"] for w in ws); nan = sum(w["nan_driven"] for w in ws); nano = sum(w["nan_only"] for w in ws); gen = sum(w["genuine"] for w in ws)
        anynan = sum(w["n_nan"] > 0 for w in ws)
        print("%-9s %5d | %5.1f%% %5.1f%% %6.1f%% %6.1f%% | poor %d = NaN %d (of which NaN-only %d) + genuine %d; windows with any NaN frame %d" % (name, n, pct(poor, n), pct(nan, n), pct(nano, n), pct(gen, n), poor, nan, nano, gen, anynan))
        res["outcomes"][name] = dict(n=n, poor=poor, nan=nan, nan_only=nano, genuine=gen, any_nan=anynan)
        for lv in LEVELS:
            wl = [w for w in ws if abs(w["level"] - lv) < 1e-9]
            if not wl:
                continue
            p = sum(w["poor"] for w in wl); g_ = sum(w["genuine"] for w in wl); nn = sum(w["nan_driven"] for w in wl)
            print("    s=%-5g n=%4d poor %5.1f%% (genuine %5.1f%%, NaN %5.1f%%)" % (lv, len(wl), pct(p, len(wl)), pct(g_, len(wl)), pct(nn, len(wl))))


def t_scale(sets, res):
    print("\n## 2. Fit residual vs s (free-fit median residual over frames, finite frames only), px")
    res["scale"] = {}
    for name, rows in sets.items():
        ws = [w for w in rows if w["level"] > 0 and not math.isnan(w["med_fin"])]
        if not ws:
            continue
        print("%s: n=%d" % (name, len(ws)))
        line = []
        for lv in LEVELS:
            wl = [w for w in ws if abs(w["level"] - lv) < 1e-9]
            if len(wl) < 5:
                continue
            m = np.array([w["med_fin"] for w in wl]); rm = np.array([nanmed(w["rotm"][~np.isnan(w["errs"])]) for w in wl])
            ratio = np.array([nanmed((w["errs"] / np.where(w["rotm"] > 0.8, w["rotm"], np.nan))) for w in wl])
            line.append((lv, len(wl), float(np.median(m)), float(np.percentile(m, 25)), float(np.percentile(m, 75)), float(np.median(rm)), nanmed(ratio)))
            print("    s=%-5g n=%4d fit median %.2f [q25 %.2f, q75 %.2f]  rotation-only misfit (parallax proxy) %.1f  fit/rot median %.2f" % line[-1])
        use = [w for w in ws if w["s"] >= 0.03 and w["med_fin"] > 0]
        if len(use) >= 30:
            x = np.log10([w["s"] for w in use]); y = np.log10([w["med_fin"] for w in use]); g = [w["group"] for w in use]
            slope = float(np.polyfit(x, y, 1)[0])
            ug = sorted(set(g)); idx = {u: np.nonzero(np.array(g) == u)[0] for u in ug}; rng = np.random.default_rng(0)
            bs = []
            for _ in range(500):
                ii = np.concatenate([idx[ug[i]] for i in rng.integers(0, len(ug), len(ug))])
                bs.append(np.polyfit(x[ii], y[ii], 1)[0])
            print("    log-log slope of fit residual on achieved s (s >= 0.03): %.2f [%.2f, %.2f] (1 = proportional to baseline, 0 = constant)" % (slope, np.percentile(bs, 2.5), np.percentile(bs, 97.5)))
            res["scale"][name] = dict(slope=slope, slope_ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], n=len(use), rows=line)
        else:
            res["scale"][name] = dict(rows=line)


def t_frames(sets, res):
    print("\n## 3. Per-frame pattern (4-frame windows, k = 1, 2, 3 at about 1/3, 2/3, 1 of the baseline), windows with all three frames finite")
    res["frames"] = {}
    for name, rows in sets.items():
        ws = [w for w in rows if w["level"] >= 0.04 and w["nf"] == 3 and w["n_nan"] == 0]
        if len(ws) < 20:
            continue
        e = np.array([w["errs"] for w in ws])
        r31 = e[:, 2] / np.maximum(e[:, 0], 0.05)
        print("%s (s >= 0.04, n=%d): median residual by frame k=1,2,3: %.2f %.2f %.2f px; median of k=3 over k=1 %.2f (3 = proportional to baseline, 1 = constant)" % (name, len(ws), *np.median(e, axis=0), np.median(r31)))
        pg = [w for w in ws if w["poor"]]
        pat = {}
        for w in pg:
            key = "".join("x" if v > FIT_MAX else "." for v in w["errs"])
            pat[key] = pat.get(key, 0) + 1
        print("    failing frames among the %d genuine abstentions (x = residual > 1.5 px): %s" % (len(pg), dict(sorted(pat.items(), key=lambda kv: -kv[1]))))
        res["frames"][name] = dict(n=len(ws), med=[float(v) for v in np.median(e, axis=0)], ratio31=float(np.median(r31)), patterns=pat)


def t_hyp(sets, res):
    print("\n## 4. Which hypothesis: Huber cost per residual component of the fixed fits (lam = 1 model relief, 0 flat, -1 flipped) and of the free fit")
    res["hyp"] = {}
    for name, rows in sets.items():
        gen = [w for w in rows if w["genuine"] and w["level"] > 0]
        pas = [w for w in rows if w["any_ev"] and w["gate"] and w["level"] > 0]
        if len(gen) < 10:
            continue
        def stats(ws):
            c = np.array([w["fc_row"]["hyp"][:4] for w in ws], float); n = np.array([w["fc_row"]["hyp"][7] for w in ws], float)
            cb = c / n[:, None]
            best = np.argmin(c[:, 1:4], axis=1)
            lam = np.array([w["fc_row"]["params"][0] for w in ws], float); fs = np.array([w["fc_row"]["params"][3] for w in ws], float)
            return dict(n=len(ws), cost_per_comp=np.median(cb, axis=0).tolist(), best_share=[float(np.mean(best == i)) for i in range(3)],
                        ratio_h1_free=float(np.median(c[:, 1] / c[:, 0])), ratio_best_free=float(np.median(np.min(c[:, 1:4], axis=1) / c[:, 0])),
                        lam_free_median=float(np.median(lam)), lam_at_bound=float(np.mean((lam <= -1.99) | (lam >= 2.99))), lam_near1=float(np.mean(np.abs(lam - 1) < 0.3)),
                        fs_at_bound=float(np.mean((fs <= 0.801) | (fs >= 1.249))), fs_median=float(np.median(fs)))
        sg, sp = stats(gen), (stats(pas) if len(pas) >= 10 else None)
        print("%s genuine abstentions n=%d: cost/comp free %.2f | model(1) %.2f | flat(0) %.2f | flipped(-1) %.2f; best fixed: model %.0f%% flat %.0f%% flipped %.0f%%; cost(model)/cost(free) %.2f, cost(best fixed)/cost(free) %.2f; free lam median %.2f (at bound %.0f%%, within 0.3 of 1: %.0f%%); fs at bound %.0f%% (median %.2f)" % (
            name, sg["n"], *sg["cost_per_comp"], *[100 * v for v in sg["best_share"]], sg["ratio_h1_free"], sg["ratio_best_free"], sg["lam_free_median"], 100 * sg["lam_at_bound"], 100 * sg["lam_near1"], 100 * sg["fs_at_bound"], sg["fs_median"]))
        if sp:
            print("   passing windows with evidence n=%d: cost/comp free %.2f | model %.2f | flat %.2f | flipped %.2f; best fixed: model %.0f%% flat %.0f%% flipped %.0f%%; free lam median %.2f; fs at bound %.0f%%" % (
                sp["n"], *sp["cost_per_comp"], *[100 * v for v in sp["best_share"]], sp["lam_free_median"], 100 * sp["fs_at_bound"]))
        # region gains: how much of the free-fit cost per-region gains remove
        rc = np.array([w["fc_row"]["regions_cost"] / 2.0 / w["fc_row"]["hyp"][0] for w in gen if w["fc_row"].get("regions_cost") and w["fc_row"]["hyp"][0] > 0], float)
        if len(rc):
            print("   region gains (9 cells): cost of the region fit / cost of the single-gain free fit, median %.2f (genuine abstentions)" % np.median(rc))
        res["hyp"][name] = dict(genuine=sg, passing=sp, region_cost_ratio=float(np.median(rc)) if len(rc) else None)


def t_finl(sets, res):
    print("\n## 5. Are the correspondences epipolar-consistent? Fundamental-matrix RANSAC inlier ratio (1.5 px) of the same correspondences, median over frames")
    res["finl"] = {}
    for name, rows in sets.items():
        groups = {"genuine abstain": [w for w in rows if w["genuine"] and w["level"] > 0], "NaN abstain": [w for w in rows if w["nan_driven"] and w["level"] > 0],
                  "pass, evidence": [w for w in rows if w["any_ev"] and w["gate"] and w["level"] > 0]}
        out = {}
        for gname, ws in groups.items():
            if len(ws) < 10 or not ws[0]["cls"] is not None:
                continue
            fi = np.array([nanmed(w["cls"][:, 1]) for w in ws]); hi = np.array([nanmed(w["cls"][:, 0]) for w in ws])
            fi = fi[~np.isnan(fi)]
            if not len(fi):
                continue
            out[gname] = dict(n=len(ws), F_median=float(np.median(fi)), F_q25=float(np.percentile(fi, 25)), F_below_0_8=float(np.mean(fi < 0.8)), H_median=nanmed(hi))
        if out:
            print("%s: " % name + " | ".join("%s n=%d F-inlier median %.2f (q25 %.2f, share < 0.8: %.0f%%), H-inlier median %.2f" % (g, v["n"], v["F_median"], v["F_q25"], 100 * v["F_below_0_8"], v["H_median"]) for g, v in out.items()))
        res["finl"][name] = out


def t_pose(sets, res):
    print("\n## 6. Camera accuracy of the free fit against GT (ra_pose_err), median over frames, deg")
    res["pose"] = {}
    for name, rows in sets.items():
        out = {}
        for gname, ws in {"genuine abstain": [w for w in rows if w["genuine"] and w["level"] > 0 and w["fc_row"].get("pose_err")],
                          "pass, evidence": [w for w in rows if w["any_ev"] and w["gate"] and w["level"] > 0 and w["fc_row"].get("pose_err")]}.items():
            if len(ws) < 10:
                continue
            pe = [np.array(w["fc_row"]["pose_err"], float).reshape(-1, 3) for w in ws]
            out[gname] = dict(n=len(ws), rot=nanmed([nanmed(p[:, 1]) for p in pe]), trans_dir=nanmed([nanmed(p[:, 2]) for p in pe]))
        if out:
            print("%s: " % name + " | ".join("%s n=%d rotation error %.2f deg, translation direction error %.1f deg" % (g, v["n"], v["rot"], v["trans_dir"]) for g, v in out.items()))
        res["pose"][name] = out


def load_ark_meta():
    """name -> window meta (crop, rot_k, ...). ark_windows.json is in the order of lists/ark_sq.txt, the order of the ark_eval rows."""
    p = os.path.join(FC, "ark_windows.json")
    if not os.path.exists(p):
        return None
    z = json.load(open(p))
    rows = json.load(open(os.path.join(D, "ark_eval.json")))["rows"]["sq"]
    if len(z) != len(rows):
        return None
    out = {}
    for m, r in zip(z, rows):
        if m["scene"] == r["scene"] and abs(m["level"] - r["level"]) < 1e-9 and abs(m["s_ach"] - r["s"]) < 1e-9:
            out[r["name"]] = m
    return out


def t_sqns(sets, res):
    print("\n## 7. ARKit square crop (sq) versus whole frame (ns) on the same windows")
    sq = {w["name"]: w for w in sets.get("ark_sq", [])}; ns = {w["name"]: w for w in sets.get("ark_ns", [])}
    names = [n for n in sq if n in ns and sq[n]["level"] > 0]
    if len(names) < 50:
        return
    res["sqns"] = {}
    meta = load_ark_meta()
    a = np.array([sq[n]["med_fin"] for n in names]); b = np.array([ns[n]["med_fin"] for n in names])
    ok = ~np.isnan(a) & ~np.isnan(b) & (b > 0.05)
    for lv in [0.04, 0.08, 0.16]:
        sel = np.array([abs(sq[n]["level"] - lv) < 1e-9 for n in names]) & ok
        if sel.sum() >= 10:
            print("  s=%g n=%d: median fit sq %.2f px, ns %.2f px, ratio sq/ns (median of window ratios) %.2f; poor_fit sq %.0f%% ns %.0f%%" % (
                lv, sel.sum(), np.median(a[sel]), np.median(b[sel]), np.median(a[sel] / b[sel]),
                100 * np.mean([sq[n]["poor"] for n, s_ in zip(names, sel) if s_]), 100 * np.mean([ns[n]["poor"] for n, s_ in zip(names, sel) if s_])))
    if meta:
        off = []
        for n in names:
            m = meta.get(n)
            if m is None:
                off.append(float("nan")); continue
            x0, y0, x1, y1 = m["crop"]
            W, H = (480, 640) if m["rot_k"] in (1, 3) else (640, 480)
            off.append(math.hypot((x0 + x1) / 2 - W / 2, (y0 + y1) / 2 - H / 2))
        off = np.array(off)
        sel0 = ok & ~np.isnan(off) & np.array([sq[n]["level"] >= 0.04 for n in names])
        for lo, hi in [(0, 20), (20, 50), (50, 90)]:
            s2 = sel0 & (off >= lo) & (off < hi)
            if s2.sum() >= 10:
                print("  crop centre %d-%d px from the image centre (s >= 0.04): n=%d, sq/ns residual ratio %.2f, poor_fit sq %.0f%% ns %.0f%%" % (
                    lo, hi, s2.sum(), np.median(a[s2] / b[s2]), 100 * np.mean([sq[n]["poor"] for n, s_ in zip(names, s2) if s_]), 100 * np.mean([ns[n]["poor"] for n, s_ in zip(names, s2) if s_])))
                res["sqns"][f"{lo}-{hi}"] = dict(n=int(s2.sum()), ratio=float(np.median(a[s2] / b[s2])))


def t_g2c(res):
    print("\n## 8. G2.c ETH3D kf5: per frame")
    try:
        fc = load_fc("g2c")
    except FileNotFoundError:
        return
    rows = []
    for key, f in sorted(fc.items()):
        info = np.array(f["info"], float).reshape(-1, 4)
        for k in range(len(info)):
            rows.append(dict(scene=key.split("__")[-1], k=k + 1, rot_deg=f["rot_deg"][k], s_model=f["tnorm"][k] / f["depth_med"], fit=info[k, 2], rotm=info[k, 1], ev=info[k, 3],
                             F=(f["cls"][k][1] if f.get("cls") else float("nan"))))
    n = len(rows)
    nanf = [r for r in rows if np.isnan(r["fit"])]
    fin = [r for r in rows if not np.isnan(r["fit"])]
    print("  frames (vs frame 0) %d; no correspondences (NaN residual) %d (%.0f%%); finite %d" % (n, len(nanf), pct(len(nanf), n), len(fin)))
    bins = [(0, 15), (15, 30), (30, 60), (60, 120), (120, 181)]
    out = []
    for lo, hi in bins:
        a = [r for r in rows if lo <= r["rot_deg"] < hi]
        if not a:
            continue
        fa = [r["fit"] for r in a if not np.isnan(r["fit"])]
        sm = np.median([r["s_model"] for r in a])
        out.append(dict(lo=lo, hi=hi, n=len(a), nan=sum(np.isnan(r["fit"]) for r in a), fit_median=nanmed(fa), ok15=sum(1 for v in fa if v <= FIT_MAX), s_model=float(sm)))
        print("  model rotation %3d-%3d deg: frames %3d, no correspondences %3d, finite %3d, residual <= 1.5 px in %3d, median finite residual %.1f px, median model baseline/depth %.2f" % (
            lo, hi, len(a), out[-1]["nan"], len(fa), out[-1]["ok15"], out[-1]["fit_median"], sm))
    res["g2c"] = dict(n_frames=n, n_nan=len(nanf), by_rotation=out, frames=[{k: (float(v) if isinstance(v, (int, float, np.floating)) else v) for k, v in r.items()} for r in rows])
    seqs = {}
    for r in rows:
        seqs.setdefault(r["scene"], []).append(r)
    ncl = 0
    for sc, rs in seqs.items():
        e = np.array([r["fit"] for r in rs])
        ok_fin = nanmed(e) <= FIT_MAX
        print("  %-14s frames %2d NaN %2d finite median %.1f px; model rotation per frame %s" % (sc, len(rs), int(np.isnan(e).sum()), nanmed(e), [int(round(r["rot_deg"])) for r in rs]))


def t_matched(sets, res):
    print("\n## 9. Matched s: passing windows with evidence versus genuine abstentions at the same s level (median over windows)")
    res["matched"] = {}
    for name in ("ark_sq", "ark_ns", "co3d", "v2flat"):
        rows = sets.get(name)
        if not rows:
            continue
        for lv in (0.04, 0.08, 0.16, 0.32):
            a = [w for w in rows if abs(w["level"] - lv) < 1e-9 and w["any_ev"] and w["gate"]]
            b = [w for w in rows if abs(w["level"] - lv) < 1e-9 and w["genuine"]]
            if len(a) < 10 or len(b) < 10:
                continue
            def stat(ws):
                F = [nanmed(w["cls"][:, 1]) for w in ws]
                pe = [nanmed(np.array(w["fc_row"]["pose_err"], float).reshape(-1, 3)[:, 1]) for w in ws] if ws[0]["fc_row"].get("pose_err") else [float("nan")]
                te = [nanmed(np.array(w["fc_row"]["pose_err"], float).reshape(-1, 3)[:, 2]) for w in ws] if ws[0]["fc_row"].get("pose_err") else [float("nan")]
                rot = [nanmed(w["rot_deg"]) for w in ws]
                ncorr = [w["fc_row"]["hyp"][7] / 2.0 / w["nf"] for w in ws]
                return dict(n=len(ws), F=nanmed(F), pose_rot=nanmed(pe), pose_t=nanmed(te), model_rot_deg=nanmed(rot), ncorr=nanmed(ncorr), fit=nanmed([w["med_fin"] for w in ws]))
            sa, sb = stat(a), stat(b)
            print("%-7s s=%-5g pass n=%4d F-inlier %.2f cam-rot-err %.2f deg trans-dir-err %.1f deg model-rot %.1f deg corr/frame %.0f fit %.2f | abstain n=%4d F %.2f cam-rot-err %.2f deg trans-dir %.1f deg model-rot %.1f deg corr/frame %.0f fit %.2f" % (
                name, lv, sa["n"], sa["F"], sa["pose_rot"], sa["pose_t"], sa["model_rot_deg"], sa["ncorr"], sa["fit"], sb["n"], sb["F"], sb["pose_rot"], sb["pose_t"], sb["model_rot_deg"], sb["ncorr"], sb["fit"]))
            res["matched"][f"{name}_{lv}"] = dict(passing=sa, abstain=sb)


def t_perframe(sets, res):
    print("\n## 10. Per-frame regression  log10(fit_k) = a + b log10(s_model_k) + c log10(rot_deg_k + 1), frames with finite fit, s_model > 0.01")
    res["perframe"] = {}
    for name, rows in sets.items():
        X, Y, G = [], [], []
        for w in rows:
            if w["level"] <= 0 or w["s_model"] is None or w["rot_deg"] is None or w["nf"] != 3:
                continue
            for k in range(3):
                e = w["errs"][k]
                if not (e > 0) or math.isnan(e) or w["s_model"][k] < 0.01:
                    continue
                X.append([1.0, math.log10(w["s_model"][k]), math.log10(w["rot_deg"][k] + 1.0)]); Y.append(math.log10(e)); G.append(w["group"])
        if len(Y) < 200:
            continue
        X = np.array(X); Y = np.array(Y); G = np.array(G)
        beta = np.linalg.lstsq(X, Y, rcond=None)[0]
        ug = sorted(set(G.tolist())); idx = {u: np.nonzero(G == u)[0] for u in ug}; rng = np.random.default_rng(0); bs = []
        for _ in range(300):
            ii = np.concatenate([idx[ug[i]] for i in rng.integers(0, len(ug), len(ug))])
            bs.append(np.linalg.lstsq(X[ii], Y[ii], rcond=None)[0])
        bs = np.array(bs)
        r2 = 1 - np.var(Y - X @ beta) / np.var(Y)
        print("%-8s frames %5d: slope on model baseline/depth %.2f [%.2f, %.2f], slope on model rotation %.2f [%.2f, %.2f], R2 %.2f" % (
            name, len(Y), beta[1], *np.percentile(bs[:, 1], [2.5, 97.5]), beta[2], *np.percentile(bs[:, 2], [2.5, 97.5]), r2))
        res["perframe"][name] = dict(n=len(Y), b_s=float(beta[1]), b_rot=float(beta[2]), ci_s=np.percentile(bs[:, 1], [2.5, 97.5]).tolist(), ci_rot=np.percentile(bs[:, 2], [2.5, 97.5]).tolist(), r2=float(r2))


def t_relief(sets, res):
    print("\n## 11. Does the residual follow the amount of relief in the scene? Spearman correlation of log fit with the predicted relief (room relief for ARKit), by s level")
    res["relief"] = {}
    def rank(x):
        o = np.argsort(np.argsort(x)); return o.astype(float)
    for name in ("ark_sq", "ark_ns", "co3d", "v2flat", "v2ctrl", "ntex_rn"):
        rows = sets.get(name)
        if not rows:
            continue
        out = []
        for lv in (0.04, 0.08, 0.16, 0.32):
            ws = [w for w in rows if abs(w["level"] - lv) < 1e-9 and not math.isnan(w["med_fin"]) and w["med_fin"] > 0 and w.get("rel") and w["rel"] > 0]
            if len(ws) < 30:
                continue
            x = np.log10([w["rel"] for w in ws]); y = np.log10([w["med_fin"] for w in ws])
            rho = float(np.corrcoef(rank(x), rank(y))[0, 1])
            out.append((lv, len(ws), rho))
        if out:
            print("%-8s " % name + "  ".join("s=%g n=%d rho=%.2f" % o for o in out))
        res["relief"][name] = out


def t_sources(sets, res):
    print("\n## 12. By source family (s >= 0.16): abstention and residual")
    res["sources"] = {}
    for name in ("v2flat", "v2ctrl", "co3d", "ntex_rn"):
        rows = sets.get(name) or []
        fams = sorted({w["fam"] for w in rows})
        for fam in fams:
            ws = [w for w in rows if w["fam"] == fam and w["level"] >= 0.16]
            if len(ws) < 15:
                continue
            fit = [w["med_fin"] for w in ws if not math.isnan(w["med_fin"])]
            ratio = [nanmed(w["errs"] / np.where(w["rotm"] > 0.8, w["rotm"], np.nan)) for w in ws]
            F = [nanmed(w["cls"][:, 1]) for w in ws]
            print("%-7s %-14s n=%3d poor %4.0f%% (genuine %4.0f%%, NaN %4.0f%%) fit median %.2f px, fit/rot %.2f, F-inlier median %.2f" % (
                name, fam, len(ws), pct(sum(w["poor"] for w in ws), len(ws)), pct(sum(w["genuine"] for w in ws), len(ws)), pct(sum(w["nan_driven"] for w in ws), len(ws)),
                nanmed(fit), nanmed(ratio), nanmed(F)))
            res["sources"][f"{name}/{fam}"] = dict(n=len(ws), poor=pct(sum(w["poor"] for w in ws), len(ws)), genuine=pct(sum(w["genuine"] for w in ws), len(ws)), fit=nanmed(fit))


def t_extra(sets, res):
    print("\n## 13a. Would per-region gains rescue the abstentions? Cost of the 3x3 region-gain fit over the cost of the single-gain free fit (genuine abstentions)")
    res["extra"] = {}
    for name in ("ark_sq", "ark_ns", "co3d", "v2flat"):
        gen = [w for w in sets.get(name, []) if w["genuine"] and w["level"] > 0 and w["fc_row"].get("regions_cost") and w["fc_row"]["hyp"][0] > 0]
        if len(gen) < 10:
            continue
        r = np.array([w["fc_row"]["regions_cost"] / 2.0 / w["fc_row"]["hyp"][0] for w in gen], float)
        print("%-7s n=%3d: ratio percentiles q10 %.2f q25 %.2f median %.2f q75 %.2f; share below 0.9: %.0f%%, below 0.8: %.0f%%, below 0.7: %.0f%%" % (
            name, len(gen), *np.percentile(r, [10, 25, 50, 75]), 100 * np.mean(r < 0.9), 100 * np.mean(r < 0.8), 100 * np.mean(r < 0.7)))
        res["extra"][f"region_{name}"] = dict(n=len(gen), q=np.percentile(r, [10, 25, 50, 75]).tolist(), below_0_8=float(np.mean(r < 0.8)), below_0_7=float(np.mean(r < 0.7)))
    print("\n## 13b. fit / rotation-only misfit (share of the parallax flow the family leaves unexplained), per window, matched s")
    for name in ("ark_sq", "ark_ns", "co3d", "v2flat"):
        rows = sets.get(name, [])
        for lv in (0.08, 0.16, 0.32):
            a = [w for w in rows if abs(w["level"] - lv) < 1e-9 and w["any_ev"] and w["gate"]]
            b = [w for w in rows if abs(w["level"] - lv) < 1e-9 and w["genuine"]]
            if len(a) < 10 or len(b) < 10:
                continue
            ra = [nanmed(w["errs"] / np.where(w["rotm"] > 0.8, w["rotm"], np.nan)) for w in a]; rb = [nanmed(w["errs"] / np.where(w["rotm"] > 0.8, w["rotm"], np.nan)) for w in b]
            print("%-7s s=%-5g passing n=%4d median %.2f (q25 %.2f, q75 %.2f) | abstain n=%4d median %.2f (q25 %.2f, q75 %.2f)" % (
                name, lv, len(a), nanmed(ra), np.nanpercentile(ra, 25), np.nanpercentile(ra, 75), len(b), nanmed(rb), np.nanpercentile(rb, 25), np.nanpercentile(rb, 75)))
    print("\n## 13c. Does the residual track epipolar inconsistency? Spearman correlation of log fit with the F-inlier ratio inside an s level")
    def rank(x):
        return np.argsort(np.argsort(x)).astype(float)
    for name in ("ark_sq", "ark_ns", "co3d", "v2flat", "ntex_rn"):
        rows = sets.get(name, []); out = []
        for lv in (0.04, 0.08, 0.16, 0.32):
            ws = [w for w in rows if abs(w["level"] - lv) < 1e-9 and not math.isnan(w["med_fin"]) and w["med_fin"] > 0 and not math.isnan(nanmed(w["cls"][:, 1]))]
            if len(ws) < 30:
                continue
            x = np.array([nanmed(w["cls"][:, 1]) for w in ws]); y = np.log10([w["med_fin"] for w in ws])
            out.append((lv, len(ws), float(np.corrcoef(rank(x), rank(y))[0, 1])))
        if out:
            print("%-7s " % name + "  ".join("s=%g n=%d rho=%.2f" % o for o in out))
            res["extra"][f"F_rho_{name}"] = out


def t_flow(sets, res):
    print("\n## 14. Residual against total displacement: flow proxy_k = f * model rotation (rad) + rotation-only misfit_k (px); log-log slope and R2 (frames with finite fit, 4-frame windows, s >= 0.04)")
    res["flow"] = {}
    for name, rows in sets.items():
        X, Y, G, R = [], [], [], []
        for w in rows:
            if w["level"] < 0.04 or w["rot_deg"] is None or w["nf"] != 3 or not w["fc_row"].get("focal"):
                continue
            for k in range(3):
                e = w["errs"][k]
                if not (e > 0) or math.isnan(e):
                    continue
                flow = w["fc_row"]["focal"] * math.radians(w["rot_deg"][k]) + w["rotm"][k]
                if flow < 1.0:
                    continue
                X.append(math.log10(flow)); Y.append(math.log10(e)); G.append(w["group"]); R.append(e / flow)
        if len(Y) < 200:
            continue
        X = np.array(X); Y = np.array(Y); G = np.array(G)
        A = np.c_[np.ones(len(X)), X]
        beta = np.linalg.lstsq(A, Y, rcond=None)[0]
        r2 = 1 - np.var(Y - A @ beta) / np.var(Y)
        ug = sorted(set(G.tolist())); idx = {u: np.nonzero(G == u)[0] for u in ug}; rng = np.random.default_rng(0); bs = []
        for _ in range(300):
            ii = np.concatenate([idx[ug[i]] for i in rng.integers(0, len(ug), len(ug))])
            bs.append(np.linalg.lstsq(A[ii], Y[ii], rcond=None)[0][1])
        print("%-8s frames %5d: slope %.2f [%.2f, %.2f], R2 %.2f; residual / displacement: median %.2f%%, q25 %.2f%%, q75 %.2f%%" % (
            name, len(Y), beta[1], *np.percentile(bs, [2.5, 97.5]), r2, 100 * np.median(R), 100 * np.percentile(R, 25), 100 * np.percentile(R, 75)))
        res["flow"][name] = dict(n=len(Y), slope=float(beta[1]), r2=float(r2), ratio_median=float(np.median(R)))


def t_recs(sets, res):
    print("\n## 15. v2flat ETH3D / TUM recordings at s >= 0.16 (n >= 8 windows), sorted by abstention")
    rows = sets.get("v2flat", [])
    d = json.load(open(os.path.join(D, "v2flat.json")))
    rec_of = {seq_key(r["sd"]): r["rec"] for r in d["flat_rows"]}
    by = {}
    for w in rows:
        if w["level"] >= 0.16:
            by.setdefault(rec_of.get(w["key"], "?"), []).append(w)
    out = []
    for rec, ws in by.items():
        if len(ws) >= 8:
            out.append((pct(sum(w["poor"] for w in ws), len(ws)), rec, len(ws), pct(sum(w["genuine"] for w in ws), len(ws)), nanmed([w["med_fin"] for w in ws]), nanmed([nanmed(w["cls"][:, 1]) for w in ws])))
    for p_, rec, n, g, fit, F in sorted(out, reverse=True)[:14]:
        print("  %-26s n=%3d poor %4.0f%% (genuine %4.0f%%) fit median %.2f px F-inlier %.2f" % (rec, n, p_, g, fit, F))
    print("  ... and the best:")
    for p_, rec, n, g, fit, F in sorted(out)[:6]:
        print("  %-26s n=%3d poor %4.0f%% (genuine %4.0f%%) fit median %.2f px F-inlier %.2f" % (rec, n, p_, g, fit, F))


def t_table(sets, res):
    """Compact Turkish markdown table for ops/reports/A6_real_flat.md: per s, median fit residual (px) . genuine % / NaN-driven % of windows."""
    cols = [("ntex_rn", "TUM zemin"), ("v2flat", "yakın-düz"), ("co3d", "CO3D"), ("ark_sq", "ARKit kare"), ("ark_ns", "ARKit tüm")]
    print("\n## 16. Table (median fit residual px . % genuine abstention / % NaN-driven abstention)")
    print("| s | " + " | ".join(c[1] for c in cols) + " |")
    print("|---|" + "---|" * len(cols))
    for lv in LEVELS + ["s>0"]:
        cells = []
        for name, _ in cols:
            ws = [w for w in sets.get(name, []) if w["level"] > 0 and (lv == "s>0" or abs(w["level"] - lv) < 1e-9)]
            if len(ws) < 20:
                cells.append("–"); continue
            fit = nanmed([w["med_fin"] for w in ws])
            cells.append("%.2f · %.0f / %.0f" % (fit, pct(sum(w["genuine"] for w in ws), len(ws)), pct(sum(w["nan_driven"] for w in ws), len(ws))))
        print("| %s | %s |" % (lv, " | ".join(cells)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--what", default="all"); ap.add_argument("--json", default=None)
    a = ap.parse_args()
    sets = build_sets()
    print("sets:", {k: len(v) for k, v in sets.items()})
    res = {}
    todo = {"outcomes": t_outcomes, "scale": t_scale, "frames": t_frames, "hyp": t_hyp, "finl": t_finl, "pose": t_pose, "sqns": t_sqns,
            "matched": t_matched, "perframe": t_perframe, "relief": t_relief, "sources": t_sources, "extra": t_extra, "flow": t_flow, "recs": t_recs, "table": t_table}
    for k, f in todo.items():
        if a.what in ("all", k):
            f(sets, res)
    if a.what in ("all", "g2c"):
        t_g2c(res)
    if a.json:
        json.dump(res, open(a.json, "w"), indent=1, default=float)
        print("saved", a.json)


if __name__ == "__main__":
    main()
