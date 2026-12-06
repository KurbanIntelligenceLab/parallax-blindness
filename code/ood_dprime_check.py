"""Does the eval-side noise fix (denoise + fresh noise) keep the geometric evidence? (advisor 08:25)
Per OOD source (tum / eth, from meta src_scene) and s > 0, raw vs processed copy of the same sequences:
  dprime_auc   = sqrt(2) * Phi^-1(AUC) of off_plane, scene vs print (score.dprime_from_auc; saturates at AUC = 1,
                 where it only reflects n, so it cannot show a drop there)
  dprime_param = (mean_scene - mean_print) / pooled sd of logit(off_plane) (clip 1e-3): does not saturate
  detect       = P(scene off_plane > tau) and print_fp = P(print off_plane > tau), NaN = not detected
  nan rates per class.
rel_change = (proc - raw) / |raw| of dprime_param, with a paired bootstrap 95% CI over source sequences
(src_scene). Flag if any s drops by more than 10% (reported only since 21 Oct).
Decision (advisor 21 Oct): criterion (i) one-sided paired Wilcoxon on scene off_plane, processed < raw, pass if p >= 0.05;
(ii) scene detection at tau pooled over s > 0, relative drop <= 10 %; a per-s cell fails on its own only with n_scene >= 50.
Both per OOD source (tum, eth); all sources must pass."""
import argparse, json, os
import numpy as np
from score import auc, dprime_from_auc
from ood_scenes import ood_scene

lg = lambda v: np.log(np.clip(v, 1e-3, 1 - 1e-3) / (1 - np.clip(v, 1e-3, 1 - 1e-3)))


def dparam(sc, pr):
    sc, pr = lg(np.asarray(sc, float)), lg(np.asarray(pr, float))
    if len(sc) < 2 or len(pr) < 2:
        return None
    return float((sc.mean() - pr.mean()) / np.sqrt((sc.var(ddof=1) + pr.var(ddof=1)) / 2 + 1e-12))


def measures(items, idx, tau):
    sc = [x[idx] for x in items if x[0] == "scene" and x[idx] is not None]
    pr = [x[idx] for x in items if x[0] == "print" and x[idx] is not None]
    ns = sum(x[0] == "scene" for x in items); npr = sum(x[0] == "print" for x in items)
    return {"dprime_param": dparam(sc, pr),
            "dprime_auc": dprime_from_auc(auc(sc, pr), len(sc), len(pr)) if len(sc) > 1 and len(pr) > 1 else None,
            "auc": auc(sc, pr) if sc and pr else None,
            "detect": float(sum(v > tau for v in sc) / max(ns, 1)), "print_fp": float(sum(v > tau for v in pr) / max(npr, 1)),
            "median_scene": float(np.median(sc)) if sc else None, "median_print": float(np.median(pr)) if pr else None,
            "n_scene": ns, "n_print": npr, "nan_scene": ns - len(sc), "nan_print": npr - len(pr)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True); ap.add_argument("--proc", required=True)
    ap.add_argument("--raw_root", required=True); ap.add_argument("--proc_root", required=True)
    ap.add_argument("--key", default="off_plane"); ap.add_argument("--tau", type=float, default=0.1259)
    ap.add_argument("--n_boot", type=int, default=1000); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    load = lambda p: {json.loads(l)["seq_dir"]: json.loads(l) for l in open(p)}
    raw, proc = load(a.raw), load(a.proc)
    by = {}
    for sd, r in proc.items():
        rsd = sd.replace(a.proc_root, a.raw_root)
        if rsd not in raw:
            continue
        m = json.load(open(os.path.join(sd, "meta.json")))
        if m["s"] <= 0:
            continue
        src = m["src_scene"].split("-")[0]
        by.setdefault(src, {}).setdefault(m["s"], []).append((m["cls"], raw[rsd].get(a.key), r.get(a.key), m["src_scene"]))
    rep = {"key": a.key, "tau": a.tau}
    rng = np.random.default_rng(0)
    for src in sorted(by):
        out = []
        for s in sorted(by[src]):
            it = by[src][s]
            res = {"s": s, "raw": measures(it, 1, a.tau), "proc": measures(it, 2, a.tau)}
            r0, r1 = res["raw"]["dprime_param"], res["proc"]["dprime_param"]
            res["rel_change"] = (r1 - r0) / abs(r0) if r0 and r1 is not None else None
            groups = sorted({ood_scene(x[3]) for x in it}); gi = {g: [x for x in it if ood_scene(x[3]) == g] for g in groups}   # scene-level clusters
            bs = []
            for _ in range(a.n_boot):
                sub = [x for g in rng.choice(groups, len(groups)) for x in gi[g]]
                d0 = dparam([x[1] for x in sub if x[0] == "scene" and x[1] is not None], [x[1] for x in sub if x[0] == "print" and x[1] is not None])
                d1 = dparam([x[2] for x in sub if x[0] == "scene" and x[2] is not None], [x[2] for x in sub if x[0] == "print" and x[2] is not None])
                if d0 and d1 is not None:
                    bs.append((d1 - d0) / abs(d0))
            res["rel_change_ci"] = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))] if len(bs) > 20 else None
            res["n_groups"] = len(groups)
            out.append(res)
        ch = [r["rel_change"] for r in out if r["rel_change"] is not None]
        rep[src] = {"curve": out, "max_drop": float(min(ch + [0.0])), "flag_drop_gt_10pct": any(c < -0.10 for c in ch)}
        for r in out:
            print(f"{src} s={r['s']:<5} n={r['raw']['n_scene']}/{r['raw']['n_print']} groups={r['n_groups']} "
                  f"d'param {r['raw']['dprime_param']:.2f} -> {r['proc']['dprime_param']:.2f} rel {r['rel_change']:+.3f} CI {r['rel_change_ci']} | "
                  f"d'auc {r['raw']['dprime_auc']:.2f} -> {r['proc']['dprime_auc']:.2f} | detect {r['raw']['detect']:.3f} -> {r['proc']['detect']:.3f} "
                  f"fp {r['raw']['print_fp']:.3f} -> {r['proc']['print_fp']:.3f} | nan sc {r['raw']['nan_scene']}->{r['proc']['nan_scene']} pr {r['raw']['nan_print']}->{r['proc']['nan_print']}", flush=True)
        print(src, "max_drop", rep[src]["max_drop"], "flag", rep[src]["flag_drop_gt_10pct"], flush=True)
        # paired per-sequence view: does processing move the statistic itself? (NaN pairs skipped, NaN-status changes counted)
        from scipy.stats import spearmanr, wilcoxon
        allit = [x for s_ in by[src] for x in by[src][s_]]
        pv = {}
        for cls in ["scene", "print"]:
            P = [x for x in allit if x[0] == cls and x[1] is not None and x[2] is not None]
            r0 = np.array([x[1] for x in P]); r1 = np.array([x[2] for x in P]); d = r1 - r0
            pv[cls] = {"n": len(P), "median_raw": float(np.median(r0)), "median_proc": float(np.median(r1)),
                       "median_paired_diff": float(np.median(d)), "mean_paired_diff": float(d.mean()),
                       "wilcoxon_p": float(wilcoxon(r0, r1)[1]) if np.any(d) else 1.0, "spearman": float(spearmanr(r0, r1)[0]),
                       "tau_flip_up": float(np.mean((r0 <= a.tau) & (r1 > a.tau))), "tau_flip_down": float(np.mean((r0 > a.tau) & (r1 <= a.tau))),
                       "nan_status_changed": int(sum(1 for x in allit if x[0] == cls and ((x[1] is None) != (x[2] is None))))}
            print(src, cls, json.dumps(pv[cls]), flush=True)
        pv["scene_median_rel_change_per_s"] = {}
        for s_ in sorted(by[src]):
            P = [x for x in by[src][s_] if x[0] == "scene" and x[1] is not None and x[2] is not None]
            if P:
                m0, m1 = np.median([x[1] for x in P]), np.median([x[2] for x in P])
                pv["scene_median_rel_change_per_s"][str(s_)] = {"n": len(P), "raw": float(m0), "proc": float(m1), "rel": float(m1 / max(m0, 1e-9) - 1)}
        print(src, "scene median per s", json.dumps(pv["scene_median_rel_change_per_s"]), flush=True)
        rep[src]["paired"] = pv
        # evidence-preserved criterion (advisor, 21 Oct): (i) paired scene off_plane, one-sided Wilcoxon for processed < raw,
        # pass if p >= 0.05; (ii) scene detection at tau (NaN = not detected), relative drop <= 10 % pooled over s > 0;
        # per-s cells reported, and a cell can fail on its own only with n_scene >= 50.
        P = [x for x in allit if x[0] == "scene" and x[1] is not None and x[2] is not None]
        d = np.array([x[2] - x[1] for x in P])
        p_less = float(wilcoxon([x[2] for x in P], [x[1] for x in P], alternative="less")[1]) if np.any(d) else 1.0
        S = [x for x in allit if x[0] == "scene"]
        det0 = float(np.mean([x[1] is not None and x[1] > a.tau for x in S])); det1 = float(np.mean([x[2] is not None and x[2] > a.tau for x in S]))
        cells = [{"s": r["s"], "n_scene": r["raw"]["n_scene"], "detect_raw": r["raw"]["detect"], "detect_proc": r["proc"]["detect"],
                  "rel": (r["proc"]["detect"] - r["raw"]["detect"]) / r["raw"]["detect"] if r["raw"]["detect"] > 0 else None} for r in out]
        cell_fail = [c for c in cells if c["n_scene"] >= 50 and c["rel"] is not None and c["rel"] < -0.10]
        rel_pooled = (det1 - det0) / det0 if det0 > 0 else None
        crit = {"i_wilcoxon_p_proc_less": p_less, "i_pass": p_less >= 0.05, "n_scene_paired": len(P),
                "ii_detect_pooled_raw": det0, "ii_detect_pooled_proc": det1, "ii_rel_pooled": rel_pooled,
                "ii_cells": cells, "ii_cells_failing_n50": [c["s"] for c in cell_fail],
                "ii_pass": rel_pooled is not None and rel_pooled >= -0.10 and not cell_fail}
        crit["pass"] = bool(crit["i_pass"] and crit["ii_pass"])
        rep[src]["criterion"] = crit
        print(src, "CRITERION", json.dumps({k: v for k, v in crit.items() if k != "ii_cells"}), flush=True)
    rep["pass_all_sources"] = all(rep[k]["criterion"]["pass"] for k in by)
    print("EVIDENCE PRESERVED (all sources):", rep["pass_all_sources"], flush=True)
    json.dump(rep, open(a.out, "w"), indent=1)
