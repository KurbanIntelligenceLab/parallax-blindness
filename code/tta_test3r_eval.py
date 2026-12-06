"""Evaluation of the Test3R baseline (tta_test3r_infer.py rows) against base DUSt3R and RBA-select, on the tta_test3r_sample.py windows.

Conditions per window: base / zp / t3r with the harness GA ('_cos'), base / t3r with Test3R's GA schedule ('_lin'), all from one A100 job;
'saved' = Table 3's base DUSt3R q (harness report, the run RBA-select was computed on) and 'rba' = RBA-select (frozen rule, rigor_tables
.flat_final on the saved decision-free fields; q = 0 where it flattens, else the saved q). No rule or threshold of RBA-select is changed.
Measures (Table 3 definitions, rigor_tables.test_metrics): 3D = q > 0.5. Prints read as 3D (%) per set and s, pooled s in {0.04, 0.08,
0.16}; scene cost (pp) = P(3D) of the condition's own base minus the condition's P(3D) on scenes with GT relief >= 0.02, per s, pooled
and worst s (t3r, zp vs base; *_lin vs base_lin; rba vs saved); rotation-only scenes (s = 0, GT relief >= 0.02): P(3D), share whose
3D call changed vs the base, share flattened. 95 % CIs: paired cluster bootstrap over physical scenes (ood_scenes, 2,000 draws, seed 0,
rigor_tables.Boot). Self-consistency: tri_rel, tri_l1, ga_loss per window (base vs t3r, zp): medians, share of windows where t3r is
lower, mean log ratio t3r / base with CI. Also: agreement of the A100 base with the saved base (3D call, |dq|).
Usage: tta_test3r_eval.py --sample sample.json --rows DIR --table test_dust3r.npz --report report_v3_dust3r.json --out DIR"""
import argparse, glob, json, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rigor_tables import load_table, flat_final, Boot

LEVELS = (0.04, 0.08, 0.16)
SETS = (("oodtum", "TUM"), ("oodeth", "ETH3D"))
CONDS = ("base_cos", "zp_cos", "t3r_cos", "base_lin", "t3r_lin")
REF = {"zp_cos": "base_cos", "t3r_cos": "base_cos", "t3r_lin": "base_lin", "rba": "saved"}


def load(a):
    S = json.load(open(a.sample))["windows"]
    T = load_table(a.table, a.report)
    flat = flat_final(T)
    rows = {}
    for f in glob.glob(os.path.join(a.rows, "*.json")):
        r = json.load(open(f)); rows[r["seq_dir"]] = r
    W = {k: [] for k in ("set", "s", "cls", "rel", "scene", "item", "saved", "rba", "flat", "q_n1a100", "maxrel_n1a100", "q_h100")}
    W.update({c: [] for c in CONDS}); W.update({f"{m}_{c}": [] for c in ("base_cos", "zp_cos", "t3r_cos") for m in ("tri_rel", "tri_l1", "ga_loss")})
    W["prompt_abs_mean"] = []; W["t_window"] = []; W["t_adapt"] = []; W["mem"] = []
    missing = 0
    for w in S:
        r = rows.get(w["seq_dir"])
        if r is None or any(c not in r["cond"] for c in CONDS):
            missing += 1; continue
        i = w["row"]
        assert str(T["seq_dir"][i]) == w["seq_dir"]
        for k in ("set", "s", "cls", "rel", "scene", "item"):
            W[k].append(w[k])
        W["saved"].append(float(T["q"][i])); W["flat"].append(bool(flat[i])); W["rba"].append(0.0 if flat[i] else float(T["q"][i]))
        for c in CONDS:
            W[c].append(r["cond"][c]["q"])
        for c in ("base_cos", "zp_cos", "t3r_cos"):
            for m in ("tri_rel", "tri_l1", "ga_loss"):
                W[f"{m}_{c}"].append(r["cond"][c][m])
        W["q_n1a100"].append(r.get("q_n1a100", np.nan)); W["maxrel_n1a100"].append(r.get("maxrel_n1a100", np.nan)); W["q_h100"].append(r.get("q_h100", np.nan))
        W["prompt_abs_mean"].append(r["cond"]["t3r_cos"].get("prompt_abs_mean", np.nan)); W["t_window"].append(r["t_window_s"])
        W["t_adapt"].append(r["cond"]["t3r_cos"]["t_adapt"]); W["mem"].append(r["cond"]["t3r_cos"].get("ttt_peak_mem_gb", np.nan))
    W = {k: np.array(v) for k, v in W.items()}
    return W, missing, len(S)


def ci_mean(boot, m, x):
    d = boot.diff(m, x.astype(float), np.zeros(len(x)))
    return {"mean": d["diff"], "lo": d["lo"], "hi": d["hi"], "n": d["n"], "n_clusters": d["n_clusters"]}


def evaluate(W):
    out = {"n_windows": int(len(W["s"]))}
    W0 = W
    for st, nm in SETS:
        W = {k: v[W0["set"] == st] for k, v in W0.items()}                  # per set, as rigor_tables.sec_permodel
        ms = np.ones(len(W["s"]), bool)
        boot = Boot(list(W["scene"]))
        pr, sc = ms & (W["cls"] == "print"), ms & (W["cls"] == "scene") & (W["rel"] >= 0.02)
        hi = np.isin(np.round(W["s"], 4), LEVELS)
        R = {"prints": {}, "scenes": {}, "rot": {}, "selfcons": {}, "agree": {}}
        for lab, ml in [(f"s={s}", np.isclose(W["s"], s)) for s in LEVELS] + [("pooled", hi)]:
            p = {}
            for c in CONDS + ("saved", "rba"):
                p[c] = ci_mean(boot, pr & ml, W[c] > 0.5)
            for c, ref in REF.items():
                p[f"d_{c}"] = boot.diff(pr & ml, W[c] > 0.5, W[ref] > 0.5)
            p["median_q"] = {c: float(np.median(W[c][pr & ml])) for c in CONDS + ("saved",)}
            p["share_q_changed_0.1_t3r"] = float(np.mean(np.abs(W["t3r_cos"] - W["base_cos"])[pr & ml] > 0.1))
            p["flips_t3r"] = {"3D->flat": int(((W["base_cos"] > 0.5) & (W["t3r_cos"] <= 0.5))[pr & ml].sum()),
                              "flat->3D": int(((W["base_cos"] <= 0.5) & (W["t3r_cos"] > 0.5))[pr & ml].sum())}
            R["prints"][lab] = p
            q = {}
            for c in CONDS + ("saved", "rba"):
                q[c] = ci_mean(boot, sc & ml, W[c] > 0.5)
            for c, ref in REF.items():
                d = boot.diff(sc & ml, W[ref] > 0.5, W[c] > 0.5)                     # cost = base - condition (positive = scenes lost)
                q[f"cost_{c}"] = d
            q["flips_t3r"] = {"3D->flat": int(((W["base_cos"] > 0.5) & (W["t3r_cos"] <= 0.5))[sc & ml].sum()),
                              "flat->3D": int(((W["base_cos"] <= 0.5) & (W["t3r_cos"] > 0.5))[sc & ml].sum())}
            q["median_q"] = {c: float(np.median(W[c][sc & ml])) for c in CONDS + ("saved",)}
            R["scenes"][lab] = q
        for c in REF:
            R["scenes"][f"worst_cost_{c}"] = max(R["scenes"][f"s={s}"][f"cost_{c}"]["diff"] for s in LEVELS)
        ro = ms & (W["cls"] == "scene") & (W["s"] == 0) & (W["rel"] >= 0.02)
        rt = {c: ci_mean(boot, ro, W[c] > 0.5) for c in CONDS + ("saved", "rba")}
        for c, ref in REF.items():
            rt[f"changed_{c}"] = ci_mean(boot, ro, (W[c] > 0.5) != (W[ref] > 0.5))
            rt[f"flattened_{c}"] = ci_mean(boot, ro, (W[ref] > 0.5) & (W[c] <= 0.5))
        rt["rba_flat_share"] = ci_mean(boot, ro, W["flat"])
        R["rot"] = rt
        for grp, mg in (("prints s>=0.04", pr & hi), ("scenes s>=0.04", sc & hi), ("rotation scenes", ro), ("all", ms)):
            g = {}
            for m in ("tri_rel", "tri_l1", "ga_loss"):
                b, t, z = W[f"{m}_base_cos"], W[f"{m}_t3r_cos"], W[f"{m}_zp_cos"]
                lr = np.log(np.maximum(t, 1e-12) / np.maximum(b, 1e-12)); lz = np.log(np.maximum(z, 1e-12) / np.maximum(b, 1e-12))
                g[m] = {"median_base": float(np.median(b[mg])), "median_zp": float(np.median(z[mg])), "median_t3r": float(np.median(t[mg])),
                        "share_t3r_lower": float(np.mean(t[mg] < b[mg])), "mean_log_ratio_t3r": ci_mean(boot, mg, lr),
                        "mean_log_ratio_zp": ci_mean(boot, mg, lz), "median_ratio_t3r": float(np.median(np.exp(lr[mg])))}
            R["selfcons"][grp] = g
        ag = ms & np.isfinite(W["saved"])
        R["agree"] = {"n": int(ag.sum()), "same_3D_call_A100_vs_saved": float(np.mean((W["base_cos"] > 0.5)[ag] == (W["saved"] > 0.5)[ag])),
                      "median_abs_dq": float(np.median(np.abs(W["base_cos"] - W["saved"])[ag])),
                      "n_n1a100": int(np.isfinite(W["q_n1a100"][ms]).sum()),
                      "max_abs_dq_n1a100": float(np.nanmax(np.abs(W["base_cos"] - W["q_n1a100"])[ms])) if np.isfinite(W["q_n1a100"][ms]).any() else None,
                      "max_abs_dq_h100_rows": float(np.nanmax(np.abs(W["saved"] - W["q_h100"])[ms])) if np.isfinite(W["q_h100"][ms]).any() else None}
        R["n"] = {"prints": {f"s={s}": int((pr & np.isclose(W["s"], s)).sum()) for s in LEVELS},
                  "scenes": {f"s={s}": int((sc & np.isclose(W["s"], s)).sum()) for s in LEVELS}, "rot": int(ro.sum()),
                  "physical_scenes": int(len(set(W["scene"][ms])))}
        out[nm] = R
    W = W0
    out["runtime"] = {"t_window_median_s": float(np.median(W["t_window"])), "t_adapt_median_s": float(np.median(W["t_adapt"])),
                      "ttt_peak_mem_gb_max": float(np.nanmax(W["mem"])), "prompt_abs_mean_median": float(np.nanmedian(W["prompt_abs_mean"]))}
    return out


def pct(d, k="mean"):
    return f"{100 * d[k]:.0f}"


def table_md(E):
    L = []
    L.append("| set | s | n prints | base | Test3R | zero prompt | base (lin) | Test3R (lin) | saved base | RBA-select | Test3R - base [CI] (pp) |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for _, nm in SETS:
        for lab in [f"s={s}" for s in LEVELS] + ["pooled"]:
            p = E[nm]["prints"][lab]; d = p["d_t3r_cos"]
            L.append(f"| {nm} | {lab} | {p['base_cos']['n']} | " + " | ".join(pct(p[c]) for c in CONDS[:1] + ("t3r_cos", "zp_cos", "base_lin", "t3r_lin", "saved", "rba"))
                     + f" | {100 * d['diff']:+.1f} [{100 * d['lo']:+.1f}, {100 * d['hi']:+.1f}] |")
    L.append("")
    L.append("| set | s | n scenes | P(3D) base | Test3R | RBA-select (saved base) | cost Test3R [CI] (pp) | cost zero prompt | cost Test3R (lin) | cost RBA-select [CI] |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    for _, nm in SETS:
        for lab in [f"s={s}" for s in LEVELS] + ["pooled"]:
            q = E[nm]["scenes"][lab]; c1, c2 = q["cost_t3r_cos"], q["cost_rba"]
            L.append(f"| {nm} | {lab} | {q['base_cos']['n']} | {pct(q['base_cos'])} | {pct(q['t3r_cos'])} | {pct(q['rba'])} ({pct(q['saved'])}) | "
                     f"{100 * c1['diff']:+.1f} [{100 * c1['lo']:+.1f}, {100 * c1['hi']:+.1f}] | {100 * q['cost_zp_cos']['diff']:+.1f} | "
                     f"{100 * q['cost_t3r_lin']['diff']:+.1f} | {100 * c2['diff']:+.1f} [{100 * c2['lo']:+.1f}, {100 * c2['hi']:+.1f}] |")
    L.append("")
    L.append("| set | n rot. scenes | P(3D) base | Test3R | changed by Test3R [CI] | flattened by Test3R | RBA-select flattened [CI] |")
    L.append("|---|---|---|---|---|---|---|")
    for _, nm in SETS:
        r = E[nm]["rot"]
        L.append(f"| {nm} | {r['base_cos']['n']} | {pct(r['base_cos'])} | {pct(r['t3r_cos'])} | {100 * r['changed_t3r_cos']['mean']:.1f} "
                 f"[{100 * r['changed_t3r_cos']['lo']:.1f}, {100 * r['changed_t3r_cos']['hi']:.1f}] | {100 * r['flattened_t3r_cos']['mean']:.1f} | "
                 f"{100 * r['rba_flat_share']['mean']:.1f} [{100 * r['rba_flat_share']['lo']:.1f}, {100 * r['rba_flat_share']['hi']:.1f}] |")
    L.append("")
    L.append("| set | windows | measure | median base | median zero prompt | median Test3R | Test3R lower (%) | mean log(Test3R / base) [CI] |")
    L.append("|---|---|---|---|---|---|---|---|")
    for _, nm in SETS:
        for grp, g in E[nm]["selfcons"].items():
            for m, v in g.items():
                lr = v["mean_log_ratio_t3r"]
                L.append(f"| {nm} | {grp} | {m} | {v['median_base']:.4g} | {v['median_zp']:.4g} | {v['median_t3r']:.4g} | {100 * v['share_t3r_lower']:.0f} | "
                         f"{lr['mean']:+.3f} [{lr['lo']:+.3f}, {lr['hi']:+.3f}] |")
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", required=True); ap.add_argument("--rows", required=True); ap.add_argument("--table", required=True)
    ap.add_argument("--report", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    W, missing, n_s = load(a)
    print(f"[tta_eval] windows with all conditions: {len(W['s'])} of {n_s} (missing {missing})")
    E = evaluate(W); E["missing"] = missing; E["n_sample"] = n_s
    os.makedirs(a.out, exist_ok=True)
    json.dump(E, open(os.path.join(a.out, "tta_test3r_eval.json"), "w"), indent=1, default=float)
    md = table_md(E)
    open(os.path.join(a.out, "tta_test3r_tables.md"), "w").write(md + "\n")
    print(md)
    for _, nm in SETS:
        print(nm, "agree", E[nm]["agree"], "n", E[nm]["n"])
    print("runtime", E["runtime"])


if __name__ == "__main__":
    main()
