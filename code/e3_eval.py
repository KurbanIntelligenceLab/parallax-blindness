"""E3 evaluation: the final pipeline (frozen RBA-select rule + K2 fit check ">= min(2, nf) usable frames", c = 0; f9_fitcheck.gate_f9 and
rigor_tables.flat_final, no constant changed) applied to 2-, 4- and 8-frame windows of the same OOD v2 test subset (processed copy).
Robustness analysis, NO re-selection: tau = 5000 stays. Test read, no selection.

Inputs: the tables of e3_window.py extract: nf4 (stored 4-frame fields: rba_sel4_raw + stored base outputs), nf4r (4-frame RBA re-run on
the stored base outputs in the E3 shard layout: only the RAFT point subsample differs; noise floor of decision changes), nf2, nf8,
rot4 / rot2 / rot8 (rotation control). q of a kept window = the relief ratio of that window's own base output (harness formula); a
flattened window has q = 0; P(3D) = share with q > 0.5; scenes count only with GT relief >= 0.02 (4-frame report value, the same
scenes for every nf). Paired scene-cluster bootstrap (ood_scenes clusters, 2000 draws, seed 0) as in F9 / H1.

Usage: e3_eval.py --tables DIR --subset subset.json --out e3.json [--rigor test_vggt.npz] [--nf8_index DIR]"""
import argparse, glob, json, os, sys
import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ood_scenes import ood_scene
from rigor_tables import flat_final, gate_of, rmax_of, TAU, LAM_MAX
from f9_fitcheck import gate_f9
from hybrid_eval import paired, evaluate, masks

SETS = ("oodtum", "oodeth")
OUTC = ("open", "poor_fit", "no_evidence")


def load(path, rel_of=None):
    Z = dict(np.load(path, allow_pickle=False))
    n = len(Z["sd"])
    K = int(np.max(Z["n_frames"])) - 1
    assert (Z["n_frames"] == K + 1).all(), f"{path}: mixed frame counts {np.unique(Z['n_frames'])}"
    T = dict(n=n, K=K, info=Z["info"][:, :K], focal=Z["focal"], cam_rot=Z["cam_rot"][:, :K], hyp=Z["hyp"], regions=Z["regions"], q=Z["q"].astype(float),
             rel_out=Z["rel"], s=Z["s"].astype(float), cls=Z["cls"], set=Z["set"], pid=Z["pid"], item=Z["item"], sd=Z["sd"],
             rt=Z["rba_runtime"], mrt=Z["model_runtime"], gate_saved=Z["gate"])
    if "deg" in Z and Z["deg"].dtype.kind in "iuf":
        T["deg"] = Z["deg"]
    T["lr0"], T["lrm"] = T["hyp"][:, 5], T["hyp"][:, 6]
    T["npts"] = T["hyp"][:, 7] / 2                                           # rba_hyp[7] = residual count = 2 x points over all frames
    T["key"] = np.array([f"{p}|{c}" for p, c in zip(T["pid"], T["cls"])])
    T["scene"] = np.array([ood_scene(it.rsplit("_", 1)[0]) if st != "rot" else it for it, st in zip(T["item"], T["set"])])
    T["rel"] = np.array([rel_of.get(p, np.nan) for p in T["pid"]]) if rel_of is not None else T["rel_out"]
    g, oc = gate_f9(T, 0.0, "min2nf")
    T["gate_k2"], T["outcome"] = g, oc
    T["flat"] = flat_final(T, g=g)                                           # the final pipeline
    T["flat_frozen"] = flat_final(T)                                          # frozen gate without K2 (secondary)
    T["rmax"] = rmax_of(T)
    T["tau_bound"] = g & (T["lr0"] >= T["lrm"]) & (T["rmax"] < LAM_MAX) & ~(T["lr0"] > TAU)   # every condition holds except LR0 > tau
    T["q_final"] = np.where(T["flat"], 0.0, T["q"])
    return T


def sub(T, m):
    return {k: (v[m] if isinstance(v, np.ndarray) and len(v) == T["n"] else v) for k, v in T.items()} | {"n": int(m.sum())}


def align(A, B):
    """Rows of A and B with the same key, in the same order."""
    ib = {k: i for i, k in enumerate(B["key"])}
    ia = np.array([i for i, k in enumerate(A["key"]) if k in ib], int)
    jb = np.array([ib[A["key"][i]] for i in ia], int)
    return sub_idx(A, ia), sub_idx(B, jb)


def sub_idx(T, idx):
    return {k: (v[idx] if isinstance(v, np.ndarray) and len(v) == T["n"] else v) for k, v in T.items()} | {"n": len(idx)}


def p3(x):
    return float(np.mean(x > 0.5)) if len(x) else None


def med(x):
    x = x[np.isfinite(x)]
    return [float(np.median(x)), float(np.percentile(x, 25)), float(np.percentile(x, 75))] if len(x) else [None] * 3


def cell_stats(T):
    """Per class x s: P(3D) base / final, flat share, outcomes, tau-bound share, LR0 and LR0 per point (median, IQR)."""
    pr, sc = masks(T)
    out = {}
    for nm, m in (("print", pr), ("scene", sc)):
        d = {}
        for s in sorted(set(T["s"][m])):
            mm = m & (T["s"] == s)
            d[str(s)] = dict(n=int(mm.sum()), base=p3(T["q"][mm]), final=p3(T["q_final"][mm]), flat=float(T["flat"][mm].mean()),
                             flat_frozen=float(T["flat_frozen"][mm].mean()), tau_bound=float(T["tau_bound"][mm].mean()),
                             **{o: float(np.mean(T["outcome"][mm] == o)) for o in OUTC},
                             lr0=med(T["lr0"][mm]), lr0_per_pt=med(T["lr0"][mm] / T["npts"][mm]), npts=med(T["npts"][mm]),
                             rba_runtime=med(T["rt"][mm]))
        out[nm] = d
    return out


def pooled(T):
    e, _ = evaluate(T, T["flat"])
    b, _ = evaluate(T, np.zeros(T["n"], bool))
    pr, sc = masks(T)
    hi = pr & (T["s"] >= 0.04); sp = sc & (T["s"] > 0)
    return dict(prints_hi_base=b["print_hi"], prints_hi_final=e["print_hi"], scenes_pos_base=p3(T["q"][sp]), scenes_pos_final=p3(T["q_final"][sp]),
                scene_drop_pooled=e["scene_drop_pooled"], scene_drop_worst=e["scene_drop_worst"], s0_scene_flat=e["s0_scene_flat"],
                n_prints_hi=int(hi.sum()), n_scenes_pos=int(sp.sum()), n_flat=int(T["flat"].sum()), n=T["n"],
                gate_open=float(T["gate_k2"].mean()), outcomes={o: float(np.mean(T["outcome"] == o)) for o in OUTC})


def compare(X, F):
    """X vs the stored 4-frame fields F on the common windows: paired CIs, decision changes, deviance scaling."""
    a, b = align(X, F)
    pr, sc = masks(a)
    s = a["s"]
    mk = {"prints_s>=0.04": pr & (s >= 0.04), "prints_0<s<0.04": pr & (s > 0) & (s < 0.04), "scenes_s>0": sc & (s > 0), "scenes_s=0": sc & (s == 0)}
    for x in sorted(set(s)):
        mk[f"prints_s={x:g}"] = pr & (s == x); mk[f"scenes_s={x:g}"] = sc & (s == x)
    q3 = lambda T, k: (T[k] > 0.5).astype(float)
    ci = {}
    for nm, m in mk.items():
        if m.sum() == 0:
            continue
        ci[nm] = dict(final=paired(a, q3(a, "q_final"), q3(b, "q_final"), m), base=paired(a, q3(a, "q"), q3(b, "q"), m),
                      flat=paired(a, a["flat"].astype(float), b["flat"].astype(float), m),
                      within_final_minus_base=paired(a, q3(a, "q_final"), q3(a, "q"), m), ref_final_minus_base=paired(b, q3(b, "q_final"), q3(b, "q"), m))
    ch = {}
    for nm, m in (("print", a["cls"] == "print"), ("scene", sc), ("scene_all", a["cls"] == "scene")):
        d = {}
        for x in ["all"] + sorted(set(s[m])):
            mm = m & ((s == x) if x != "all" else True)
            fa, fb = a["flat"][mm], b["flat"][mm]
            d[str(x)] = dict(n=int(mm.sum()), both=int((fa & fb).sum()), only_nf=int((fa & ~fb).sum()), only_4=int((~fa & fb).sum()),
                             same=float(np.mean(fa == fb)) if mm.sum() else None, outcome_same=float(np.mean(a["outcome"][mm] == b["outcome"][mm])) if mm.sum() else None)
        ch[nm] = d
    dev = {}
    for nm, m in (("print", a["cls"] == "print"), ("scene", sc)):
        d = {}
        for x in sorted(set(s[m])):
            mm = m & (s == x)
            la, lb = a["lr0"][mm], b["lr0"][mm]
            pos = (la > 0) & (lb > 0) & np.isfinite(la) & np.isfinite(lb)
            fin = np.isfinite(la) & np.isfinite(lb)
            d[str(x)] = dict(n=int(mm.sum()), med_nf=med(la)[0], med_4=med(lb)[0], n_pos=int(pos.sum()),
                             ratio_med=float(np.median(la[pos] / lb[pos])) if pos.any() else None,
                             per_pt_nf=med(la / a["npts"][mm])[0], per_pt_4=med(lb / b["npts"][mm])[0],
                             spearman=float(spearmanr(la[fin], lb[fin])[0]) if fin.sum() > 2 else None,
                             above_tau_nf=float(np.mean(la > TAU)), above_tau_4=float(np.mean(lb > TAU)))
        dev[nm] = d
    return dict(n_common=a["n"], n_x=X["n"], n_4=F["n"], ci=ci, changes=ch, deviance=dev, cells_common_4=cell_stats(b), pooled_common_4=pooled(b))


def rot_table(T):
    out = {}
    for c in ("scene", "print"):
        for d in sorted(set(T["deg"])):
            m = (T["cls"] == c) & (T["deg"] == d)
            out[f"{c}/rot{d:02d}"] = dict(n=int(m.sum()), flat=int(T["flat"][m].sum()), flat_frozen=int(T["flat_frozen"][m].sum()), gate_open=int(T["gate_k2"][m].sum()),
                                          **{o: int((T["outcome"][m] == o).sum()) for o in OUTC}, lr0_med=med(T["lr0"][m])[0])
    return out


def checks(tabs, sub_, rigor):
    """No new result is read here: nf4 recomputed q == stored report q; nf4 fields == the rigor table of rba_sel4_raw; nf4 decisions == K2."""
    F = tabs["nf4"]
    q4 = {f"{p['pid']}|{c}": p["q4"][c] for p in sub_["pairs"] for c in ("scene", "print")}
    dq = np.array([abs(F["q"][i] - q4[k]) for i, k in enumerate(F["key"])])
    out = dict(nf4_rows=F["n"], subset_rows=len(q4), q_vs_report_maxabs=float(dq.max()), q_vs_report_equal=int((dq == 0).sum()))
    if rigor and os.path.exists(rigor):
        Z = np.load(rigor)
        idx = {str(sd): i for i, sd in enumerate(Z["seq_dir"])}
        j = np.array([idx.get(str(sd).rstrip("/"), -1) for sd in F["sd"]])
        ok = j >= 0
        eq = lambda x, y: bool(np.array_equal(np.nan_to_num(x, nan=-9e9), np.nan_to_num(y, nan=-9e9)))
        out.update(rigor_joined=int(ok.sum()), info_equal=eq(F["info"][ok], Z["info"][j[ok]][:, :3]), hyp_equal=eq(F["hyp"][ok], Z["hyp"][j[ok]]),
                   regions_equal=eq(F["regions"][ok], Z["regions"][j[ok]]), gate_equal=bool((F["gate_saved"][ok] == Z["gate"][j[ok]]).all()))
    for k, T in tabs.items():
        if k.startswith("nf"):
            out[f"{k}_n"] = T["n"]; out[f"{k}_K"] = T["K"]
    print("[checks]", json.dumps(out))
    return out


def gen_stats(d):
    rows = [json.loads(l) for f in sorted(glob.glob(os.path.join(d, "index_nf8*.jsonl"))) if "_check" not in f for l in open(f) if l.strip()]
    if not rows:
        return None
    out = {}
    for st in SETS:
        for s in sorted({r["s"] for r in rows}):
            rr = [r for r in rows if r["set"] == st and r["s"] == s]
            ok = [r for r in rr if r["ok"]]
            out[f"{st}/{s:g}"] = dict(n=len(rr), made=len(ok), same_endpoint=sum(r["same_endpoint"] for r in ok),
                                      ds_med=float(np.median([abs(r["s_ach"] - r["s_ach4"]) for r in ok])) if ok else None,
                                      ds_max=float(max(abs(r["s_ach"] - r["s_ach4"]) for r in ok)) if ok else None,
                                      frame0_identical=sum(all(r["check"][k] for k in r["check"]) for r in ok))
    out["seed_match"] = sum(r.get("seed_match", False) for r in rows); out["n"] = len(rows)
    return out


def fmt(x, nd=3):
    return "–" if x is None else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))


def print_tables(res):
    for st in SETS:
        print(f"\n### {st}")
        print("| nf | prints P(3D) s>=0.04 base -> final | scenes s>0 base -> final | scene drop pooled / worst | flat | gate open | n |")
        print("|---|---|---|---|---|---|---|")
        for k in ("nf2", "nf4", "nf4r", "nf8"):
            if k in res["sets"][st]:
                p = res["sets"][st][k]["pooled"]
                print(f"| {k} | {fmt(p['prints_hi_base'])} -> {fmt(p['prints_hi_final'])} | {fmt(p['scenes_pos_base'])} -> {fmt(p['scenes_pos_final'])} | "
                      f"{fmt(p['scene_drop_pooled'], 4)} / {fmt(p['scene_drop_worst'], 4)} | {p['n_flat']} | {fmt(p['gate_open'])} | {p['n']} |")
        for k in ("nf2", "nf8", "nf4r"):
            if k not in res["sets"][st]:
                continue
            c = res["sets"][st][k]["vs4"]
            print(f"\n{k} vs nf4 (common {c['n_common']}): " + "; ".join(f"{nm} final {v['final']['diff']:+.4f} [{v['final']['ci'][0]:+.4f}, {v['final']['ci'][1]:+.4f}] "
                                                                           f"base {v['base']['diff']:+.4f}" for nm, v in c["ci"].items() if nm in ("prints_s>=0.04", "scenes_s>0")))
            print("| class | s | n | flat both | only nf | only 4 | same | LR0 med nf / 4 | ratio med | LR0/pt nf / 4 | >tau nf / 4 |")
            print("|---|---|---|---|---|---|---|---|---|---|---|")
            for cl in ("print", "scene"):
                for s, d in c["changes"][cl].items():
                    v = c["deviance"][cl].get(s, {})
                    print(f"| {cl} | {s} | {d['n']} | {d['both']} | {d['only_nf']} | {d['only_4']} | {fmt(d['same'])} | {fmt(v.get('med_nf'), 0)} / {fmt(v.get('med_4'), 0)} | "
                          f"{fmt(v.get('ratio_med'), 2)} | {fmt(v.get('per_pt_nf'), 2)} / {fmt(v.get('per_pt_4'), 2)} | {fmt(v.get('above_tau_nf'), 2)} / {fmt(v.get('above_tau_4'), 2)} |")
        print("\nper s (prints | scenes): base / final / flat / open / poor_fit / no_evidence / tau_bound / LR0 median")
        for k in ("nf2", "nf4", "nf8"):
            if k not in res["sets"][st]:
                continue
            for cl in ("print", "scene"):
                for s, d in res["sets"][st][k]["cells"][cl].items():
                    print(f"  {k} {cl:5s} s={s:5s} n {d['n']:4d}  {fmt(d['base'])} / {fmt(d['final'])} / {fmt(d['flat'])} / {fmt(d['open'])} / {fmt(d['poor_fit'])} / "
                          f"{fmt(d['no_evidence'])} / {fmt(d['tau_bound'])} / {fmt(d['lr0'][0], 0)}")
    if "rot" in res:
        print("\n### rotation control: flattened / gate open / n")
        for k, v in res["rot"].items():
            print(f"  {k}: " + ", ".join(f"{c} {d['flat']}/{d['gate_open']}/{d['n']}" for c, d in v.items()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tables", required=True); ap.add_argument("--subset", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--rigor"); ap.add_argument("--nf8_index"); ap.add_argument("--checks_only", action="store_true")
    a = ap.parse_args()
    sub_ = json.load(open(a.subset))
    rel_of = {p["pid"]: p["rel"] for p in sub_["pairs"]}
    tabs = {}
    for k in ("nf4", "nf4r", "nf2", "nf8", "rot4", "rot2", "rot8"):
        f = os.path.join(a.tables, f"{k}.npz")
        if os.path.exists(f):
            tabs[k] = load(f, None if k.startswith("rot") else rel_of)
    res = dict(rule="final pipeline: frozen RBA-select (tau 5000, LR0 >= LR-1, max 3x3 region gain < 0.3) with the K2 fit check (>= min(2, nf) usable frames, c = 0)",
               subset=dict(seed=sub_["seed"], per_cell=sub_["per_cell"], n_pairs=sub_["n_pairs"], counts=sub_["counts"]), checks=checks(tabs, sub_, a.rigor))
    if a.checks_only:
        json.dump(res, open(a.out, "w"), indent=1, default=float); return
    res["sets"] = {}
    for st in SETS:
        res["sets"][st] = {}
        F = sub(tabs["nf4"], tabs["nf4"]["set"] == st)
        for k in ("nf2", "nf4", "nf4r", "nf8"):
            if k not in tabs:
                continue
            X = sub(tabs[k], tabs[k]["set"] == st)
            r = dict(n=X["n"], K=X["K"], pooled=pooled(X), cells=cell_stats(X))
            if k != "nf4":
                r["vs4"] = compare(X, F)
            res["sets"][st][k] = r
    rk = [k for k in ("rot2", "rot4", "rot8") if k in tabs]
    if rk:
        res["rot"] = {k: rot_table(tabs[k]) for k in rk}
    if a.nf8_index:
        res["nf8_generation"] = gen_stats(a.nf8_index)
    json.dump(res, open(a.out, "w"), indent=1, default=float)
    print_tables(res)
    print("\nwrote", a.out)


if __name__ == "__main__":
    main()
