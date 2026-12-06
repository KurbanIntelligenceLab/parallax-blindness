"""P4 report: reference-frame spread, selectors and fusion per model x benchmark (from p4_eval / p4_fuse rows).

Strategies (per item, then aggregated): base = reference 0 (the given order); rand = mean over all references (the
expected value of a random first frame); best / worst = per-item oracle by the primary metric (recon overall, lower is
better, on depth benchmarks; item AUC@30, higher is better, on pose-only CO3D); sel_<s> = the rerun with the reference
chosen by selector s; fusion configs from p4_fuse. CO3D AUC = per-category pooled pairs, mean over categories (official);
other benchmarks: AUC over all pooled pairs, recon metrics = mean over items. gap = (strategy - base) / (best - base).
Split: dev = ETH3D (kf5, rand10) + CO3D categories with an even index; test = 7-Scenes + DTU + CO3D odd categories.
Usage: p4_report.py --rows DIR [--split dev|test|all] [--out FILE.md]
"""
import argparse, glob, json, os
from collections import defaultdict
import numpy as np

import p2b_geom as G


def load(d):
    ev, fu = {}, {}
    for f in glob.glob(os.path.join(d, "rows_*.jsonl")):
        for l in open(f):
            r = json.loads(l); ev[(r["model"], r["id"])] = r
    for f in sorted(glob.glob(os.path.join(d, "fuse_*.jsonl"))):          # several files per model are merged
        for l in open(f):
            r = json.loads(l); k = (r["model"], r["id"])
            if k in fu:
                fu[k]["sel"].update(r["sel"]); fu[k]["fused"].update(r["fused"])
            else:
                fu[k] = r
    return ev, fu


def split_of(r, cats):
    if r["bench"] == "eth3d":
        return "dev"
    if r["bench"] == "co3d":
        return "dev" if cats.index(r["group"]) % 2 == 0 else "test"
    return "test"


def pooled_auc(rows, errs, T):
    if rows[0]["bench"] == "co3d":
        by = defaultdict(lambda: ([], []))
        for r, (re, te) in zip(rows, errs):
            by[r["group"]][0].append(re); by[r["group"]][1].append(te)
        return 100 * float(np.mean([G.auc(np.concatenate(a), np.concatenate(b), T) for a, b in by.values()]))
    return 100 * G.auc(np.concatenate([e[0] for e in errs]), np.concatenate([e[1] for e in errs]), T)


def primary(r):
    return ("overall", -1) if "overall" in r["per_ref"] else ("auc30", +1)


def pick(r, how):
    k, sg = primary(r)
    v = np.array(r["per_ref"][k]) * sg
    if k == "auc30":                                           # tie-break by the median pair error
        v = v - 1e-6 * np.array(r["per_ref"]["pose_med"])
    return int(np.argmax(v)) if how == "best" else int(np.argmin(v))


def summarize(rows, fus, strategies):
    """-> {strategy: metrics} for one (model, bench) group."""
    keys = [k for k in ("overall", "acc", "comp", "icp_acc", "icp_comp", "icp_nc", "absrel") if k in rows[0]["per_ref"]]
    out = {}
    for st in strategies:
        errs, vals, ok = [], defaultdict(list), True
        for r in rows:
            pr = r["per_ref"]
            if st == "rand":
                R = len(r["r_err"])
                errs.append((np.concatenate(r["r_err"]), np.concatenate(r["t_err"])))     # all refs pooled
                for k in keys:
                    vals[k].append(np.mean(pr[k]))
                continue
            if st in ("base", "best", "worst") or st.startswith("sel_"):
                if st == "base":
                    i = 0
                elif st in ("best", "worst"):
                    i = pick(r, st)
                else:
                    f = fus.get((r["model"], r["id"]))
                    if f is None or st[4:] not in f["sel"]:
                        ok = False; break
                    i = f["sel"][st[4:]]
                errs.append((np.array(r["r_err"][i]), np.array(r["t_err"][i])))
                for k in keys:
                    vals[k].append(pr[k][i])
            else:
                f = fus.get((r["model"], r["id"]))
                if f is None or st not in f["fused"]:
                    ok = False; break
                m = f["fused"][st]
                errs.append((np.array(m["r_err"]), np.array(m["t_err"])))
                for k in keys:
                    vals[k].append(m[k])
        if not ok:
            continue
        o = {"auc30": pooled_auc(rows, errs, 30), "auc5": pooled_auc(rows, errs, 5)}
        o.update({k: float(np.mean(v)) for k, v in vals.items()})
        out[st] = o
    # pi3 Table 6 style: mean over items of the std over references
    out["_std"] = {k: float(np.mean([np.std(r["per_ref"][k]) for r in rows])) for k in keys + ["auc30", "auc5"]}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", required=True); ap.add_argument("--split", default="all")
    ap.add_argument("--out", default=None); ap.add_argument("--fusion", default="")
    a = ap.parse_args()
    ev, fu = load(a.rows)
    cats = sorted({r["group"] for r in ev.values() if r["bench"] == "co3d"})
    groups = defaultdict(list)
    for (m, iid), r in ev.items():
        if a.split != "all" and split_of(r, cats) != a.split:
            continue
        groups[(m, f"{r['bench']}_{r['setting']}")].append(r)
    sels = sorted({s for f in fu.values() for s in f["sel"]})
    fcfg = [c for c in a.fusion.split(",") if c]
    lines = []
    for (m, b), rows in sorted(groups.items()):
        strategies = ["base", "rand", "best", "worst"] + [f"sel_{s}" for s in sels] + fcfg
        res = summarize(rows, fu, strategies)
        k, sg = primary(rows[0])
        k = "overall" if k == "overall" else "auc30"
        base, best = res["base"][k], res["best"][k]
        lines.append(f"\n### {m} {b} (n={len(rows)})  std over refs: " +
                     " ".join(f"{q}={v:.3f}" for q, v in res["_std"].items()))
        cols = [c for c in ("auc30", "auc5", "overall", "acc", "comp", "icp_acc", "icp_comp", "icp_nc", "absrel") if c in res["base"]]
        lines.append("| strategy | " + " | ".join(cols) + " | gap closed |")
        lines.append("|---" * (len(cols) + 2) + "|")
        for st in strategies:
            if st not in res:
                continue
            g = (res[st][k] - base) / (best - base) if abs(best - base) > 1e-12 else float("nan")
            lines.append(f"| {st} | " + " | ".join(f"{res[st][c]:.3f}" for c in cols) + f" | {100 * g:.0f}% |")
    txt = "\n".join(lines)
    print(txt)
    if a.out:
        open(a.out, "w").write(txt + "\n")


if __name__ == "__main__":
    main()
