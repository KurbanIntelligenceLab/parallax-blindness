"""P6 (CPU): Step-1 signal table and Step-2 pose tables from p6_infer.py outputs.

signal  For every per-frame signal sig_* of the base pass and every item with 0 < k < S degraded frames:
        AUROC of the signal for "degraded" within the item (frames of one input set are compared with each other,
        as the method does), and Spearman rho with the per-frame base pose error e_j = median over i != j of
        max(rot_ij, tdir_ij). Means over items; 95 % CI by bootstrap over groups (scenes / categories). The sign of
        each signal is fixed on dev (AUROC >= 0.5 there) and applied unchanged to test.
pose    Per configuration: pair AUC@5 / @20 / @30 pooled over the items of a set (CO3D: per-category pooled AUC, mean over
        categories), for all pairs, clean-clean pairs and pairs with >= 1 degraded frame. Paired difference to a
        reference configuration with a bootstrap CI over groups.
Usage: p6_eval.py signal --items F.json ... --out_dir DIR --models vggt pi3 --out F.json
       p6_eval.py pose --items F.json ... --out_dir DIR --models vggt pi3 [--tags t1 t2] --ref base --out F.json
"""
import argparse, json, os
from collections import defaultdict
import numpy as np
from scipy.stats import spearmanr

import p2b_geom as G

THR = (5, 20, 30)


def auroc(score, label):
    s, y = np.asarray(score, float), np.asarray(label, bool)
    if y.all() or (~y).all():
        return np.nan
    r = np.argsort(np.argsort(s, kind="stable"), kind="stable") + 1.0
    # average ranks for ties
    for v in np.unique(s):
        m = s == v
        if m.sum() > 1:
            r[m] = r[m].mean()
    n1, n0 = y.sum(), (~y).sum()
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def pair_err(E, gt):
    re, te = G.rel_pose_errors_np(E, gt)
    return re, te


def frame_err(re, te, S):
    m = np.maximum(re, te)
    out = np.zeros(S)
    for j in range(S):
        out[j] = np.median([m[p] for p, (a, b) in enumerate(G.pair_index(S)) if j in (a, b)])
    return out


def boot_ci(vals, groups, B=1000, seed=0):
    vals, groups = np.asarray(vals, float), np.asarray(groups)
    ok = np.isfinite(vals)
    vals, groups = vals[ok], groups[ok]
    if len(vals) == 0:
        return [np.nan, np.nan]
    ug = np.unique(groups)
    idx = {g: np.where(groups == g)[0] for g in ug}
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(B):
        sel = np.concatenate([idx[g] for g in rng.choice(ug, len(ug))])
        bs.append(vals[sel].mean())
    return [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def set_name(it):
    if it["bench"] == "realx3d":
        return f"rx_{it['cond']}_k{it['k']}_{it['split']}"
    return f"syn_{it['cond']}_{it['bench']}_{it['split']}"


def load(items_files, out_dir, model, tag=""):
    items = [it for f in items_files for it in json.load(open(f))]
    d = os.path.join(out_dir, model + (f"_{tag}" if tag else ""))
    rows = []
    for it in items:
        p = os.path.join(d, it["id"] + ".npz")
        if os.path.exists(p):
            rows.append((it, dict(np.load(p))))
    return rows


# ----------------------------------------------------------------------------- signal

def cmd_signal(a):
    out = {}
    for m in a.models:
        rows = load(a.items, a.out_dir, m)
        per = defaultdict(lambda: defaultdict(list))            # set -> signal -> [(auroc, rho, group)]
        for it, z in rows:
            deg = z["deg"].astype(bool)
            S = len(deg)
            if not (0 < deg.sum() < S):
                continue
            gt = np.array(it["gt_w2c"])[:, :3]
            re, te = pair_err(z["E_base"], gt)
            fe = frame_err(re, te, S)
            sname = set_name(it)
            for k in z:
                if not k.startswith("sig_"):
                    continue
                v = z[k].astype(float)
                rho = spearmanr(v, fe).correlation if np.std(v) > 0 else np.nan
                per[sname][k[4:]].append((auroc(v, deg), rho, it["group"]))
        res = {}
        for sname, sigs in per.items():
            res[sname] = {}
            for s, vals in sigs.items():
                A = np.array([v[0] for v in vals]); Rh = np.array([v[1] for v in vals]); g = [v[2] for v in vals]
                res[sname][s] = {"n": len(vals), "auroc": float(np.nanmean(A)), "auroc_ci": boot_ci(A, g),
                                 "rho": float(np.nanmean(Rh)), "rho_ci": boot_ci(Rh, g)}
        out[m] = res
    json.dump(out, open(a.out, "w"), indent=1)
    # print: sign fixed on dev sets of the same family
    for m, res in out.items():
        print(f"\n=== {m}")
        fams = sorted({s.rsplit("_", 1)[0] for s in res})
        for fam in fams:
            dev, test = res.get(fam + "_dev", {}), res.get(fam + "_test", {})
            if not dev:
                continue
            ranked = sorted(dev, key=lambda s: -abs(dev[s]["auroc"] - 0.5))
            print(f"--- {fam}  (dev n={dev[ranked[0]]['n']}, test n={test.get(ranked[0], {}).get('n', 0)})")
            for s in ranked[: a.top]:
                sg = 1 if dev[s]["auroc"] >= 0.5 else -1
                f = lambda r: (r["auroc"] if sg > 0 else 1 - r["auroc"], sg * r["rho"])
                da, dr = f(dev[s]); line = f"  {('+' if sg > 0 else '-')}{s:10s} dev AUROC {da:.3f} rho {dr:+.3f}"
                if s in test:
                    ta, tr = f(test[s]); line += f" | test AUROC {ta:.3f} rho {tr:+.3f}"
                print(line)
            for s in ("lap", "bright", "conf"):
                if s in dev and s not in ranked[: a.top]:
                    sg = 1 if dev[s]["auroc"] >= 0.5 else -1
                    print(f"  ({'+' if sg > 0 else '-'}{s}) dev AUROC {max(dev[s]['auroc'], 1 - dev[s]['auroc']):.3f}"
                          + (f" | test {test[s]['auroc'] if sg > 0 else 1 - test[s]['auroc']:.3f}" if s in test else ""))


# ----------------------------------------------------------------------------- pose

def auc_set(recs, T, co3d):
    if co3d:
        cats = sorted({r[0] for r in recs})
        return 100 * float(np.mean([G.auc(np.concatenate([r[1] for r in recs if r[0] == c]),
                                          np.concatenate([r[2] for r in recs if r[0] == c]), T) for c in cats]))
    return 100 * G.auc(np.concatenate([r[1] for r in recs]), np.concatenate([r[2] for r in recs]), T)


def cmd_pose(a):
    out = {}
    for m in a.models:
        rows = []
        for tag in (a.tags or [""]):
            rows += [(it, z, tag) for it, z in load(a.items, a.out_dir, m, tag)]
        by_item = defaultdict(dict)
        for it, z, tag in rows:
            for k in z:
                if k.startswith("E_"):
                    by_item[it["id"]][k[2:]] = z[k]
            by_item[it["id"]]["__it"] = it; by_item[it["id"]]["__deg"] = z["deg"].astype(bool)
        cfgs = sorted({c for v in by_item.values() for c in v if not c.startswith("__")})
        sets = defaultdict(list)
        for iid, v in by_item.items():
            sets[set_name(v["__it"])].append(iid)
        res = {}
        for sname, iids in sorted(sets.items()):
            co3d = sname.startswith("syn") and "co3d" in sname
            res[sname] = {}
            for c in cfgs:
                ok = [i for i in iids if c in by_item[i] and a.ref in by_item[i]]
                if not ok:
                    continue
                recs = {"all": [], "cc": [], "dg": []}
                recs_ref = {"all": [], "cc": [], "dg": []}
                per_item = []
                for i in ok:
                    v = by_item[i]; it = v["__it"]; deg = v["__deg"]; S = len(deg)
                    gt = np.array(it["gt_w2c"])[:, :3]
                    pi = G.pair_index(S)
                    cc = np.array([not deg[x] and not deg[y] for x, y in pi])
                    for cfg, rr in ((c, recs), (a.ref, recs_ref)):
                        re, te = pair_err(v[cfg], gt)
                        rr["all"].append((it["group"], re, te))
                        if cc.any():
                            rr["cc"].append((it["group"], re[cc], te[cc]))
                        if (~cc).any():
                            rr["dg"].append((it["group"], re[~cc], te[~cc]))
                    re, te = pair_err(v[c], gt); r0, t0 = pair_err(v[a.ref], gt)
                    per_item.append((it["group"], 100 * (G.auc(re, te, 5) - G.auc(r0, t0, 5)),
                                     100 * (G.auc(re, te, 30) - G.auc(r0, t0, 30))))
                o = {"n_items": len(ok)}
                for part in ("all", "cc", "dg"):
                    if recs[part]:
                        for T in THR:
                            o[f"{part}_auc{T}"] = auc_set(recs[part], T, co3d)
                            o[f"{part}_d{T}"] = o[f"{part}_auc{T}"] - auc_set(recs_ref[part], T, co3d)
                g = [p[0] for p in per_item]
                o["item_d5"] = float(np.mean([p[1] for p in per_item])); o["item_d5_ci"] = boot_ci([p[1] for p in per_item], g)
                o["item_d30"] = float(np.mean([p[2] for p in per_item])); o["item_d30_ci"] = boot_ci([p[2] for p in per_item], g)
                res[sname][c] = o
        out[m] = res
    json.dump(out, open(a.out, "w"), indent=1)
    for m, res in out.items():
        print(f"\n=== {m}  (ref {a.ref}; AUC pooled over pairs; d = config - ref)")
        for sname, cs in res.items():
            print(f"--- {sname}")
            for c, o in sorted(cs.items(), key=lambda kv: -kv[1].get("all_auc5", 0)):
                print(f"  {c:32s} n={o['n_items']:3d} all AUC5 {o.get('all_auc5', np.nan):6.2f} ({o.get('all_d5', np.nan):+5.2f}) "
                      f"AUC30 {o.get('all_auc30', np.nan):6.2f} ({o.get('all_d30', np.nan):+5.2f}) | cc AUC5 "
                      f"{o.get('cc_auc5', np.nan):6.2f} ({o.get('cc_d5', np.nan):+5.2f}) | dg AUC5 {o.get('dg_auc5', np.nan):6.2f} "
                      f"({o.get('dg_d5', np.nan):+5.2f}) | item dAUC5 {o['item_d5']:+.2f} [{o['item_d5_ci'][0]:+.2f},{o['item_d5_ci'][1]:+.2f}]")


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    for name in ("signal", "pose"):
        p = sp.add_parser(name)
        p.add_argument("--items", nargs="+", required=True)
        p.add_argument("--out_dir", required=True)
        p.add_argument("--models", nargs="+", default=["vggt", "pi3"])
        p.add_argument("--out", required=True)
        p.add_argument("--tags", nargs="*", default=None)
        p.add_argument("--ref", default="base")
        p.add_argument("--top", type=int, default=12)
    a = ap.parse_args()
    {"signal": cmd_signal, "pose": cmd_pose}[a.cmd](a)


if __name__ == "__main__":
    main()
