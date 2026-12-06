"""Classical reference curves with the selected statistic (advisor decision A): the classical test as a
reference observer on every family, for the winner (off_plane) and the pre-registered median (t_med).

Per family and evidence level: P(statistic > tau) for each class ("reports 3D"), with tau from the
training render-print null (classical_stats / select_gate_stat: off_plane 0.0741, t_med 0.6612, t_p90
0.8126); d' = sqrt(2) Phi^-1(AUC) between the classes (score.dprime_from_auc), bootstrap 95% CI over
scenes (F1: Hypersim scene / real sequence; TUM: sequence). The d' = 1 threshold s is interpolated in
log s (score.threshold_at). NaN statistics count as "not 3D" for the rates and are dropped for AUC.
F2 / F3 compare two non-planar shapes; a planarity test cannot separate them (reported for completeness).
"""
import argparse, json, os
from collections import defaultdict
import numpy as np
from score import auc, dprime_from_auc, threshold_at

TAU = {"off_plane": 0.0741, "t_med": 0.6612, "t_p90": 0.8126}
RNG = np.random.default_rng(0)


def load_stats(path):
    return {r["seq_dir"]: r for r in (json.loads(l) for l in open(path))}


def meta(sd):
    return json.load(open(os.path.join(sd, "meta.json")))


def group_of(sd, fam):
    b = os.path.basename(sd.rstrip("/"))
    if fam in ("f1", "rot"):
        return "_".join(b.split("_")[:3]) if b.startswith("ai_") else b.rsplit("_", 1)[0]
    if fam == "tum":
        return meta(sd)["seq"]
    return b


def curves(stats, fam, key, pos_cls, neg_cls, level_key, cls_fn, n_boot=1000):
    rows = defaultdict(list)                                             # level -> [(group, cls, value)]
    for sd, r in stats.items():
        m = meta(sd)
        rows[m[level_key] if level_key in m else 0.0].append((group_of(sd, fam), cls_fn(m), r.get(key)))
    out = []
    for lv in sorted(rows):
        rr = rows[lv]
        rate = lambda cls, sub: float(np.mean([(v is not None and v > TAU[key]) for g, c, v in sub if c == cls])) if any(c == cls for g, c, v in sub) else None
        pos = [v for g, c, v in rr if c == pos_cls and v is not None]; neg = [v for g, c, v in rr if c == neg_cls and v is not None]
        row = {"level": lv, "n_pos": sum(c == pos_cls for g, c, v in rr), "n_neg": sum(c == neg_cls for g, c, v in rr),
               f"p3d_{pos_cls}": rate(pos_cls, rr), f"p3d_{neg_cls}": rate(neg_cls, rr)}
        if len(pos) > 1 and len(neg) > 1:
            A = auc(pos, neg); row["auc"] = A; row["dprime"] = dprime_from_auc(A, len(pos), len(neg))
            groups = sorted({g for g, c, v in rr}); bs = []
            for _ in range(n_boot):
                pick = RNG.choice(groups, len(groups))
                sub = [x for gg in pick for x in rr if x[0] == gg]
                p_ = [v for g, c, v in sub if c == pos_cls and v is not None]; n_ = [v for g, c, v in sub if c == neg_cls and v is not None]
                if len(p_) > 1 and len(n_) > 1:
                    bs.append(dprime_from_auc(auc(p_, n_), len(p_), len(n_)))
            row["dprime_ci"] = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))] if bs else None
        out.append(row)
    lv = [r["level"] for r in out if r["level"] > 0 and "dprime" in r]
    dp = [r["dprime"] for r in out if r["level"] > 0 and "dprime" in r]
    return {"curve": out, "threshold_dprime1": threshold_at(lv, dp) if len(lv) > 1 else None}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stats_dir", required=True, help="outputs/classical with <family>_stats.jsonl")
    ap.add_argument("--ood_stats", required=True, help="stimuli/f1_ood/classical_stats.jsonl")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rep = {}
    fams = [("f1_pilot", "f1", "scene", "print", "s", lambda m: m["cls"]),
            ("f1_v2", "f1", "scene", "print", "s", lambda m: m["cls"]),
            ("tum", "tum", "scene", "print", "s_target", lambda m: "print" if m["flat"] else "scene"),
            ("f3", "f3", "convex", "hollow", "s", lambda m: m["cls"]),
            ("f3tex", "f3", "convex", "hollow", "s", lambda m: m["cls"])]
    for key in ["off_plane", "t_med"]:
        rep[key] = {"tau": TAU[key]}
        for name, fam, pc, nc, lk, cf in fams:
            st = load_stats(os.path.join(a.stats_dir, f"{name}_stats.jsonl"))
            rep[key][name] = curves(st, fam, key, pc, nc, lk, cf)
        ood = load_stats(a.ood_stats)
        for src in ["tum", "eth"]:
            sub = {k: v for k, v in ood.items() if f"/{src}-" in k}
            rep[key][f"ood_{src}"] = curves(sub, "f1", key, "scene", "print", "s", lambda m: m["cls"])
        ill = load_stats(os.path.join(a.stats_dir, "illusion_stats.jsonl"))
        st_ = [v.get(key) for k, v in ill.items() if "/stereo/" in k]
        rep[key]["illusion_stereo"] = {"n": len(st_), "p3d": float(np.mean([(x is not None and x > TAU[key]) for x in st_])),
                                       "n_nan": sum(x is None for x in st_)}
        f2 = load_stats(os.path.join(a.stats_dir, "f2_stats.jsonl"))
        rep[key]["f2_note"] = "dome vs bowl: both non-planar; planarity statistic not a discriminator"
        rep[key]["f2_dots"] = curves({k: v for k, v in f2.items() if "_dots_" in k and "posctrl" not in k}, "f2", key, "dome", "bowl", "fov",
                                     lambda m: m["cls"])
        print(key, {n: rep[key][n].get("threshold_dprime1") for n in rep[key] if isinstance(rep[key][n], dict) and "threshold_dprime1" in rep[key][n]}, flush=True)
    json.dump(rep, open(a.out, "w"), indent=1, default=float)
