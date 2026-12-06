"""N1 Table 5 and N2 Fig. 2c data from n1_signals.py rows (CPU).

N1: sequence-level AUROC print twin vs scene twin (scene twins have GT relief >= 0.02 by construction of the items) for
every signal and model, per s and pooled over TUM + ETH3D (also per dataset), on the test split; 95 % CI from a bootstrap
over physical scenes (ood_scenes.py clusters; both twins of a pair stay together), 2,000 draws, seed 0. Ties count half;
-inf (a gate that never opens) ties at the bottom; NaN rows are left out and counted. AUROC is RAW (no flip): < 0.5 means
the check is more confident / more consistent on prints.
N2: per model x s x twin, median predicted / GT camera translation ratio (scale-free |C_end - C_0| / median depth) and the
median reprojection residual against RAFT (px; and relative to the measured motion), scene-bootstrap 95 % CIs; plus the
print / scene ratio of the median ratios.
Usage: n1_tables.py --rows 'DIR/*.jsonl' --out DIR [--split test]"""
import argparse, csv, glob, json, os
import numpy as np
from scipy.stats import rankdata

MODELS = ["vggt", "pi3", "pi3x", "mapanything", "da3", "cut3r", "dust3r"]
SIGNALS = [("conf", "Confidence, sequence mean"), ("conf_rel", "Confidence, relief region"),
           ("mv", "Multi-view depth consistency"), ("pm", "Point map vs depth + cameras"),
           ("reo_d", "Re-ordering variance, depth"), ("reo_c", "Re-ordering variance, cameras"),
           ("noi_d", "Input-noise variance, depth"), ("noi_c", "Input-noise variance, cameras"),
           ("raft", "Reprojection residual vs RAFT"), ("attn", "Own attention matches vs implied motion"),
           ("lr0", "RBA: plane-vs-relief deviance LR0"), ("rba_rule", "RBA-select (frozen rule's score)"),
           ("cls_rH", "Classical: RAFT homography inliers"), ("cls_rH_g", "Classical: RAFT homography inliers + gate")]
S_LEVELS = (0.01, 0.02, 0.04, 0.08, 0.16)
B = 2000


def auc(pos, neg):
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    r = rankdata(np.r_[pos, neg])
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def boot_idx(scenes, rng):
    u = sorted(set(scenes)); idx = {s: np.nonzero(scenes == s)[0] for s in u}
    for _ in range(B):
        yield np.concatenate([idx[u[i]] for i in rng.integers(0, len(u), len(u))])


def auc_ci(v, pr, scenes, rng):
    ok = ~np.isnan(v); v, pr, scenes = v[ok], pr[ok], scenes[ok]
    a = auc(v[pr], v[~pr])
    bs = [auc(v[i][pr[i]], v[i][~pr[i]]) for i in boot_idx(scenes, rng)]
    lo, hi = np.nanpercentile(bs, [2.5, 97.5])
    return a, float(lo), float(hi), int(pr.sum()), int((~pr).sum()), int((~ok).sum())


def med_ci(v, scenes, rng):
    ok = np.isfinite(v); v, scenes = v[ok], scenes[ok]
    if len(v) == 0:
        return np.nan, np.nan, np.nan, 0
    bs = [np.median(v[i]) for i in boot_idx(scenes, rng)]
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return float(np.median(v)), float(lo), float(hi), int(len(v))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", required=True); ap.add_argument("--out", required=True); ap.add_argument("--split", default="test")
    a = ap.parse_args()
    rows = [json.loads(l) for f in sorted(glob.glob(a.rows)) for l in open(f)]
    rows = [r for r in rows if r["split"] == a.split]
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(0)
    gpus = sorted({r["gpu"] for r in rows} | {r.get("rba_gpu", "") for r in rows} - {""})
    n1, n2 = [], []
    for m in MODELS:
        R = [r for r in rows if r["model"] == m]
        if not R:
            continue
        for sets in (("oodtum", "oodeth"), ("oodtum",), ("oodeth",)):
            sname = "+".join(x[3:] for x in sets)
            for s in S_LEVELS + ("s>=0.04",):
                RR = [r for r in R if r["set"] in sets and (r["s"] >= 0.04 if s == "s>=0.04" else abs(r["s"] - s) < 1e-9)]
                if not RR:
                    continue
                pr = np.array([r["cls"] == "print" for r in RR]); sc = np.array([r["scene"] for r in RR])
                for key, _ in SIGNALS:
                    v = np.array([r.get(key, np.nan) if r.get(key) is not None else np.nan for r in RR], np.float64)
                    if np.isnan(v).all():
                        continue
                    n1.append([m, sname, s, key, *auc_ci(v, pr, sc, rng)])
                for twin in ("print", "scene"):
                    tm = np.array([r["cls"] == twin for r in RR])
                    rat = np.array([r["ratio"] for r in RR], np.float64)[tm]
                    res = np.array([r.get("raft", np.nan) for r in RR], np.float64)[tm]
                    rel = np.array([r.get("raft_rel", np.nan) for r in RR], np.float64)[tm]
                    tg = np.array([r["t_gt"] for r in RR], np.float64)[tm]; tp = np.array([r["t_pred"] for r in RR], np.float64)[tm]
                    n2.append([m, sname, s, twin, *med_ci(rat, sc[tm], rng), *med_ci(res, sc[tm], rng)[:3],
                               *med_ci(rel, sc[tm], rng)[:3], float(np.median(tg)), float(np.median(tp))])
    with open(f"{a.out}/n1_auroc.csv", "w") as f:
        w = csv.writer(f); w.writerow(["model", "set", "s", "signal", "auroc", "lo", "hi", "n_print", "n_scene", "n_nan"]); w.writerows(n1)
    with open(f"{a.out}/n2_compensation.csv", "w") as f:
        w = csv.writer(f)
        w.writerow(["model", "set", "s", "twin", "ratio_med", "ratio_lo", "ratio_hi", "n", "resid_px_med", "resid_px_lo", "resid_px_hi",
                    "resid_rel_med", "resid_rel_lo", "resid_rel_hi", "t_gt_med", "t_pred_med"])
        w.writerows(n2)
    # markdown: Table 5 draft (pooled, s = 0.04 and 0.08) and the full per-s tables
    lab = dict(SIGNALS); md = [f"GPUs in these rows: {', '.join(gpus)}; split {a.split}; n rows {len(rows)}\n"]
    ms = [m for m in MODELS if any(r[0] == m for r in n1)]
    for cols, title in (((0.04, 0.08), "Table 5 draft: AUROC print vs scene [95 % CI], TUM + ETH3D"), (S_LEVELS, "All s, pooled")):
        md.append(f"\n### {title}\n\n| signal | " + " | ".join(f"{m} s={s}" for m in ms for s in cols) + " |\n|---|" + "---|" * (len(ms) * len(cols)))
        for key, nm in SIGNALS:
            cells = []
            for m in ms:
                for s in cols:
                    x = next((r for r in n1 if r[0] == m and r[1] == "tum+eth" and r[2] == s and r[3] == key), None)
                    cells.append("–" if x is None else f"{x[4]:.2f} [{x[5]:.2f}, {x[6]:.2f}]")
            if any(c != "–" for c in cells):
                md.append(f"| {nm} | " + " | ".join(cells) + " |")
    md.append("\n### N2: predicted / GT camera translation (median [CI]); reprojection residual vs RAFT (px), TUM + ETH3D\n\n"
              "| model | s | ratio prints | ratio scenes | prints / scenes | residual prints | residual scenes |\n|---|---|---|---|---|---|---|")
    for m in ms:
        for s in S_LEVELS:
            p = next((r for r in n2 if r[0] == m and r[1] == "tum+eth" and r[2] == s and r[3] == "print"), None)
            q = next((r for r in n2 if r[0] == m and r[1] == "tum+eth" and r[2] == s and r[3] == "scene"), None)
            if p and q:
                md.append(f"| {m} | {s} | {p[4]:.3f} [{p[5]:.3f}, {p[6]:.3f}] | {q[4]:.3f} [{q[5]:.3f}, {q[6]:.3f}] | {p[4] / q[4]:.2f} | "
                          f"{p[8]:.2f} [{p[9]:.2f}, {p[10]:.2f}] | {q[8]:.2f} [{q[9]:.2f}, {q[10]:.2f}] |")
    open(f"{a.out}/tables.md", "w").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
