"""S7, part 1 (no new fits): translation evidence vs s from the decision-free RBA-select runs on the processed OOD sets.

Per sequence (ooddev; OOD v2 TUM and ETH3D): refine_ba's evidence statistic (the best pure rotation with a free focal,
median px misfit, max over frames), the joint fit's per-frame error, the gate, LR0 / LR-1, the 3x3 region gains and the
frozen rule (ops/LOG.md, 23 Oct 03:30: gate, LR0 > 5000 >= LR-1 ordering, every region with >= 100 points below 0.3).
GT side, from the twin's meta.json: the translational flow scale f_gt * |C_last| / z_med = f_gt * s_achieved (px at the
last frame for a point at the median depth) and the rotational flow f_gt * angle(R_last); rotation misfit / translational
flow is the share of the translation that a rotation cannot mimic. RBA camera error vs GT from ra_pose_err (prints: GT
exact by construction; scenes: real frames with mocap / ETH3D poses). Classical two-view statistics on the same RAFT
points (cls_stats, frame with the largest rotation misfit, as baseline_eval.py) and the SIFT off-plane fraction.
Tables per set, s and class (prints; scenes with GT relief >= 0.02): misfit, gate and switch rates, P(3D); and the
discriminability of each statistic (AUROC print vs scene, d' = sqrt(2) Phi^-1(AUROC), the T5c convention) next to the
rule's switch rates ("discriminability vs certifiability"). Scene-cluster bootstrap (ood_scenes.ood_scene).
Usage: s7_fields.py --out OUT_PREFIX  (writes OUT_PREFIX_recs.json and OUT_PREFIX_tables.json)"""
import argparse, glob, json, os
from multiprocessing import Pool
import numpy as np
from ood_scenes import ood_scene
from score import auc, dprime_from_auc

S = "<scratch_root>"; R = "<project_root>"
_G = None


def final_rule(r):
    return bool(r["gate"] and r["lr0"] > 5000 and r["lr0"] >= r["lrm"] and r["rmax"] == r["rmax"] and r["rmax"] < 0.3)


def _one(f):
    rows, rel, sift = _G
    z = np.load(f, allow_pickle=True)
    if "rba_hyp" not in z or "rba_info" not in z:
        return None
    sd = str(z["seq_dir"]).rstrip("/")
    item = os.path.basename(sd); rec = item.rsplit("_", 1)[0]
    st = "ooddev" if "/f1_ooddev" in sd else "ood" + ("tum" if item.startswith("tum-") else "eth")
    if st not in rows or item not in rows[st]:
        return None
    meta = json.load(open(sd + "/meta.json"))
    key = next((k for k in rows[st][item] if abs(float(k) - meta["s"]) < 1e-9), None)
    if key is None or meta["cls"] not in rows[st][item][key]:
        return None
    info, h, rg = z["rba_info"], z["rba_hyp"], z["rba_regions"]; ok = rg[:, 1] >= 100
    rot = info[:, 1]; kk = int(np.argmax(rot)); cs = z["cls_stats"]
    wm = float(z["res_hw"][1]) if "res_hw" in z else float(z["res"])
    f0 = float(z["focal_px"][0]) * 518.0 / wm                       # OOD frames and VGGT grids are 518 x 518
    fg = float(meta["K"][0][0])
    Rl, tl = np.asarray(meta["cams"][-1]["R_cw"]), np.asarray(meta["cams"][-1]["t_cw"])
    ang = float(np.arccos(np.clip((np.trace(Rl) - 1) / 2, -1, 1)))
    pe = z["ra_pose_err"] if "ra_pose_err" in z else np.full((len(rot), 3), np.nan)
    return dict(set=st, item=item, rec=rec, scene=ood_scene(rec), s=float(key), s_ach=float(meta.get("s_achieved", meta["s"])),
                cls=meta["cls"], q=float(rows[st][item][key][meta["cls"]]), rel=float(rel[st][item][key]),
                gate=int(z["rba_gate"]), fit_ok=int(np.median(info[:, 2]) <= 1.5), evid=int(info[:, 3].max() > 0),
                lr0=float(h[5]), lrm=float(h[6]), sig=float(h[4]), rmax=float(np.max(rg[ok, 0])) if ok.any() else float("nan"),
                rot=float(rot.max()), rot_k=rot.tolist(), fit_k=info[:, 2].tolist(), flag=int(z["ra_flag"]),
                f_gt=fg, f0=f0, tflow=fg * float(np.linalg.norm(-Rl.T @ tl)) / float(meta["z_med"]), rflow=fg * ang,
                prot=float(pe[-1, 1]), ptdir=float(pe[-1, 2]),
                rH=float(cs[kk, 0]), rF=float(cs[kk, 1]), orbRH=float(cs[kk, 2]), gric=float(cs[kk, 3]), HE=float(cs[kk, 4]),
                opf=float(cs[kk, 5]), sift=float(sift.get(sd, float("nan"))))


def load(files, reports, sift_paths, workers):
    global _G
    rows, rel = {}, {}
    for p in reports:
        rep = json.load(open(p))
        for k in rep:
            if k.startswith("f1_ood") and k.endswith("_rows") and "_raw" not in k:
                rows[k[3:-5]] = rep[k]; rel[k[3:-5]] = rep[k[:-5] + "_relief"]
    sift = {}
    for sp in sift_paths:
        for l in open(sp):
            j = json.loads(l); sift[j["seq_dir"].rstrip("/")] = float("nan") if j["off_plane"] is None else float(j["off_plane"])
    _G = (rows, rel, sift)
    with Pool(workers) as pool:
        return [r for r in pool.map(_one, files, chunksize=32) if r is not None]


def cluster_rate(R_, vals, mask, B=2000, seed=0):
    """Mean of vals over mask with a scene-cluster percentile bootstrap CI."""
    m = np.asarray(mask, bool)
    if not m.any():
        return [None, None, None, 0]
    v = np.asarray(vals, float)
    scenes = sorted({r["scene"] for r, k in zip(R_, m) if k}); C = len(scenes); idx = {s: i for i, s in enumerate(scenes)}
    cid = np.array([idx[r["scene"]] for r, k in zip(R_, m) if k])
    n_c = np.bincount(cid, minlength=C).astype(float); s_c = np.bincount(cid, weights=v[m], minlength=C)
    d = np.random.default_rng(seed).integers(0, C, size=(B, C))
    est = s_c[d].sum(1) / np.maximum(n_c[d].sum(1), 1)
    lo, hi = np.percentile(est, [2.5, 97.5])
    return [float(v[m].mean()), float(lo), float(hi), int(m.sum())]


def cluster_auc(R_, stat, pos, neg, B=500, seed=0):
    """AUROC P(stat_pos > stat_neg) on finite values, d', NaN share, and a scene-cluster bootstrap CI of the AUROC."""
    x = np.asarray(stat, float); pos = np.asarray(pos, bool); neg = np.asarray(neg, bool)
    nan_share = float(np.mean(~np.isfinite(x[pos | neg]))) if (pos | neg).any() else None
    pf, nf = pos & np.isfinite(x), neg & np.isfinite(x)
    if pf.sum() < 5 or nf.sum() < 5:
        return {"auc": None, "dprime": None, "ci": [None, None], "n_pos": int(pf.sum()), "n_neg": int(nf.sum()), "nan_share": nan_share}
    a = auc(x[pf], x[nf])
    scenes = sorted({r["scene"] for r, k in zip(R_, pf | nf) if k}); C = len(scenes); idx = {s: i for i, s in enumerate(scenes)}
    cid = np.array([idx.get(r["scene"], -1) for r in R_])
    members = [np.nonzero((cid == c) & (pf | nf))[0] for c in range(C)]
    rng = np.random.default_rng(seed); boots = []
    for _ in range(B):
        sel = np.concatenate([members[c] for c in rng.integers(0, C, C)])
        p, n = sel[pf[sel]], sel[nf[sel]]
        if len(p) and len(n):
            boots.append(auc(x[p], x[n]))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"auc": a, "dprime": dprime_from_auc(a, int(pf.sum()), int(nf.sum())), "ci": [float(lo), float(hi)],
            "n_pos": int(pf.sum()), "n_neg": int(nf.sum()), "nan_share": nan_share}


def flag_rate_at_cost(stat, gate, mp, ms, m0, cost=0.025):
    """Print flag rate of 'stat >= t' (optionally only where the gate is open) at the per-s oracle threshold t that
    flags at most `cost` of the scenes (NaN = not flagged). An optimistic bound: t is chosen on the same items. Also the
    flag rate of the same rule on the pure-rotation (s = 0) scenes m0: a print and a rotating 3D scene both move by a
    homography, so a rule without translation evidence flags those too."""
    x = np.where(np.isfinite(stat), stat, -np.inf)
    if gate is not None:
        x = np.where(gate, x, -np.inf)
    xs, xp = np.sort(x[ms])[::-1], x[mp]
    k = int(np.floor(cost * len(xs)))                              # at most k scenes may reach the threshold
    t = xs[k] if k < len(xs) else -np.inf
    t = np.nextafter(t, np.inf)                                    # strictly above the (k+1)-th largest scene value
    if not np.isfinite(t):
        return {"print_flag": None, "scene_flag": None, "s0_scene_flag": None}
    return {"print_flag": float(np.mean(xp >= t)), "scene_flag": float(np.mean(x[ms] >= t)),
            "s0_scene_flag": float(np.mean(x[m0] >= t)) if m0.any() else None}


# statistics oriented so that larger = flatter (print-like)
STATS = {"orb_RH": lambda r: r["orbRH"], "gric_H-F": lambda r: -r["gric"], "offplane_raft": lambda r: -r["opf"],
         "colmap_HE": lambda r: r["HE"], "h_inliers": lambda r: r["rH"], "offplane_sift": lambda r: -r["sift"],
         "rba_LR0": lambda r: r["lr0"], "rba_-max_region_gain": lambda r: -r["rmax"] if r["rmax"] == r["rmax"] else float("nan")}


def tables(recs):
    groups = {"dev": ["ooddev"], "test": ["oodtum", "oodeth"], "test_tum": ["oodtum"], "test_eth": ["oodeth"]}
    out = {}
    for g, sets in groups.items():
        R_ = [r for r in recs if r["set"] in sets]
        if not R_:
            continue
        sw = np.array([final_rule(r) for r in R_], float)
        q3b = np.array([r["q"] > 0.5 for r in R_], float); q3f = np.where(sw > 0, 0.0, q3b)
        s = np.array([r["s"] for r in R_]); pr = np.array([r["cls"] == "print" for r in R_])
        sc = np.array([r["cls"] == "scene" and r["rel"] >= 0.02 for r in R_])
        col = lambda k: np.array([r[k] for r in R_], float)
        rot, tfl, rfl = col("rot"), col("tflow"), col("rflow")
        per_s = {}
        for x in sorted(set(s)):
            ent = {}
            for cname, cm in (("print", pr), ("scene", sc)):
                m = (s == x) & cm
                if not m.any():
                    continue
                ratio = rot[m] / np.maximum(tfl[m], 1e-9)
                ent[cname] = {
                    "n": int(m.sum()), "tflow_px_med": float(np.median(tfl[m])), "rflow_px_med": float(np.median(rfl[m])),
                    "rot_misfit_px": [float(np.median(rot[m])), float(np.percentile(rot[m], 25)), float(np.percentile(rot[m], 75))],
                    "misfit_over_tflow_med": float(np.median(ratio)) if x > 0 else None,
                    "frac_misfit_ge_0.8px": float(np.mean(rot[m] > 0.8)), "frac_misfit_ge_3px": float(np.mean(rot[m] >= 3)),
                    "evid_rate": float(col("evid")[m].mean()), "fit_ok_rate": float(col("fit_ok")[m].mean()),
                    "gate_rate": cluster_rate(R_, col("gate"), m), "switch_rate": cluster_rate(R_, sw, m),
                    "p3d_base": cluster_rate(R_, q3b, m), "p3d_final": cluster_rate(R_, q3f, m),
                    "lr0_med": float(np.nanmedian(col("lr0")[m])), "rmax_med": float(np.nanmedian(col("rmax")[m])),
                    "sigma_med": float(np.nanmedian(col("sig")[m])), "fit_err_med": float(np.nanmedian([np.median(r["fit_k"]) for r, k in zip(R_, m) if k])),
                    "pose_rot_err_deg_med": float(np.nanmedian(col("prot")[m])), "pose_tdir_err_deg_med": float(np.nanmedian(col("ptdir")[m])),
                    "f_gt_over_f0_med": float(np.median(col("f_gt")[m] / col("f0")[m]))}
            disc, cert = {}, {}
            mp, ms = (s == x) & pr, (s == x) & sc
            gt_ = np.array([bool(r["gate"]) for r in R_]); m0 = (s == 0) & sc
            for nm, fn in STATS.items():
                st = np.array([fn(r) for r in R_], float)
                disc[nm] = cluster_auc(R_, st, mp, ms)
                cert[nm] = {"no_gate": flag_rate_at_cost(st, None, mp, ms, m0), "with_gate": flag_rate_at_cost(st, gt_, mp, ms, m0)}
            ent["discriminability"] = disc
            ent["flag_at_2.5pct_scene_cost"] = cert
            per_s[str(x)] = ent
        out[g] = {"n": len(R_), "per_s": per_s}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev_raw", default=f"{S}/outputs/harness/rba_dev4_raw/vggt")
    ap.add_argument("--test_raw", default=f"{S}/outputs/harness/rba_sel4_raw/vggt")
    ap.add_argument("--dev_report", default=f"{S}/outputs/harness/base_dev/report_v3_vggt.json")
    ap.add_argument("--test_report", default=f"{S}/outputs/harness/base/report_v3_vggt.json")
    ap.add_argument("--dev_sift", default=f"{S}/stimuli/f1_ooddev_rn/classical_stats.jsonl")
    ap.add_argument("--test_sift", default=f"{R}/stimuli/f1_ood_v2_rn/classical_stats.jsonl")
    ap.add_argument("--out", required=True); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "8")))
    a = ap.parse_args()
    cache = a.out + "_recs.json"
    if os.path.exists(cache) and not a.limit:
        recs = json.load(open(cache))
    else:
        files = sorted(glob.glob(a.dev_raw + "/*f1_ooddev_rn*.npz")) + sorted(glob.glob(a.test_raw + "/*f1_ood_v2_rn*.npz"))
        if a.limit:
            files = files[::max(1, len(files) // a.limit)]
        recs = load(files, [a.dev_report, a.test_report], [a.dev_sift, a.test_sift], a.workers)
        json.dump(recs, open(cache, "w"))
    print(f"[s7_fields] records {len(recs)}: " + ", ".join(f"{st} {sum(r['set'] == st for r in recs)}" for st in ("ooddev", "oodtum", "oodeth")), flush=True)
    tab = tables(recs)
    json.dump(tab, open(a.out + "_tables.json", "w"), indent=1)
    for g, v in tab.items():
        print(f"== {g} (n={v['n']})")
        for x, e in v["per_s"].items():
            line = f"  s={x:6s}"
            for c in ("print", "scene"):
                if c in e:
                    t = e[c]
                    line += (f" | {c}: n={t['n']} tflow {t['tflow_px_med']:.1f}px misfit {t['rot_misfit_px'][0]:.2f}px "
                             f"gate {t['gate_rate'][0]:.2f} switch {t['switch_rate'][0]:.2f} p3d {t['p3d_base'][0]:.2f}->{t['p3d_final'][0]:.2f}")
            d = e["discriminability"]
            line += " | d' " + " ".join(f"{k}={d[k]['dprime']:.2f}" for k in d if d[k]["dprime"] is not None)
            print(line, flush=True)


if __name__ == "__main__":
    main()
