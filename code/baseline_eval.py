"""Matched-protocol comparison of RBA-select with classical two-view model selection on the same evidence.

Every rule maps a sequence to "flat" (q := 0) or "keep the model" (base q). For each rule family, the threshold is
chosen on the dev set with the pre-registered scene criterion of RBA-select (ops/LOG.md, 23 Oct): scene P(3D) (GT
relief >= 0.02) may drop by at most 0.02 pooled over s > 0 and 0.05 at any s level with >= 30 scenes; among the
thresholds that pass, the one with the lowest print P(3D) pooled over s >= 0.04. The chosen threshold is applied once
to the test sets, and the whole test trade-off curve is saved too.

Classical statistics come from refine_ba.py's cls_stats (RAFT correspondences, the same points RBA-select fits),
taken at the frame with the largest pure-rotation misfit (the most translation evidence), and from the SIFT-based
classical_stats.jsonl. Each family runs with and without RBA-select's translation-evidence gate.
Usage: baseline_eval.py DEV_RAW DEV_REPORT DEV_SIFT TEST_RAW TEST_REPORT TEST_SIFT OUT_JSON"""
import glob, json, os, sys
from multiprocessing import Pool
import numpy as np
from ood_scenes import ood_scene

_G = None


def _one(f):
    rows, rel, sift = _G
    z = np.load(f, allow_pickle=True)
    sd = str(z["seq_dir"]).rstrip("/")
    item = os.path.basename(sd)
    sets = [st for st in rows if item in rows[st]]
    if not sets or "rba_hyp" not in z or "cls_stats" not in z:
        return None
    meta = json.load(open(sd + "/meta.json"))
    st = [s for s in sets if ("_raw" in s) == ("/f1_ood_v2_rn/" not in sd and "_rn/" not in sd)] or sets
    st = st[0]
    key = next((k for k in rows[st][item] if abs(float(k) - meta["s"]) < 1e-9), None)
    if key is None or meta["cls"] not in rows[st][item][key]:
        return None
    rot = z["rba_info"][:, 1]; kk = int(np.argmax(rot)); cs = z["cls_stats"][kk]
    h = z["rba_hyp"]; rg = z["rba_regions"]; ok = rg[:, 1] >= 100
    return dict(set=st, item=item, scene=ood_scene(item.rsplit("_", 1)[0]), s=float(key), cls=meta["cls"],
                q=float(rows[st][item][key][meta["cls"]]), rel=float(rel[st][item][key]), gate=int(z["rba_gate"]),
                lr0=float(h[5]), lrm=float(h[6]), rot=float(rot.max()), rmax=float(np.max(rg[ok, 0])) if ok.any() else float("nan"),
                rH=float(cs[0]), rF=float(cs[1]), orbRH=float(cs[2]), gric=float(cs[3]), HE=float(cs[4]), opf=float(cs[5]),
                sift=float(sift.get(sd, float("nan"))))


def load(raw, report, sift_path):
    global _G
    rep = json.load(open(report))
    rows = {k[3:-5]: rep[k] for k in rep if k.startswith("f1_ood") and k.endswith("_rows")}
    rel = {k: rep[f"f1_{k}_relief"] for k in rows}
    sift = {}
    for l in open(sift_path):
        j = json.loads(l); sift[j["seq_dir"].rstrip("/")] = float("nan") if j["off_plane"] is None else float(j["off_plane"])
    _G = (rows, rel, sift)
    with Pool(int(os.environ.get("SLURM_CPUS_PER_TASK", "8"))) as pool:
        return [r for r in pool.map(_one, glob.glob(raw + "/*.npz"), chunksize=64) if r is not None]


def finite(x):
    return x == x


# rule families: name -> (statistic, direction "flat when stat > t" (+1) or "< t" (-1), threshold grid)
FAM = {
    "gric": (lambda r: r["gric"], -1, [-2, -1, -0.5, -0.2, -0.1, -0.05, 0, 0.05, 0.1, 0.2, 0.5, 1, 2]),
    "orb_RH": (lambda r: r["orbRH"], +1, [0.3, 0.4, 0.45, 0.5, 0.55, 0.6, 0.7, 0.8, 0.9, 0.95]),
    "colmap_HE": (lambda r: r["HE"], +1, [0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.98, 1.0]),
    "h_inliers": (lambda r: r["rH"], +1, [0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.98, 0.99]),
    "offplane_raft": (lambda r: r["opf"], -1, [0.01, 0.02, 0.05, 0.08, 0.1, 0.1259, 0.15, 0.2, 0.3, 0.5]),
    "offplane_sift": (lambda r: r["sift"], -1, [0.01, 0.02, 0.05, 0.08, 0.1, 0.1259, 0.15, 0.2, 0.3, 0.5]),
    "rba_lr_single": (lambda r: r["lr0"] if r["lr0"] >= r["lrm"] else -1e30, +1, [0, 100, 1000, 2000, 5000, 10000, 1e5]),
}


def rule(fam, t, gated):
    stat, sign, _ = FAM[fam]
    def f(r):
        v = stat(r)
        if not finite(v):
            return False
        fire = v > t if sign > 0 else v < t
        return bool(fire and (r["gate"] or not gated))
    return f


def final_rule(r):
    return bool(r["gate"] and r["lr0"] > 5000 and r["lr0"] >= r["lrm"] and finite(r["rmax"]) and r["rmax"] < 0.3)


def evaluate(R, fn):
    sw = np.array([fn(r) for r in R]); q3 = np.array([(0.0 if w else r["q"]) > 0.5 for r, w in zip(R, sw)])
    b3 = np.array([r["q"] > 0.5 for r in R])
    s = np.array([r["s"] for r in R]); pr = np.array([r["cls"] == "print" for r in R]); sc = np.array([r["cls"] == "scene" and r["rel"] >= 0.02 for r in R])
    pos = sorted({x for x in s if x > 0})
    drops = [(b3[(s == x) & sc].mean() - q3[(s == x) & sc].mean(), ((s == x) & sc).sum()) for x in pos if ((s == x) & sc).any()]
    pooled = sum(d * n for d, n in drops) / max(sum(n for _, n in drops), 1)
    worst = max([d for d, n in drops if n >= 30] or [0.0])
    hi = (s >= 0.04) & pr
    per_s = {str(x): [float(q3[(s == x) & pr].mean()) if ((s == x) & pr).any() else None,
                      float(q3[(s == x) & sc].mean()) if ((s == x) & sc).any() else None] for x in sorted(set(s))}
    return {"scene_drop_pooled": float(pooled), "scene_drop_worst": float(worst), "print_p3d_s>=0.04": float(q3[hi].mean()) if hi.any() else None,
            "switch_rate_print": float(sw[pr].mean()) if pr.any() else None, "switch_rate_scene": float(sw[sc].mean()) if sc.any() else None, "per_s": per_s}, q3


def paired(R, qa, qb, mask):
    scenes = sorted({r["scene"] for r in R}); C = len(scenes); cid = np.array([scenes.index(r["scene"]) for r in R])
    m = np.array(mask); rng = np.random.default_rng(0); draws = rng.integers(0, C, size=(2000, C))
    n_c = np.bincount(cid[m], minlength=C).astype(float); sa = np.bincount(cid[m], weights=qa[m].astype(float), minlength=C)
    sb = np.bincount(cid[m], weights=qb[m].astype(float), minlength=C)
    N = n_c[draws].sum(1); D = (sa[draws].sum(1) - sb[draws].sum(1)) / np.maximum(N, 1)
    lo, hi = np.percentile(D[N > 0], [2.5, 97.5])
    return {"a": float(qa[m].mean()), "b": float(qb[m].mean()), "diff": float(qa[m].mean() - qb[m].mean()), "ci": [float(lo), float(hi)]}


def main():
    dev_raw, dev_rep, dev_sift, test_raw, test_rep, test_sift, out = sys.argv[1:8]
    dev = load(dev_raw, dev_rep, dev_sift); test = load(test_raw, test_rep, test_sift)
    print(f"[baseline_eval] dev items {len(dev)}, test items {len(test)}", flush=True)
    res = {"dev_n": len(dev), "test_n": len(test), "families": {}}
    test_sets = sorted({r["set"] for r in test})
    final_q = {st: evaluate([r for r in test if r["set"] == st], final_rule) for st in test_sets}
    res["rba_select_final"] = {st: v[0] for st, v in final_q.items()}
    for fam in FAM:
        for gated in (True, False):
            name = f"{fam}{'+gate' if gated else ''}"
            curve_dev = [(t, evaluate(dev, rule(fam, t, gated))[0]) for t in FAM[fam][2]]
            ok = [(t, e) for t, e in curve_dev if e["scene_drop_pooled"] <= 0.02 and e["scene_drop_worst"] <= 0.05 and e["print_p3d_s>=0.04"] is not None]
            pick = min(ok, key=lambda te: te[1]["print_p3d_s>=0.04"])[0] if ok else None
            entry = {"dev_pick": pick, "dev_at_pick": dict(curve_dev)[pick] if pick is not None else None, "test": {}}
            for st in test_sets:
                Rs = [r for r in test if r["set"] == st]
                curve = {str(t): {k: v for k, v in evaluate(Rs, rule(fam, t, gated))[0].items() if k != "per_s"} for t in FAM[fam][2]}
                at = None
                if pick is not None:
                    e, q3 = evaluate(Rs, rule(fam, pick, gated)); at = e
                    fq = final_q[st][1]
                    hi = [r["cls"] == "print" and r["s"] >= 0.04 for r in Rs]
                    sc = [r["cls"] == "scene" and r["s"] > 0 and r["rel"] >= 0.02 for r in Rs]
                    at["rba_minus_this_prints_s>=0.04"] = paired(Rs, fq, q3, hi)
                    at["rba_minus_this_scenes_s>0"] = paired(Rs, fq, q3, sc)
                entry["test"][st] = {"at_pick": at, "curve": curve}
            res["families"][name] = entry
            line = f"{name:22s} dev pick {pick}"
            for st in test_sets:
                a = entry["test"][st]["at_pick"]
                if a:
                    d = a["rba_minus_this_prints_s>=0.04"]
                    line += f" | {st}: prints {a['print_p3d_s>=0.04']:.3f} scene -{a['scene_drop_pooled']:.3f} RBA-this {d['diff']:+.3f} [{d['ci'][0]:+.3f},{d['ci'][1]:+.3f}]"
            print(line, flush=True)
    for st in test_sets:
        e = res["rba_select_final"][st]
        print(f"RBA-select final {st}: prints {e['print_p3d_s>=0.04']:.3f} scene -{e['scene_drop_pooled']:.3f}", flush=True)
    json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    main()
