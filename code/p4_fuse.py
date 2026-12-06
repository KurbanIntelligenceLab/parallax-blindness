"""P4 (CPU): selectors and multi-reference fusion evaluated per item (reads p4_infer.py outputs).

Per item and model one row: sel {selector: chosen reference} for every p4_select selector, and fused {config: metrics}
with the p4_eval metrics (pose pair errors; recon / AbsRel on depth items). Fusion configs:
  f{K}_{sel}_{w}   runs = base run 0 + the top K-1 views of selector sel (excluding 0), weights w (uniform / conf)
  t{K}_{sel}_{w}   runs = the top K views of sel (anchor = the top view)
  fall_{w}         all S reference runs
Run-level selectors (row 'sel'): run_conf = the run with the highest mean non-reference confidence (needs all S runs);
run_cons = the medoid run (smallest summed disagreement with the others after Sim(3), p4_select.run_consistency; all S
runs); cons_g{K} = medoid among the top-K geo views' runs (K passes after the base pass); cons_bg{K} = medoid among
the base run and the top K-1 geo runs (K-1 extra passes).
Usage: p4_fuse.py --items F.json [...] --infer DIR --model M --out rows.jsonl [--workers 8] [--ks 2,3,4]
"""
import argparse, json, os
from multiprocessing import Pool
import numpy as np

import p2b_geom as G
import p4_select as PS
from p4_eval import item_points, recon, absrel, load_gt

FSEL = ("conf", "geo", "camc", "attnx14", "attnmx14", "da3")


def metrics(it, d, E, K, Dep, gt, GT):
    re, te = G.rel_pose_errors_np(E, gt)
    o = {"auc30": 100 * G.auc(re, te, 30), "auc5": 100 * G.auc(re, te, 5), "r_err": re.tolist(), "t_err": te.tolist()}
    if GT is not None:
        d2 = {"S": d["S"], "box": d["box"], "E": E[None], "K": K[None], "depth": Dep[None]}
        Gp, P, PD, GD = item_points(it, d2, 0, *GT, 2)
        o.update(recon(P, Gp, icp=(it["setting"] == "kf5"), icp_thr=(100.0 if it["bench"] == "dtu" else 0.1)))
        o["absrel"] = absrel(PD, GD)
    return o


def robust_item(args):
    """Robust fusion only (--robust): r{K}_geo = top-K geo runs; runs whose mean disagreement with the others exceeds
    1.5 x the median of those means are dropped; the medoid run is the alignment anchor; uniform weights."""
    it, path, ks = args
    d = dict(np.load(path, allow_pickle=True))
    S = int(d["S"]); gt = np.array(it["gt_w2c"])
    GT = load_gt(it) if it.get("depth") is not None else None
    sc = PS.scores(d)
    g = [int(i) for i in np.argsort(-sc["geo"], kind="stable")]
    row = {k: it[k] for k in ("id", "bench", "setting", "group")}
    row.update(S=S, sel={}, fused={})
    for K_ in ks:
        if K_ > S:
            continue
        cand = g[:K_]
        Dm = PS.run_consistency(d, cand)
        mean = Dm.sum(1) / max(K_ - 1, 1)
        mean = np.nan_to_num(mean, nan=np.inf)
        keep = [c for c, m in zip(cand, mean) if m <= 1.5 * np.median(mean)] if K_ > 2 else cand
        keep = keep or cand
        runs = sorted(keep, key=lambda c: mean[cand.index(c)])                 # medoid first = anchor
        E, K, Dep = PS.fuse(d, runs, "uniform")
        row["fused"][f"r{K_}_geo_u"] = {"runs": runs, **metrics(it, d, E, K, None if GT is None else Dep, gt, GT)}
    return row


def fuse_item(args):
    it, path, ks = args
    d = dict(np.load(path, allow_pickle=True))
    S = int(d["S"]); gt = np.array(it["gt_w2c"])
    GT = load_gt(it) if it.get("depth") is not None else None
    sc = PS.scores(d)
    row = {k: it[k] for k in ("id", "bench", "setting", "group")}
    row["S"] = S
    row["scores"] = {k: np.nan_to_num(v, nan=-1e9).tolist() for k, v in sc.items()}
    row["sel"] = {k: int(np.argmax(v)) for k, v in sc.items()}
    # run-level self-assessment (consensus / medoid of the reference runs; no GT)
    Dm = PS.run_consistency(d, list(range(S)))
    row["run_cons"] = Dm.tolist()
    row["run_conf"] = [PS.run_conf(d, r) for r in range(S)]
    row["sel"]["run_conf"] = int(np.argmax(row["run_conf"]))
    row["sel"]["run_cons"] = int(np.argmin(Dm.sum(1)))
    g = [int(i) for i in np.argsort(-sc["geo"], kind="stable")]
    for K_ in (2, 3, 4):
        for nm, cand in ((f"cons_g{K_}", g[:K_]), (f"cons_bg{K_}", [0] + [i for i in g if i != 0][:K_ - 1])):
            sub = Dm[np.ix_(cand, cand)]
            row["sel"][nm] = cand[int(np.argmin(sub.sum(1)))]
    fused = {}
    cfgs = []
    for sel in FSEL:
        if sel not in sc:
            continue
        order = [int(i) for i in np.argsort(-sc[sel], kind="stable")]
        for K_ in ks:
            if K_ > S:
                continue
            rest = [i for i in order if i != 0][:K_ - 1]
            cfgs.append((f"f{K_}_{sel}", [0] + rest))
            cfgs.append((f"t{K_}_{sel}", order[:K_]))
    cfgs.append(("fall", list(range(S))))
    seen = {}
    for name, runs in cfgs:
        for w in ("uniform", "conf"):
            key = (tuple(runs), w)
            if key not in seen:
                E, K, Dep = PS.fuse(d, runs, w)
                if GT is None:
                    Dep = None
                seen[key] = metrics(it, d, E, K, Dep, gt, GT)
            fused[f"{name}_{w[0]}"] = {"runs": runs, **seen[key]}
    row["fused"] = fused
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", nargs="+", required=True)
    ap.add_argument("--infer", required=True); ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--ks", default="2,3,4")
    ap.add_argument("--robust", action="store_true", help="only the robust r{K}_geo configs (robust_item)")
    a = ap.parse_args()
    ks = [int(k) for k in a.ks.split(",")]
    items = [it for f in a.items for it in json.load(open(f))]
    done = {json.loads(l)["id"] for l in open(a.out)} if os.path.exists(a.out) else set()
    todo = [(it, os.path.join(a.infer, a.model, it["id"] + ".npz"), ks) for it in items if it["id"] not in done]
    todo = [t for t in todo if os.path.exists(t[1])]
    print(f"[p4_fuse] {a.model}: {len(todo)} items", flush=True)
    with Pool(a.workers) as pool, open(a.out, "a") as f:
        for n, row in enumerate(pool.imap_unordered(robust_item if a.robust else fuse_item, todo)):
            row["model"] = a.model
            f.write(json.dumps(row) + "\n"); f.flush()
            if n % 20 == 0:
                print(f"  {n}/{len(todo)} {row['id']}", flush=True)


if __name__ == "__main__":
    main()
