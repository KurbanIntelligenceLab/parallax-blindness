"""P4: is the best reference predictable from GT geometry? Per item with GT depth: GT co-visibility centrality of every
view (sum of GT overlaps with the other views, both directions, p2b_geom.pair_parallax, occlusion-checked) and GT
camera-centre medoid score; per-item Spearman with reference quality (-recon overall) and P(pick in top third).
Usage: p4_gtcent.py --items F.json [...] --rows rows_M.jsonl [...] --out FILE.json [--workers 16]
"""
import argparse, json
from multiprocessing import Pool
import numpy as np
from scipy.stats import spearmanr

import p2b_geom as G
from p4_eval import load_gt


def gt_scores(it):
    Dg, Kg, Eg = load_gt(it)
    S = len(Dg)
    O = np.zeros((S, S))
    for i in range(S):
        for j in range(S):
            if i != j:
                O[i, j] = np.nan_to_num(G.pair_parallax(Dg[i], Kg[i], Eg[i], Eg[j], Dg[j], Kg[j], step=8)[1])
    c = np.stack([-e[:3, :3].T @ e[:3, 3] for e in Eg])
    dd = np.linalg.norm(c[:, None] - c[None], axis=-1)
    return it["id"], {"gt_cov": (O + O.T).sum(1).tolist(),
                      "gt_camc": (-np.nanmedian(np.where(np.eye(S, dtype=bool), np.nan, dd), axis=1)).tolist()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", nargs="+", required=True); ap.add_argument("--rows", nargs="+", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    items = [it for f in a.items for it in json.load(open(f)) if it.get("depth") is not None]
    with Pool(a.workers) as p:
        sc = dict(p.map(gt_scores, items))
    json.dump(sc, open(a.out, "w"))
    for f in a.rows:
        rows = [json.loads(l) for l in open(f)]
        by = {}
        for r in rows:
            if r["id"] not in sc or r["S"] < 4:
                continue
            q = -np.array(r["per_ref"]["overall"])
            top = q >= np.sort(q)[::-1][max(len(q) // 3 - 1, 0)]
            b = f"{r['bench']}_{r['setting']}"
            for k, v in sc[r["id"]].items():
                by.setdefault((b, k), []).append((spearmanr(v, q)[0], float(top[int(np.argmax(v))])))
        print(f"\n{f}")
        for (b, k), v in sorted(by.items()):
            v = np.array(v)
            print(f"  {b:16s} {k:8s} Spearman {np.nanmean(v[:, 0]):+.3f}  P(top third) {v[:, 1].mean():.2f}  n={len(v)}")


if __name__ == "__main__":
    main()
