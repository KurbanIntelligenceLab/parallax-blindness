"""Stratified subsample of the Table 3 windows (OOD v2 test, processed copy, DUSt3R rows of rigor_extract) for the Test3R baseline.

Strata: set (oodtum, oodeth) x s (0.04, 0.08, 0.16). In each stratum, --n_pairs items are drawn at random (seed --seed) among the items
that have both a print and a scene row; both windows of a drawn item enter (prints and scenes paired). Scenes with GT relief < 0.02
stay in the list but, as in Table 3, count only on the print side. Rotation-only control: --n_rot scene windows at s = 0 with GT
relief >= 0.02 per set, drawn the same way. The window list is written in a seeded random order (so a partial run covers every stratum)
with the print and scene of one item next to each other.
Outputs: <out>/sample.json (windows with set, item, s, cls, rel, scene cluster, stratum) and <out>/windows.txt (cluster seq_dirs).
Usage: tta_test3r_sample.py --table test_dust3r.npz --report report_v3_dust3r.json --out DIR [--n_pairs 100] [--n_rot 50] [--seed 0]"""
import argparse, json, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rigor_tables import load_table

LEVELS = (0.04, 0.08, 0.16)
SETS = ("oodtum", "oodeth")


def draw(T, n_pairs, n_rot, seed):
    rng = np.random.default_rng(seed)
    idx = {(str(T["set"][i]), str(T["item"][i]), round(float(T["s"][i]), 4), str(T["cls"][i])): i for i in range(T["n"])}
    W, units = [], []
    for st in SETS:
        for s in LEVELS:
            items = sorted({k[1] for k in idx if k[0] == st and k[2] == s and (st, k[1], s, "print") in idx and (st, k[1], s, "scene") in idx})
            pick = rng.choice(len(items), size=min(n_pairs, len(items)), replace=False)
            for p in sorted(pick):
                units.append([idx[(st, items[p], s, c)] for c in ("print", "scene")] + [f"{st}_s{s}"])
        rot = sorted(k[1] for k in idx if k[0] == st and k[2] == 0.0 and k[3] == "scene" and T["rel"][idx[k]] >= 0.02)
        pick = rng.choice(len(rot), size=min(n_rot, len(rot)), replace=False)
        for p in sorted(pick):
            units.append([idx[(st, rot[p], 0.0, "scene")], f"{st}_rot"])
    for u in rng.permutation(len(units)):
        for i in units[u][:-1]:
            W.append({"seq_dir": str(T["seq_dir"][i]), "set": str(T["set"][i]), "item": str(T["item"][i]), "s": float(T["s"][i]),
                      "cls": str(T["cls"][i]), "rel": float(T["rel"][i]), "scene": str(T["scene"][i]), "rec": str(T["rec"][i]),
                      "stratum": units[u][-1], "row": int(i)})
    return W


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", required=True); ap.add_argument("--report", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--n_pairs", type=int, default=100); ap.add_argument("--n_rot", type=int, default=50); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    T = load_table(a.table, a.report)
    W = draw(T, a.n_pairs, a.n_rot, a.seed)
    os.makedirs(a.out, exist_ok=True)
    json.dump({"n_pairs": a.n_pairs, "n_rot": a.n_rot, "seed": a.seed, "levels": LEVELS, "windows": W}, open(f"{a.out}/sample.json", "w"), indent=0)
    open(f"{a.out}/windows.txt", "w").write("".join(w["seq_dir"] + "\n" for w in W))
    from collections import Counter
    c = Counter((w["stratum"], w["cls"]) for w in W)
    for k in sorted(c):
        print(k, c[k])
    for st in SETS:
        sub = [w for w in W if w["set"] == st]
        print(st, "windows", len(sub), "physical scenes", len({w["scene"] for w in sub}),
              "scene windows rel>=0.02 at s>0", sum(1 for w in sub if w["cls"] == "scene" and w["s"] > 0 and w["rel"] >= 0.02))
    print("total windows", len(W))


if __name__ == "__main__":
    main()
