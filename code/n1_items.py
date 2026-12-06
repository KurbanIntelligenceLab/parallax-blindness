"""N1/N2 items: real-frame twins of OOD v2 (processed copy f1_ood_v2_rn, TUM + ETH3D, 4-frame windows), the twins behind
the paper's Tables 1-3. One item = a twin pair (print twin + scene twin of the same window, same cameras).

Kept pairs: s in {0.01, 0.02, 0.04, 0.08, 0.16}, the pair's GT scene relief >= 0.02 (the house definition of a 3D scene,
rigor_tables.is_scene), both twins in the base VGGT harness report. Split by physical scene (ood_scenes.py, P2 split): dev =
tum-fr1-desk, tum-fr2-coke, tum-fr3-cabinet, eth-cables, eth-table, eth-sfmlabroom; test = every other scene. Seeded random
subset of at most --n_test (test) / --n_dev (dev) pairs per dataset x s (seed 0), so every model runs on the same items.
Writes <out>/{test,dev}_pairs.json (rows: set, item, s, rel, scene) and <out>/{test,dev,all}_seqs.txt (one sequence dir per
line, print and scene twin of every pair).
Usage: n1_items.py --report REPORT_V3_VGGT.json --stim $R/stimuli/f1_ood_v2_rn --out DIR [--n_test 120 --n_dev 20]"""
import argparse, json, os
import numpy as np
from ood_scenes import ood_scene

DEV = {"tum-fr1-desk", "tum-fr2-coke", "tum-fr3-cabinet", "eth-cables", "eth-table", "eth-sfmlabroom"}
S_LEVELS = (0.01, 0.02, 0.04, 0.08, 0.16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", required=True); ap.add_argument("--stim", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--n_test", type=int, default=120); ap.add_argument("--n_dev", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rep = json.load(open(a.report))
    rng = np.random.default_rng(a.seed)
    out = {"test": [], "dev": []}
    for st in ("oodtum", "oodeth"):
        rows, rel = rep[f"f1_{st}_rows"], rep[f"f1_{st}_relief"]
        for s in S_LEVELS:
            cand = {"test": [], "dev": []}
            for item in sorted(rows):
                key = next((k for k in rows[item] if abs(float(k) - s) < 1e-9), None)
                if key is None or not {"print", "scene"} <= set(rows[item][key]) or rel[item][key] < 0.02:
                    continue
                sc = ood_scene(item.rsplit("_", 1)[0])
                if not all(os.path.isdir(f"{a.stim}/traj/{c}/s{s:.4f}/{item}") for c in ("print", "scene")):
                    continue
                cand["dev" if sc in DEV else "test"].append({"set": st, "item": item, "s": s, "rel": float(rel[item][key]), "scene": sc})
            for sp, n in (("test", a.n_test), ("dev", a.n_dev)):
                c = cand[sp]
                pick = sorted(rng.choice(len(c), min(n, len(c)), replace=False)) if c else []
                out[sp] += [c[i] for i in pick]
                print(f"{st} s={s} {sp}: {len(pick)} of {len(c)} pairs, {len({c[i]['scene'] for i in pick})} scenes")
    os.makedirs(a.out, exist_ok=True)
    allseq = []
    for sp in ("test", "dev"):
        json.dump(out[sp], open(f"{a.out}/{sp}_pairs.json", "w"), indent=0)
        seqs = [f"{a.stim}/traj/{c}/s{r['s']:.4f}/{r['item']}" for r in out[sp] for c in ("print", "scene")]
        open(f"{a.out}/{sp}_seqs.txt", "w").write("\n".join(seqs) + "\n"); allseq += seqs
    open(f"{a.out}/all_seqs.txt", "w").write("\n".join(allseq) + "\n")
    print(f"pairs: test {len(out['test'])}, dev {len(out['dev'])}; sequences {len(allseq)}")


if __name__ == "__main__":
    main()
