"""R2b: paired comparison of fine-tuned checkpoints against base on the OOD-real test sets, for quantities compare_g2.py does not cover:
P(scene reported 3D) POOLED over s > 0 (GT relief >= 0.02, near-planar rule of the OOD-real sets), and the same per s level.
Same recipe as compare_g2.py: q > 0.5 = reported 3D, difference ft - base, paired bootstrap over physical scenes (harness_report.scene_of; the same
resampled groups for both models, 2000 resamples, seed 0); relief mask from the base report. Prints (all items, no relief rule) are
covered by the same code (cls print). Cells: pooled over a list of s levels, e.g. 'pos' = every s > 0.

usage: python3 r2b_pooled.py base.json name=ft.json [name=ft2.json ...] [--sets oodtum oodeth] [--out out.json]
"""
import argparse, json
import numpy as np
from harness_report import scene_of

CELLS = [("scene", "pos"), ("scene", 0.0), ("scene", 0.01), ("scene", 0.02), ("scene", 0.04), ("scene", 0.08), ("scene", 0.16), ("scene", 0.32),
         ("print", 0.08), ("print", 0.16), ("print", "hi")]          # hi = pooled over s >= 0.04


def levels_of(rows, spec):
    keys = sorted({k for it in rows.values() for k in it}, key=float)
    if spec == "pos":
        return [k for k in keys if float(k) > 0]
    if spec == "hi":
        return [k for k in keys if float(k) >= 0.04]
    return [k for k in keys if abs(float(k) - spec) < 1e-9]


def paired(rb, rf, rel, cls, spec, min_relief=0.02, n_boot=2000, seed=0):
    ks = levels_of(rb, spec)
    ent = [(i, k) for i in sorted(rb) if i in rf for k in ks if k in rb[i] and k in rf[i] and cls in rb[i][k] and cls in rf[i][k]]
    if cls == "scene":
        ent = [(i, k) for i, k in ent if rel[i][k] >= min_relief]
    ent = [(i, k) for i, k in ent if np.isfinite(rb[i][k][cls]) and np.isfinite(rf[i][k][cls])]
    if not ent:
        return None
    b = np.array([rb[i][k][cls] > 0.5 for i, k in ent], float); f = np.array([rf[i][k][cls] > 0.5 for i, k in ent], float)
    scenes = sorted({scene_of(i) for i, _ in ent}); cid = np.array([scenes.index(scene_of(i)) for i, _ in ent]); C = len(scenes)
    n_c = np.bincount(cid, minlength=C).astype(float)
    sb = np.bincount(cid, weights=b, minlength=C); sf = np.bincount(cid, weights=f, minlength=C)
    draws = np.random.default_rng(seed).integers(0, C, size=(n_boot, C))
    N = n_c[draws].sum(1); D = (sf[draws].sum(1) - sb[draws].sum(1)) / np.maximum(N, 1)
    lo, hi = np.percentile(D[N > 0], [2.5, 97.5])
    return {"n": len(ent), "n_scenes": C, "p_base": float(b.mean()), "p_ft": float(f.mean()), "diff": float(f.mean() - b.mean()),
            "ci95": [float(lo), float(hi)], "significant": bool(hi < 0 or lo > 0)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base"); ap.add_argument("ft", nargs="+", help="name=report.json")
    ap.add_argument("--sets", nargs="+", default=["oodtum", "oodeth"]); ap.add_argument("--out", default=None)
    a = ap.parse_args()
    base = json.load(open(a.base)); out = {}
    for spec in a.ft:
        name, path = spec.split("=", 1); ft = json.load(open(path))
        for st in a.sets:
            rb, rf, rel = base[f"f1_{st}_rows"], ft[f"f1_{st}_rows"], base[f"f1_{st}_relief"]
            for cls, lv in CELLS:
                r = paired(rb, rf, rel, cls, lv)
                if r:
                    out[f"{st}|{cls}|{lv}|{name}"] = r
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)
    for k, v in out.items():
        print(f"{k:34s} n={v['n']:5d}/{v['n_scenes']:2d}sc  base {v['p_base']:.3f} -> ft {v['p_ft']:.3f}  diff {v['diff']:+.3f} [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}]{' *' if v['significant'] else ''}")


if __name__ == "__main__":
    main()
