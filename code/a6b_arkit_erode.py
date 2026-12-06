"""A6b sensitivity: relief of the base VGGT depth inside the TV mask when the mask is shrunk (the box face is only an approximation of the screen:
it may include bezel, stand or wall, and a depth map blurs across the TV edge, so an edge-dominated plane residual inflates r).
Per radius (px at the 518 grid) of erosion: median r inside the eroded mask, P(r > 0.01), number of windows with >= 400 mask pixels left.
Usage: a6b_arkit_erode.py --root $AB --run $AB/outputs/sq_00,$AB/outputs/sq_01 --variant sq --n 800 --json out.json"""
import argparse, json, os
import numpy as np
import cv2
from a6_common import relief, seq_key


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True); ap.add_argument("--run", required=True); ap.add_argument("--variant", default="sq")
    ap.add_argument("--n", type=int, default=800); ap.add_argument("--json", required=True)
    a = ap.parse_args()
    runs = a.run.split(",")
    lst = [l.strip() for l in open(os.path.join(a.root, "lists", f"ark_{a.variant}.txt")) if l.strip()]
    rng = np.random.default_rng(0)
    lst = [lst[i] for i in sorted(rng.choice(len(lst), min(a.n, len(lst)), replace=False))]
    radii = [0, 6, 12, 18, 24]
    out = []
    for sd in lst:
        k = seq_key(sd)
        run = next((r for r in runs if os.path.exists(os.path.join(r, "base", "vggt", k + ".npz"))), None)
        if run is None:
            continue
        pred = np.load(os.path.join(run, "base", "vggt", k + ".npz"), allow_pickle=True)["depth_z"][0].astype(np.float64)
        mask = np.load(os.path.join(sd, "gt.npz"))["mask"]
        if mask.shape != pred.shape:
            mask = cv2.resize(mask.astype(np.uint8), pred.shape[::-1], interpolation=cv2.INTER_NEAREST) > 0
        meta = json.load(open(os.path.join(sd, "meta.json")))
        row = {"name": os.path.basename(sd), "scene": meta["scene"], "level": meta["level"], "mask_px": int(mask.sum())}
        for r in radii:
            m = mask if r == 0 else cv2.erode(mask.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))) > 0
            row[f"n{r}"] = int(m.sum())
            row[f"r{r}"] = relief(pred, None, m)[0] if m.sum() >= 400 else float("nan")
        out.append(row)
    print(f"windows {len(out)} (sample of {a.n})")
    for r in radii:
        v = np.array([x[f"r{r}"] for x in out]); ok = ~np.isnan(v)
        print(f"erosion {r:2d} px: windows with >= 400 px {int(ok.sum()):4d}; r median {np.median(v[ok]):.4f}, P(r > 0.01) {np.mean(v[ok] > 0.01):.2f}, P(r > 0.02) {np.mean(v[ok] > 0.02):.2f}")
    json.dump(out, open(a.json, "w"))


if __name__ == "__main__":
    main()
