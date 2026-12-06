"""Frame-level difference between the two members of every twin pair (for the D5 consistency rule:
pairs whose two sequences are identical are never supervised apart, g = 0).

Per pair: max and mean |scene - print| over all frames and pixels (uint8 units) and the fraction of
pixels that differ at all. The identity decision is made on these numbers, not on s; the tolerance
is chosen where the s = 0 pairs (identical by construction up to rasterisation noise) separate from
the s = 0.01 pairs, and reported with both distributions.
"""
import argparse, glob, json, os
from multiprocessing import Pool
import numpy as np
import cv2


def diff(row):
    a = [cv2.imread(f) for f in sorted(glob.glob(os.path.join(row["scene_dir"], "[0-9][0-9].png")))]
    b = [cv2.imread(f) for f in sorted(glob.glob(os.path.join(row["print_dir"], "[0-9][0-9].png")))]
    d = np.stack([np.abs(x.astype(np.int16) - y.astype(np.int16)) for x, y in zip(a, b)])
    return {"tag": row["tag"], "s": row["s"], "volume": row["volume"], "max_abs": int(d.max()), "mean_abs": float(d.mean()),
            "frac_px_diff": float((d.max(-1) > 0).mean())}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="twin type root (with index_*.jsonl)")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    rows = [json.loads(l) for f in sorted(glob.glob(os.path.join(a.root, "index_*.jsonl"))) for l in open(f) if l.strip()]
    with Pool(a.workers) as p:
        out = p.map(diff, rows, chunksize=16)
    with open(os.path.join(a.root, "pair_diff.jsonl"), "w") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")
    for s in sorted({r["s"] for r in out}):
        m = np.array([r["mean_abs"] for r in out if r["s"] == s]); mx = np.array([r["max_abs"] for r in out if r["s"] == s])
        print(f"s={s:.2f} n={len(m)} mean_abs: min {m.min():.4f} median {np.median(m):.4f} max {m.max():.4f} | max_abs: median {np.median(mx):.0f} max {mx.max()}")
