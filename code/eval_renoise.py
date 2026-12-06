"""Eval-side correlated-noise fix (advisor 07:53, item 3): copy an F1-style twin list with every frame of BOTH
classes passed through photo_aug.eval_denoise_renoise (mild non-local-means denoise h = 2 + fresh noise 2/255, locked 21 Oct;
seeded per sequence), so the print's repeated source-noise pattern is replaced by independent noise.
GT depth and meta are copied unchanged. Writes <out>/<same relative layout> and <out>/list_f1.txt."""
import argparse, glob, json, os, shutil, zlib
from multiprocessing import Pool
import numpy as np
import cv2
from photo_aug import eval_denoise_renoise


def do(args):
    sd, src_root, out_root, h, sigma = args
    dst = os.path.join(out_root, os.path.relpath(sd, src_root))
    os.makedirs(dst, exist_ok=True)
    rng = np.random.default_rng(zlib.crc32(sd.encode()))
    for f in sorted(glob.glob(os.path.join(sd, "[0-9][0-9].png"))):
        cv2.imwrite(os.path.join(dst, os.path.basename(f)), eval_denoise_renoise(cv2.imread(f), rng, sigma / 255, h))
    for f in ["gt_depth.npz", "meta.json"]:
        shutil.copy(os.path.join(sd, f), os.path.join(dst, f))
    return dst


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", required=True); ap.add_argument("--src_root", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--h", type=float, default=2, help="NL-means strength (0: no denoise); locked 21 Oct: 2")
    ap.add_argument("--sigma", type=float, default=2, help="fresh noise sigma in 1/255 units")
    a = ap.parse_args()
    seqs = [l.strip() for l in open(a.list) if l.strip()]
    with Pool(a.workers) as p:
        out = p.map(do, [(s, a.src_root, a.out, a.h, a.sigma) for s in seqs], chunksize=8)
    open(os.path.join(a.out, os.path.basename(a.list)), "w").write("\n".join(out) + "\n")
    print(len(out), "sequences")
