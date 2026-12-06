"""Held-out F1 v2 source frames: convert Hypersim trajectory frames of the EVAL volumes to the npz
format of hypersim_fetch.py (rgb, planar z, K), for gen_f1_set.py (pilot generator, unchanged).

Per eval-volume scene: up to --per_scene usable frames at evenly spread positions of the usable
frame list (same filters as the twin generator: rgb mean > 20, std > 10, median z > 0.5 m, valid
depth >= 98%, not excluded in the split csv). Frames already used by the pilot F1 set are skipped.
"""
import argparse, glob, json, os
import numpy as np
import cv2
from gen_twins import good_frames, load_excluded

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--traj_root", required=True)
    ap.add_argument("--scenes", required=True, help="eval-volume scene list")
    ap.add_argument("--split_csv", required=True)
    ap.add_argument("--pilot_frames", required=True, help="dir of the pilot npz frames (their ids are skipped)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--per_scene", type=int, default=2)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    ex = load_excluded(a.split_csv)
    pilot = {os.path.basename(f)[:-4] for f in glob.glob(os.path.join(a.pilot_frames, "*.npz"))}
    n = 0
    for sc in [l.strip() for l in open(a.scenes) if l.strip()]:
        sd = os.path.join(a.traj_root, sc)
        if not os.path.exists(os.path.join(sd, "cams.json")):
            print("MISSING", sc, flush=True); continue
        cams, good = good_frames(sd, ex)
        g = [f for f in sorted(good) if f"{sc}_{f:04d}" not in pilot]
        if not g:
            continue
        pick = sorted({g[int(round(x))] for x in np.linspace(0, len(g) - 1, a.per_scene + 2)[1:-1]})
        for fid in pick:
            rgb = cv2.cvtColor(cv2.imread(os.path.join(sd, f"frame.{fid:04d}.jpg")), cv2.COLOR_BGR2RGB)
            z = np.load(os.path.join(sd, f"frame.{fid:04d}.z.npy")).astype(np.float32)
            np.savez_compressed(os.path.join(a.out, f"{sc}_{fid:04d}.npz"), rgb=rgb, z=z, K=np.asarray(cams["K"]))
            n += 1
    print("frames:", n)
