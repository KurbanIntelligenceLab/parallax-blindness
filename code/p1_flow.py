"""P1: RAFT flow cache for real-scene windows (GPU), shared by every model and every correction variant.

For each window (V frames at the stimulus resolution) and each ordered pair (i, j), i != j: RAFT-large forward flow with
refine_mc.Flow's forward-backward consistency mask, sampled on a step-`step` grid of frame i. Saved per point: pixel
(x, y) in frame i, flow (dx, dy) (float16), the consistency flag and the image-gradient magnitude (refine_ra's texture
measure), so the solver can pick its own texture threshold and subsample.
Usage: p1_flow.py --list L --out_dir O [--step 4] [--pairs ref0|all|nbr:1+2+4] [--shard i --n_shards n]
"""
import argparse, os, time
import numpy as np
import torch, cv2
from refine_mc import Flow, load_frames
from p1_common import key_of


def grad_mag(img):
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
    return cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)) / 4.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", required=True); ap.add_argument("--out_dir", required=True)
    ap.add_argument("--step", type=int, default=4); ap.add_argument("--pairs", default="all")
    ap.add_argument("--res", type=int, default=0, help="resize frames to res x res (0: native)")
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--n_shards", type=int, default=1)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    seqs = [l.strip() for l in open(a.list) if l.strip()][a.shard::a.n_shards]
    flow = Flow("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    for i, sd in enumerate(seqs):
        of = os.path.join(a.out_dir, key_of(sd) + ".npz")
        if os.path.exists(of):
            continue
        ims = load_frames(sd, a.res) if a.res else load_frames(sd, None, hw=cv2.imread(os.path.join(sd, "00.png")).shape[:2])
        h, w = ims[0].shape[:2]
        ys, xs = np.mgrid[a.step // 2:h:a.step, a.step // 2:w:a.step]
        xs, ys = xs.ravel(), ys.ravel()
        V = len(ims)
        if a.pairs == "ref0":
            pairs = [(0, k) for k in range(1, V)]
        elif a.pairs.startswith("nbr:"):                  # temporal neighbours at the given offsets, both directions
            offs = [int(o) for o in a.pairs[4:].split("+")]
            pairs = [(p, p + o * sg) for p in range(V) for o in offs for sg in (1, -1) if 0 <= p + o * sg < V]
        else:
            pairs = [(p, q) for p in range(V) for q in range(V) if p != q]
        out = {"hw": np.array([h, w]), "xy": np.stack([xs, ys], 1).astype(np.int16), "pairs": np.array(pairs, np.int8)}
        gm = [grad_mag(im)[ys, xs].astype(np.float16) for im in ims]
        out["grad"] = np.stack(gm)
        fl, ok = [], []
        for (p, q) in pairs:
            f, m = flow(ims[p], ims[q])
            fl.append(f.cpu().numpy()[ys, xs].astype(np.float16)); ok.append(m.cpu().numpy()[ys, xs])
        out["flow"] = np.stack(fl); out["ok"] = np.stack(ok)
        np.savez_compressed(of, **out)
        if i % 50 == 0:
            print(f"  {i}/{len(seqs)} {time.time() - t0:.0f}s", flush=True)
    print("[p1_flow] done", flush=True)


if __name__ == "__main__":
    main()
