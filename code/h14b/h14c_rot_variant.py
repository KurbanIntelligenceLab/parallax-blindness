"""H14c (frozen in ops/reports/H14c_rot_variant.md before any output): per window and model, the gate's per-frame rotation
residual under the frozen focal grid (K2-re) and the wide grid (V-wide), on the same RAFT correspondences.

For each window: the models are grouped by output grid (h, w) (header of depth_z.npy, the array itself is not read); per
group the frames are loaded at that grid (refine_mc.load_frames), RAFT-large gives the flow 0 -> k (refine_mc.Flow),
refine_ra.textured_sample picks the points, at most N_CORR are kept with a per-window seed, and for each model
refine_ra.rotation_free_focal is run with that model's frame-0 focal (as refine_ba.frame0_grid) under both grids.
Output: one CSV row per (model, window, frame): rho and focal under each grid and the number of points.

Usage: python h14c_rot_variant.py --list LIST --part i --n_parts K --in_root BASE --out OUT.csv
"""
import argparse, collections, csv, glob, itertools, os, sys, time, zipfile, zlib
import cv2
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from refine_mc import Flow, load_frames
from refine_ra import textured_sample, rotation_free_focal

MODELS = ["vggt", "pi3", "pi3x", "mapanything", "da3", "cut3r", "dust3r"]
GRID_A = np.linspace(0.8, 1.25, 10)                                  # frozen (refine_ra default)
GRID_B = np.exp(np.linspace(np.log(0.33), np.log(3.0), 60))         # V-wide (frozen in H14c_rot_variant.md)
N_CORR = 1500


def npz_info(path):
    """(h, w) of depth_z and frame-0 focal on that grid, reading only the npy headers and two small arrays."""
    with zipfile.ZipFile(path) as zf:
        with zf.open("depth_z.npy") as fh:
            ver = np.lib.format.read_magic(fh)
            rd = np.lib.format.read_array_header_1_0 if ver == (1, 0) else np.lib.format.read_array_header_2_0
            shape, _, _ = rd(fh)
    z = np.load(path)
    h, w = int(shape[1]), int(shape[2])
    wm = float(z["res_hw"][1]) if "res_hw" in z.files else float(z["res"])
    return h, w, float(z["focal_px"][0]) * w / wm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", required=True); ap.add_argument("--part", type=int, required=True)
    ap.add_argument("--n_parts", type=int, required=True); ap.add_argument("--in_root", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    seqs = [l.strip() for l in open(a.list) if l.strip()]
    n = len(seqs); seqs = seqs[a.part * n // a.n_parts:(a.part + 1) * n // a.n_parts]
    if a.limit: seqs = seqs[:a.limit]
    models = a.models.split(",")
    torch.backends.cudnn.enabled = False      # system torch 2.2.0+cu118 segfaults in RAFT's first conv with cuDNN on Big Red A100
    flow = Flow("cuda"); io_pool = ThreadPoolExecutor(16); pre_pool = ThreadPoolExecutor(8)
    print(f"[h14c] part {a.part}/{a.n_parts}: {len(seqs)} windows, models {models}, gpu {torch.cuda.get_device_name(0)}", flush=True)
    done = set()
    if os.path.exists(a.out):
        done = {r["key"] for r in csv.DictReader(open(a.out))}
    fh = open(a.out, "a", newline=""); cw = csv.writer(fh)
    if not done:
        cw.writerow(["model", "key", "k", "n_pts", "h", "w", "f0", "rho_A", "f_A", "rho_B", "f_B", "sec"])
    todo = [sd for sd in seqs if sd.rstrip("/").replace("/", "__")[-180:] not in done]

    def prep(sd):
        """I/O of one window (runs ahead of the GPU): model grids and focals, and the raw frames read once."""
        key = sd.rstrip("/").replace("/", "__")[-180:]
        paths = {m: os.path.join(a.in_root, m, key + ".npz") for m in models}
        info = dict(zip(models, io_pool.map(lambda m: npz_info(paths[m]) if os.path.exists(paths[m]) else None, models)))
        raw = [cv2.cvtColor(cv2.imread(f, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
               for f in sorted(glob.glob(os.path.join(sd, "[0-9][0-9].png")))]
        return key, info, raw

    def frames_at(raw, h, w):
        """= refine_mc.load_frames(sd, 518, hw=(h, w)) on frames already read."""
        return [im if im.shape[:2] == (h, w) else cv2.resize(im, (w, h), interpolation=cv2.INTER_AREA) for im in raw]

    t_all = time.time(); ahead = collections.deque()
    it = iter(todo)
    for sd in itertools.islice(it, 16):
        ahead.append(pre_pool.submit(prep, sd))
    i = 0
    while ahead:
        t_w = time.time()
        key, info, raw = ahead.popleft().result()
        nxt = next(it, None)
        if nxt is not None:
            ahead.append(pre_pool.submit(prep, nxt))
        t0 = time.time(); t_wait = t0 - t_w
        groups = {}
        for m, inf in info.items():
            if inf is not None:
                groups.setdefault(inf[:2], []).append(m)
        rows = []
        for (h, w), ms in groups.items():
            ims = frames_at(raw, h, w)
            rng = np.random.default_rng(zlib.crc32(key.encode()))
            c = np.array([(w - 1) / 2, (h - 1) / 2])
            for k in range(1, len(ims)):
                fl, ok = flow(ims[0], ims[k]); fl_np, ok_np = fl.cpu().numpy(), ok.cpu().numpy()
                p0 = textured_sample(ims[0], ok_np)
                if len(p0) > N_CORR:
                    p0 = p0[rng.choice(len(p0), N_CORR, replace=False)]
                q = p0 + fl_np[p0[:, 1].astype(int), p0[:, 0].astype(int)].astype(np.float64)
                for m in ms:
                    f0 = info[m][2]
                    if len(p0) >= 30:
                        eA, fA = rotation_free_focal(p0, q, f0, c, GRID_A); eB, fB = rotation_free_focal(p0, q, f0, c, GRID_B)
                    else:
                        eA, fA, eB, fB = 0.0, f0, 0.0, f0
                    rows.append([m, key, k, len(p0), h, w, f"{f0:.3f}", f"{eA:.5f}", f"{fA:.3f}", f"{eB:.5f}", f"{fB:.3f}"])
        sec = time.time() - t0
        cw.writerows([r + [f"{sec:.2f}"] for r in rows]); fh.flush()
        if i % 10 == 0:
            print(f"  {i}/{len(todo)} compute {sec:.1f}s, waited for I/O {t_wait:.1f}s, elapsed {time.time() - t_all:.0f}s "
                  f"groups {list(groups)}", flush=True)
        i += 1
    print(f"DONE {len(todo)} windows {time.time() - t_all:.0f}s", flush=True)


if __name__ == "__main__":
    main()
