"""E4 non-learned baseline features on the A7 probe sequences (same frames the model sees), for linear probes.

No network weights anywhere. Per sequence (frames 00..03; frame 0 is the shared frame of the twins):
  cls_sift  the paper's classical evidence, classical_stats.stats_pair (unchanged: SIFT 4000, ratio 0.75, RANSAC
            homography 1 px and fundamental matrix 1 px) on every pair (frame 0, frame k), k = 1..S-1; per pair
            [t_med, t_p90, off_plane, log1p n_matches, log1p n_f_inliers] -> 15 values, NaN where stats_pair gives NaN
            (handled at fit time). Pair (0, S-1) is exactly the harness statistic (classical_stats.jsonl).
  pix_diff  low-level frame-difference energy: grey frames as the model sees them (518 px, INTER_AREA), D_k = I_k - I_0;
            log mean D_k^2 on an 8 x 8 grid of cells, from D_k at full resolution and from D_k area-averaged to
            64 x 64, and globally at 518 / 259 / 130 / 65 / 32 px -> 3 x (2 x 64 + 5) = 399 values.
  pix_rf    fixed random-feature projection of the pixel differences at 64 x 64: v = [D_1, D_2, D_3] (12,288 values),
            h = ReLU(W v), W ~ N(0, 1/12288) drawn once with numpy seed --rf_seed, 1,024 features (the width of a VGGT
            frame token). I_0 is left out on purpose: it is the same image in both twins (up to independent noise),
            so it adds scene variance but no twin information.
Output npz: seq_dir, cls, s, src_scene and one array per set; rows follow the input list order (e4_fit aligns rows
to the A7 shards by seq_dir).
"""
import argparse, glob, json, os, time
from multiprocessing import Pool
import numpy as np
import cv2

from classical_stats import stats_pair

RES, G = 518, 64


def _init():
    cv2.setNumThreads(1)


def seq_feats(sd):
    fr = sorted(glob.glob(os.path.join(sd, "[0-9][0-9].png")))
    assert len(fr) == 4, f"{sd}: {len(fr)} frames"
    ims = [cv2.imread(f, cv2.IMREAD_COLOR) for f in fr]
    cs = []
    for k in range(1, len(ims)):
        r = stats_pair(ims[0], ims[k])
        cs += [r["t_med"], r["t_p90"], r["off_plane"], np.log1p(r["n_matches"]), np.log1p(r["n_f_inliers"])]
    g = []
    for im in ims:
        if im.shape[0] != RES or im.shape[1] != RES:
            im = cv2.resize(im, (RES, RES), interpolation=cv2.INTER_AREA)
        g.append(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0)
    area = lambda x, r: cv2.resize(x, (r, r), interpolation=cv2.INTER_AREA)
    D = [g[k] - g[0] for k in range(1, len(g))]                                      # full resolution
    pd = []
    for d in D:
        for dr in (d, area(d, G)):
            pd += list(np.log(area(dr ** 2, 8).ravel() + 1e-8))                     # 8 x 8 cell means of D^2
        for r in (RES, 259, 130, 65, 32):
            pd.append(float(np.log(((d if r == RES else area(d, r)) ** 2).mean() + 1e-8)))
    D = [area(d, G) for d in D]                                                      # 64 x 64 for pix_rf
    m = json.load(open(os.path.join(sd, "meta.json")))
    meta = (sd, m["cls"] if "cls" in m else sd.rstrip("/").split("/")[-3], m["s"], m["src_scene"])
    return meta, np.array(cs, np.float64), np.array(pd, np.float32), np.concatenate([d.ravel() for d in D]).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq_list", required=True, nargs="+")
    ap.add_argument("--out", required=True, help="npz")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--rf_dim", type=int, default=1024)
    ap.add_argument("--rf_seed", type=int, default=0)
    a = ap.parse_args()
    seqs = [l.strip() for f in a.seq_list for l in open(f) if l.strip()]
    if a.limit:
        seqs = seqs[:a.limit]
    t0 = time.time()
    with Pool(a.workers, initializer=_init) as p:
        res = p.map(seq_feats, seqs, chunksize=4)
    meta, cs, pd, V = zip(*res)
    V = np.stack(V)
    W = (np.random.default_rng(a.rf_seed).standard_normal((a.rf_dim, V.shape[1])) / np.sqrt(V.shape[1])).astype(np.float32)
    rf = np.maximum(V @ W.T, 0).astype(np.float32)
    sd_, cls_, s_, src_ = zip(*meta)
    np.savez(a.out, seq_dir=np.array(sd_), cls=np.array(cls_), s=np.array(s_, dtype=np.float32), src_scene=np.array(src_),
             cls_sift=np.stack(cs), pix_diff=np.stack(pd), pix_rf=rf, rf_seed=a.rf_seed,
             cls_sift_names=np.array([f"{n}_k{k}" for k in (1, 2, 3) for n in ("t_med", "t_p90", "off_plane", "log_nm", "log_nfi")]))
    cs = np.stack(cs)
    print(f"[e4_baselines] {len(seqs)} seqs in {time.time() - t0:.0f}s; cls_sift NaN rows (any pair) {int(np.isnan(cs).any(1).sum())}; "
          f"pix_diff {np.stack(pd).shape}, pix_rf {rf.shape} -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
