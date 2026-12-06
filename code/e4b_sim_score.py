"""E4b: training-free, label-free scores read from the A7 feature summaries (no probe, no GPU).

Question (author, 27 Oct): does a RobustVGGT-style raw similarity from the late layers separate a flat print from its
scene twin without any training? RobustVGGT-F scores a context view by the mean cosine similarity of the l2-normalised
final-layer tokens of the query and that view, and thresholds it. probe_layers.py kept only token means per block, so
this is an approximation:
  cos_fo   cosine(f0_patch[b], oth_patch[b]): frame-0 patch mean vs the patch mean of frames 1..S-1 (pooled).
  cos_f0r  cosine(f0_patch[b], f0_patch[frame00]): how far frame 0's summary moved from its first frame-attention block
           (identical in both twins up to noise), i.e. how much the other frames changed it.
Per s level: AUROC with print = positive and the score as is (below 0.5 = separation in the other direction), every
block; 95% CI (probe_fit.boot_ci, scene clusters) for the last block; paired win rate over twins (same s directory and
window id): share of pairs where the print scores higher than its scene twin.
"""
import argparse, glob, json, os
import numpy as np

from ood_scenes import ood_scene
from probe_fit import boot_ci
from probe_hw_check import auroc

SCORES = ["cos_fo", "cos_f0r"]


def cos(a, b):
    return (a * b).sum(-1) / np.maximum(np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1), 1e-12)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feat_glob", required=True, help="probe_layers shards of ONE model / init")
    ap.add_argument("--out", required=True, help="json")
    ap.add_argument("--levels", default="0,0.01,0.02,0.04,0.08,0.16,0.32")
    ap.add_argument("--n_boot", type=int, default=1000)
    a = ap.parse_args()

    files = sorted(glob.glob(a.feat_glob))
    sc = {k: [] for k in SCORES}; cls, s, src, seq = [], [], [], []
    for f in files:
        d = np.load(f)
        blocks = [str(b) for b in d["blocks"]]; fn = [str(x) for x in d["feat_names"]]
        F = d["feats"]                                                              # [n, B, 4, C] fp16
        f0 = F[:, :, fn.index("f0_patch")].astype(np.float32)
        oth = F[:, :, fn.index("oth_patch")].astype(np.float32)
        r = blocks.index("frame00")
        sc["cos_fo"].append(cos(f0, oth)); sc["cos_f0r"].append(cos(f0, f0[:, r:r + 1]))
        cls.append(d["cls"]); s.append(d["s"]); src.append(d["src_scene"]); seq.append(d["seq_dir"])
        del F, f0, oth
    sc = {k: np.concatenate(v) for k, v in sc.items()}                              # [N, B]
    cls, s, src, seq = (np.concatenate(x) for x in (cls, s, src, seq))
    y = (cls == "print").astype(int)
    groups = np.array([ood_scene(str(x)) for x in src])
    key = np.array(["/".join(str(x).rstrip("/").split("/")[-2:]) for x in seq])     # s directory / window id
    last = len(blocks) - 1
    print(f"[e4b] {len(files)} shards, N {len(y)}, blocks {len(blocks)}, scenes {len(np.unique(groups))}", flush=True)

    out = {"files": files, "blocks": blocks, "levels": {}}
    for lv in [float(v) for v in a.levels.split(",")]:
        sel = np.flatnonzero(np.isclose(s, lv))
        ys, gs = y[sel], groups[sel]
        ip = {key[i]: i for i in sel if y[i] == 1}; isc = {key[i]: i for i in sel if y[i] == 0}
        pairs = np.array([(ip[k], isc[k]) for k in ip if k in isc])
        res = {"n_print": int(ys.sum()), "n_scene": int((1 - ys).sum()), "n_pairs": int(len(pairs))}
        for k in SCORES:
            X = sc[k][sel]
            au = [auroc(X[ys == 1, b], X[ys == 0, b]) for b in range(len(blocks))]
            sep = [abs(v - 0.5) for v in au]; bb = int(np.argmax(sep[1:]) + 1)         # skip frame00 (cos_f0r = 1 there)
            win = lambda b: float(np.mean((sc[k][pairs[:, 0], b] > sc[k][pairs[:, 1], b]) +
                                          0.5 * (sc[k][pairs[:, 0], b] == sc[k][pairs[:, 1], b])))
            res[k] = {"auroc": au, "last": au[last], "last_ci": boot_ci(X[:, last], ys, gs, a.n_boot),
                      "best_block": blocks[bb], "best": au[bb], "win_last": win(last), "win_best": win(bb),
                      "median_last": [float(np.median(X[ys == 1, last])), float(np.median(X[ys == 0, last]))]}
        out["levels"][str(lv)] = res
        print(f"s {lv:<5} n {res['n_print']}/{res['n_scene']} pairs {res['n_pairs']}  " + "  ".join(
            f"{k}: last {res[k]['last']:.3f} [{res[k]['last_ci'][0]:.2f}, {res[k]['last_ci'][1]:.2f}] "
            f"win {res[k]['win_last']:.2f} | best {res[k]['best_block']} {res[k]['best']:.3f} win {res[k]['win_best']:.2f}"
            for k in SCORES), flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
