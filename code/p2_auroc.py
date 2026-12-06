"""P2: print-vs-scene separation of the plane-vs-relief evidence by correspondence source, per s.
Reads p2_rba_attn.py JSONL files (one glob per source) and, optionally, the original RBA outputs (refine_ba.py, RAFT at
1500 textured points) for the same sequences. AUROC: print = positive; scores LR0 (higher = plane) and -lam_free.
Also the median pose errors (rotation, translation direction) of the model and the lam 0 / lam 1 / free fits."""
import argparse, glob, json, os
import numpy as np


def auroc(pos, neg):
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    pos, neg = pos[np.isfinite(pos)], neg[np.isfinite(neg)]
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    allv = np.r_[pos, neg]; r = np.argsort(np.argsort(allv)) + 1.0
    # average ranks for ties
    from scipy.stats import rankdata
    r = rankdata(allv)
    return (r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", nargs="+", required=True, help="name=glob")
    ap.add_argument("--rba_dir", default=None, help="original RBA npz dir (rba_sel4_raw/vggt)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    data = {}
    for sg in a.src:
        name, g = sg.split("=", 1)
        recs = [json.loads(l) for f in sorted(glob.glob(g)) for l in open(f)]
        data[name] = {r["seq"]: r for r in recs if "LR0" in r}
    if a.rba_dir:
        seqs = set().union(*[set(d) for d in data.values()])
        rb = {}
        for sd in seqs:
            f = os.path.join(a.rba_dir, sd.rstrip("/").replace("/", "__")[-180:] + ".npz")
            if os.path.exists(f):
                z = np.load(f, allow_pickle=True)
                p = sd.rstrip("/").split("/")
                rb[sd] = {"cls": p[-3], "s": float(p[-2][1:]), "LR0": float(z["rba_hyp"][5]), "lam_free": float(z["rba_params"][0])}
        data["rba_orig"] = rb
    common = set.intersection(*[set(d) for d in data.values()])
    S = sorted({data[next(iter(data))][q]["s"] for q in common})
    out = {"n_common": len(common), "auroc": {}}
    print(f"common sequences: {len(common)}")
    hdr = "source       score " + " ".join(f"s={s:<5}" for s in S)
    print(hdr)
    for name, d in data.items():
        for score in ("LR0", "lam"):
            row = []
            for s in S:
                q = [k for k in common if d[k]["s"] == s]
                v = lambda k: d[k]["LR0"] if score == "LR0" else -d[k]["lam_free"]
                row.append(auroc([v(k) for k in q if d[k]["cls"] == "print"], [v(k) for k in q if d[k]["cls"] == "scene"]))
            out["auroc"][f"{name}_{score}"] = dict(zip(map(str, S), row))
            print(f"{name:12s} {score:5s} " + " ".join(f"{x:7.3f}" for x in row))
    # pose errors and residual scale
    print("\nmedian sigma (px) and pose errors (rot deg / trans-dir deg) at s >= 0.04, by class")
    for name, d in data.items():
        if name == "rba_orig":
            continue
        for cls in ("print", "scene"):
            q = [d[k] for k in common if d[k]["s"] >= 0.04 and d[k]["cls"] == cls]
            if not q:
                continue
            line = f"{name:10s} {cls:5s} n={len(q):3d} sigma={np.median([r['sigma'] for r in q]):.2f} lam={np.median([r['lam_free'] for r in q]):.2f}"
            for h in ("model", "lam1", "lam0", "free"):
                e = np.array([pe for r in q for pe in r["pose_err"][h]], float)
                line += f" | {h} {np.nanmedian(e[:, 0]):.2f}/{np.nanmedian(e[:, 1]):.1f}"
            print(line)
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
