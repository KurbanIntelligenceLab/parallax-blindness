"""A7 step 2: base VGGT vs the Gate 2 checkpoint on the same OOD-real sequences (probe_layers + probe_fit outputs).

Question: after twin training, does the network hold MORE print information inside, or the same information that
the output now uses? Per baseline level s we print, for both models: output-level AUROCs (mean frame-0 confidence,
frame-0 flatness of the predicted depth) with the paired scene-bootstrap CI of the fine-tune minus base difference,
and the f0_patch probe AUROC (with its own CI) at the DPT input layers (frame/global 11, 17, 23) and at the peak.
"""
import argparse, glob, json, os
import numpy as np

from ood_scenes import ood_scene
from probe_hw_check import auroc, flatness


def load_out(pattern):
    ds = [np.load(f) for f in sorted(glob.glob(pattern))]
    cat = lambda k: np.concatenate([d[k] for d in ds])
    seq, cls, s, src, depth0, conf0 = cat("seq_dir"), cat("cls"), cat("s"), cat("src_scene"), cat("depth0"), cat("conf0")
    o = np.argsort(seq)
    flat = []
    for i in o:
        sd = str(seq[i])
        K = json.load(open(os.path.join(sd, "meta.json")))["K"]
        flat.append(flatness(depth0[i].astype(np.float32), K, 518))
    return {"seq": seq[o], "cls": cls[o], "s": s[o], "grp": np.array([ood_scene(str(x)) for x in src[o]]),
            "flat": np.array(flat), "conf": conf0[o].astype(np.float32).reshape(len(o), -1).mean(1)}


def paired_diff_ci(sa, sb, y, g, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    ug = np.unique(g); idx = {k: np.flatnonzero(g == k) for k in ug}
    vals = []
    for _ in range(n_boot):
        sel = np.concatenate([idx[k] for k in rng.choice(ug, len(ug))])
        ys = y[sel]
        if ys.min() != ys.max():
            vals.append(auroc(sb[sel][ys == 1], sb[sel][ys == 0]) - auroc(sa[sel][ys == 1], sa[sel][ys == 0]))
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_glob", required=True); ap.add_argument("--ft_glob", required=True)
    ap.add_argument("--base_fit", required=True); ap.add_argument("--ft_fit", required=True)
    ap.add_argument("--out", required=True, help="json")
    a = ap.parse_args()
    A, B = load_out(a.base_glob), load_out(a.ft_glob)
    assert (A["seq"] == B["seq"]).all(), "base and fine-tune shards cover different sequences"
    fa, fb = json.load(open(a.base_fit)), json.load(open(a.ft_fit))
    y = (A["cls"] == "print").astype(int)
    res = {}
    for lv in sorted(fa["levels"], key=float):
        sel = np.isclose(A["s"], float(lv)); ys, gs = y[sel], A["grp"][sel]
        r = {}
        for name, key, sign in [("conf", "conf", -1), ("flat", "flat", -1)]:
            sa, sb = sign * A[key][sel], sign * B[key][sel]
            r[name] = {"base": auroc(sa[ys == 1], sa[ys == 0]), "ft": auroc(sb[ys == 1], sb[ys == 0]),
                       "diff_ci": paired_diff_ci(sa, sb, ys, gs)}
        pa, pb = fa["levels"][lv]["probe"]["f0_patch"], fb["levels"][lv]["probe"]["f0_patch"]
        r["probe"] = {blk: {"base": pa[blk]["auroc"], "base_ci": pa[blk]["ci"], "ft": pb[blk]["auroc"], "ft_ci": pb[blk]["ci"]}
                      for blk in ["global11", "frame17", "global17", "frame23", "global23"]}
        r["probe_peak"] = {"base": max(v["auroc"] for v in pa.values()), "ft": max(v["auroc"] for v in pb.values())}
        r["probe_max_abs_diff_over_blocks"] = max(abs(pa[k]["auroc"] - pb[k]["auroc"]) for k in pa)
        res[lv] = r
        p23 = r["probe"]["global23"]
        print(f"s {lv}: conf {r['conf']['base']:.3f}->{r['conf']['ft']:.3f} d{[round(x, 3) for x in r['conf']['diff_ci']]} | "
              f"flat {r['flat']['base']:.3f}->{r['flat']['ft']:.3f} d{[round(x, 3) for x in r['flat']['diff_ci']]} | "
              f"probe g23 {p23['base']:.3f}->{p23['ft']:.3f} | peak {r['probe_peak']['base']:.3f}->{r['probe_peak']['ft']:.3f} | "
              f"max|d| blocks {r['probe_max_abs_diff_over_blocks']:.3f}", flush=True)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
