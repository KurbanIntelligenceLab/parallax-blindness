"""Classical-statistic distributions of the training twins -> gate and override thresholds.

The prints are the null distribution of the homography-vs-fundamental statistic t (a flat surface
at every baseline). tau_c = the q-th percentile of t over all training prints: a sequence with
t > tau_c is 'non-planar at false-positive rate 1 - q'. The same tau_c is (i) the centre of the
evidence gate g = sigmoid((t_scene - tau_c) / width) and (ii) the threshold of the classical
override baseline. Only training data (train volumes) is used, never the evaluation sets.
"""
import argparse, json, os
import numpy as np

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--twins", nargs="+", required=True, help="twin type roots with index_*.jsonl")
    ap.add_argument("--q", type=float, default=95.0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tau", type=float, default=None, help="use this tau (and --width) instead of the null quantiles")
    ap.add_argument("--width", type=float, default=None)
    a = ap.parse_args()
    rows = []
    for d in a.twins:
        for f in sorted(x for x in os.listdir(d) if x.startswith("index_")):
            rows += [dict(json.loads(l), type=os.path.basename(d.rstrip("/"))) for l in open(os.path.join(d, f)) if l.strip()]
    fin = lambda v: np.array([x for x in v if x is not None and np.isfinite(x)])
    tp = fin([r["t_print"] for r in rows]); ts_all = fin([r["t_scene"] for r in rows])
    tau = float(np.percentile(tp, a.q)) if a.tau is None else a.tau
    width = float((np.percentile(tp, 99) - np.percentile(tp, 50)) / 4) if a.width is None else a.width
    rep = {"n_pairs": len(rows), "n_print_finite": len(tp), "n_scene_finite": len(ts_all),
           "t_print_q50": float(np.median(tp)), "t_print_q95": float(np.percentile(tp, 95)), "t_print_q99": float(np.percentile(tp, 99)),
           "tau_c": tau, "q": a.q, "gate_width": width, "by_type_s": []}
    for ty in sorted({r["type"] for r in rows}):
        for s in sorted({r["s"] for r in rows if r["type"] == ty}):
            sub = [r for r in rows if r["type"] == ty and r["s"] == s]
            ts = fin([r["t_scene"] for r in sub]); tpp = fin([r["t_print"] for r in sub])
            g = 1 / (1 + np.exp(-(ts - tau) / width)) if len(ts) else np.array([])
            rep["by_type_s"].append({"type": ty, "s": s, "n": len(sub), "n_scene_nan": len(sub) - len(ts),
                                     "t_scene_median": float(np.median(ts)) if len(ts) else None,
                                     "t_print_median": float(np.median(tpp)) if len(tpp) else None,
                                     "p_scene_detected": float(np.mean(ts > tau)) if len(ts) else None,
                                     "p_print_false_pos": float(np.mean(tpp > tau)) if len(tpp) else None,
                                     "gate_mean": float(g.mean()) if len(g) else None})
    json.dump(rep, open(a.out, "w"), indent=1)
    print(json.dumps({k: v for k, v in rep.items() if k != "by_type_s"}, indent=1))
    for r in rep["by_type_s"]:
        print(r)
