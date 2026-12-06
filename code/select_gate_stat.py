"""Gate statistic selection (advisor decision A, rule fixed 21 Oct 03:18 before training v1d).

For each candidate statistic (classical_stats.py: t_med, t_p90, off_plane):
  tau = q95 and w = (q99 - q50)/4 of the render-print null (all render prints, train+val volumes);
  detection rate = P(scene statistic > tau) over pairs with s in {0.01 ... 0.64}, render and
  trajectory twins pooled, train+val volumes only (NaN = not detected; NaN rate reported).
Winner: the candidate with the highest detection rate, but the median (t_med) is kept unless another
candidate gains >= 5 points. Also reported per twin type and per s, and the print false-positive rate.
"""
import argparse, glob, json, os
import numpy as np

CANDS = ["t_med", "t_p90", "off_plane"]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--twins", nargs="+", required=True, help="twin type roots (index_*.jsonl) under stimuli/twins_v1")
    ap.add_argument("--stats", required=True, help="classical_stats.py jsonl for the twins")
    ap.add_argument("--eval_volumes", default="001,002,007,010,012,013,019,021,022,023,026,027,028,029,031,033,034,041,042,043,045,046,053,055")
    ap.add_argument("--out", required=True)
    ap.add_argument("--null_types", default="render", help="comma list of twin types whose prints form the null (render, traj, co3d); "
                    "v1d has no render twins -> traj,co3d")
    a = ap.parse_args()
    st = {}
    for l in open(a.stats):
        r = json.loads(l); st[r["seq_dir"]] = r
    ev = set(a.eval_volumes.split(","))
    pairs = []
    for root in a.twins:
        bn = os.path.basename(root.rstrip("/"))
        ty = "render" if bn.startswith("render") else ("co3d" if "co3d" in bn else "traj")
        for f in sorted(glob.glob(os.path.join(root, "index_*.jsonl"))):
            for l in open(f):
                r = json.loads(l)
                assert r.get("volume", "") not in ev, "eval volume in twin data"
                pairs.append({**r, "type": ty, "sc": st.get(r["scene_dir"]), "pr": st.get(r["print_dir"])})
    val = lambda x, k: (x or {}).get(k)
    rep = {"n_pairs": len(pairs), "null_types": a.null_types, "candidates": {}}
    for c in CANDS:
        null = np.array([val(p["pr"], c) for p in pairs if p["type"] in a.null_types.split(",") and val(p["pr"], c) is not None])
        tau = float(np.percentile(null, 95)); w = float((np.percentile(null, 99) - np.percentile(null, 50)) / 4)
        pos = [p for p in pairs if p["s"] > 0]
        det = np.array([(val(p["sc"], c) is not None and val(p["sc"], c) > tau) for p in pos])
        fp = np.array([(val(p["pr"], c) is not None and val(p["pr"], c) > tau) for p in pos])
        per = {}
        for ty in ["render", "traj", "co3d"]:
            for s in sorted({p["s"] for p in pos if p["type"] == ty}):
                sub = [i for i, p in enumerate(pos) if p["type"] == ty and p["s"] == s]
                per[f"{ty}_s{s}"] = {"n": len(sub), "detect": float(det[sub].mean()), "print_fp": float(fp[sub].mean()),
                                     "scene_nan": float(np.mean([val(pos[i]["sc"], c) is None for i in sub]))}
        rep["candidates"][c] = {"tau": tau, "w": w, "null_n": int(len(null)), "detect_rate_pooled": float(det.mean()),
                                "print_fp_pooled": float(fp.mean()), "n_pos_pairs": len(pos),
                                **{f"detect_{ty}": float(det[[i for i, p in enumerate(pos) if p["type"] == ty]].mean())
                                   for ty in ["render", "traj", "co3d"] if any(p["type"] == ty for p in pos)},
                                "per_type_s": per}
    d = {c: rep["candidates"][c]["detect_rate_pooled"] for c in CANDS}
    best = max(CANDS, key=lambda c: d[c])
    rep["winner"] = best if (best == "t_med" or d[best] - d["t_med"] >= 0.05) else "t_med"
    rep["rule"] = "highest pooled detection rate; keep t_med unless a candidate gains >= 5 points"
    json.dump(rep, open(a.out, "w"), indent=1)
    for c in CANDS:
        x = rep["candidates"][c]
        print(f"{c:10s} tau={x['tau']:.4f} w={x['w']:.4f} detect pooled={x['detect_rate_pooled']:.3f} " + " ".join(f"{k[7:]} {v:.3f}" for k, v in x.items() if k.startswith("detect_") and k != "detect_rate_pooled") + f" print-FP={x['print_fp_pooled']:.3f}")
    print("WINNER:", rep["winner"])
