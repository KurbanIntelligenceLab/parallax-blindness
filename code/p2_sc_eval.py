"""P2 step 3, first numbers: training-free self-correction of VGGT from its own correspondences (track head or attention).
Rule: switch to the plane hypothesis (lam 0 fit of p2_rba_attn.py: slant, focal scale, cameras) when LR0 > --lr and
lam_free < --lam_max; else keep the model output. Thresholds are chosen on dev (--tune: the smallest LR threshold
whose false-switch rate on dev scene twins with s > 0 is <= --max_fs) and then applied unchanged to test.
Frame-0 metrics as F8 / the harness: q = relief / GT scene relief (central mask), P(3D) = q > 0.5, AbsRel and
delta < 1.25 against the sequence's own GT depth (median scale), camera errors 0 -> k (rotation, translation direction)."""
import argparse, glob, json, os
import numpy as np
from refine_ba import frame0_grid, relief_depth
from f8_eval import relief_q, depth_metrics


def load(g):
    return {r["seq"]: r for f in sorted(glob.glob(g)) for r in map(json.loads, open(f)) if "LR0" in r}


def tune(recs, max_fs, lam_max):
    sc = sorted(r["LR0"] for r in recs.values() if r["cls"] == "scene" and r["s"] > 0 and r["lam_free"] < lam_max)
    n = sum(1 for r in recs.values() if r["cls"] == "scene" and r["s"] > 0)
    k = int(np.floor(max_fs * n))
    return sc[-k - 1] if len(sc) > k else -np.inf          # LR0 must exceed the (k+1)-th largest scene value


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", required=True); ap.add_argument("--test", required=True)
    ap.add_argument("--dev_attn", required=True); ap.add_argument("--test_attn", required=True)
    ap.add_argument("--max_fs", type=float, default=0.02); ap.add_argument("--lam_max", type=float, default=0.5)
    ap.add_argument("--lr", type=float, default=None); ap.add_argument("--out", default=None)
    a = ap.parse_args()
    dev, test = load(a.dev), load(a.test)
    T = a.lr if a.lr is not None else tune(dev, a.max_fs, a.lam_max)
    print(f"rule: LR0 > {T:.1f} and lam_free < {a.lam_max} (tuned on dev, {len(dev)} seqs, max false-switch {a.max_fs})")
    rows = []
    for sd, r in test.items():
        key = sd.rstrip("/").replace("/", "__")[-180:]
        z = dict(np.load(os.path.join(a.test_attn, key + ".npz"), allow_pickle=True))
        sw = bool(r["LR0"] > T and r["lam_free"] < a.lam_max)
        D0, f0, c, U, V, rho0, pc = frame0_grid(z)
        Do = D0
        if sw:
            lam, da, db, fs = r["hyp_params"]["0.0"]
            Do = relief_depth(rho0, U, V, pc, 0.0, da, db, fs).astype(np.float64)
        gto = np.load(os.path.join(sd, "gt_depth.npz"))["depth"][0].astype(np.float64)
        gts = np.load(os.path.join(sd.replace("/print/", "/scene/"), "gt_depth.npz"))["depth"][0].astype(np.float64)
        row = {"seq": sd, "cls": r["cls"], "s": r["s"], "sw": sw, "rec": r["rec"]}
        for tag, D in (("b", D0), ("o", Do)):
            row[f"q_{tag}"] = relief_q(D, gts, 1e-9)[2]
            dm = depth_metrics(D[None], gto[None], (gto > 1e-4)[None])
            row[f"absrel_{tag}"], row[f"d125_{tag}"] = dm["absrel_med_all"], dm["d125_all"]      # median rel. error (plane clamp)
        pe_b = np.array(r["pose_err"]["model"], float); pe_o = np.array(r["pose_err"]["lam0"], float) if sw else pe_b
        row["rot_b"], row["tdir_b"] = np.nanmean(pe_b[:, 0]), np.nanmean(pe_b[:, 1])
        row["rot_o"], row["tdir_o"] = np.nanmean(pe_o[:, 0]), np.nanmean(pe_o[:, 1])
        rows.append(row)
    S = sorted({r["s"] for r in rows})
    print(f"\n{'cls':5s} {'s':5s} {'n':>4s} {'switch':>6s} {'P3D b->o':>12s} {'MedRel b->o':>14s} {'d125 b->o':>12s} {'rot b->o':>12s} {'tdir b->o':>12s}")
    for cls in ("print", "scene"):
        for s in S + ["s>0"]:
            q = [r for r in rows if r["cls"] == cls and (r["s"] == s if s != "s>0" else r["s"] > 0)]
            if not q:
                continue
            m = lambda k: np.nanmean([r[k] for r in q])
            p3 = lambda t: np.nanmean([r[f"q_{t}"] > 0.5 for r in q if np.isfinite(r[f"q_{t}"])])
            print(f"{cls:5s} {str(s):5s} {len(q):4d} {np.mean([r['sw'] for r in q]):6.2f} {p3('b'):5.2f}->{p3('o'):5.2f} "
                  f"{m('absrel_b'):6.3f}->{m('absrel_o'):6.3f} {m('d125_b'):5.2f}->{m('d125_o'):5.2f} "
                  f"{m('rot_b'):5.2f}->{m('rot_o'):5.2f} {m('tdir_b'):5.1f}->{m('tdir_o'):5.1f}")
    if a.out:
        json.dump({"T": T, "lam_max": a.lam_max, "rows": rows}, open(a.out, "w"))


if __name__ == "__main__":
    main()
