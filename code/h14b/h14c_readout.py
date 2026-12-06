"""H14c readout (frozen in ops/reports/H14c_rot_variant.md): Table 1 cells under K2 (saved rho), K2-re (frozen grid, rho
recomputed on this run's RAFT points) and V-wide (wide grid, same points). Everything except the per-frame rotation
residual info[:, j, 1] is the saved table. Cells and bootstrap: h13_table1_k2.cells (scene clusters).

Usage: python h14c_readout.py --rho_dir DIR_WITH_part_*.csv --out OUT.json
"""
import argparse, csv, glob, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rigor_tables import sub, MODELS
from h13_table1_k2 import load_test, flat_k2, cells, SETS

DATA = "<local_root>/ops/reports/scratch_results/rigor"


def load_rho(d):
    R = {}
    for f in sorted(glob.glob(f"{d}/part_*.csv")):
        for r in csv.DictReader(open(f)):
            R[(r["model"], r["key"], int(r["k"]))] = (float(r["rho_A"]), float(r["rho_B"]))
    return R


def with_rho(T, m, R, which):
    """Copy of T whose info[:, j, 1] is the recomputed rho (which = 0: frozen grid, 1: wide grid); missing -> NaN."""
    info = T["info"].copy(); miss = 0
    for i, fn in enumerate(T["fname"]):
        key = str(fn)[:-4]
        for j in range(info.shape[1]):
            k = info[i, j, 0]
            if not np.isfinite(k):
                continue
            v = R.get((m, key, int(round(k))))
            if v is None:
                info[i, j, 1] = np.nan; miss += 1
            else:
                info[i, j, 1] = v[which]
    return {**T, "info": info}, miss


def brief(c):
    out = {}
    for k, v in c.items():
        if isinstance(v, dict) and "diff" in v:
            out[k] = [round(100 * v["diff"], 1), round(100 * v["lo"], 1), round(100 * v["hi"], 1)]
        elif not isinstance(v, dict):
            out[k] = v
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--rho_dir", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    R = load_rho(a.rho_dir)
    print("recomputed rows", len(R))
    res = {}
    for m in MODELS:
        T = load_test(DATA, m); res[m] = {}
        for st in SETS:
            Ts = sub(T, T["set"] == st)
            TA, missA = with_rho(Ts, m, R, 0); TB, _ = with_rho(Ts, m, R, 1)
            fK, fA, fB = flat_k2(Ts), flat_k2(TA), flat_k2(TB)
            rot_s = Ts["info"][:, :, 1].ravel(); rot_a = TA["info"][:, :, 1].ravel()
            ok = np.isfinite(rot_s) & np.isfinite(rot_a) & (rot_s > 0) & (rot_a > 0)
            pr, s = Ts["cls"] == "print", Ts["s"]
            small = pr & (s > 0) & (s < 0.04)
            res[m][st] = {
                "missing_frames": int(missA), "n_rows": int(Ts["n"]),
                "repro": {"spearman_rho_saved_vs_re": float(np.corrcoef(np.argsort(np.argsort(rot_s[ok])), np.argsort(np.argsort(rot_a[ok])))[0, 1]),
                          "median_abs_diff_px": float(np.median(np.abs(rot_s[ok] - rot_a[ok]))),
                          "flat_disagree_K2_vs_K2re": int((fK != fA).sum())},
                "prints_flat_small_s": {r: float(f[small].mean()) for r, f in (("K2", fK), ("K2re", fA), ("Vwide", fB))},
                "n_prints_small_s": int(small.sum()),
                "K2": brief(cells(Ts, fK)), "K2re": brief(cells(TA, fA)), "Vwide": brief(cells(TB, fB)),
            }
            r = res[m][st]
            print(f"{m:12s} {st}: miss {missA}; repro spearman {r['repro']['spearman_rho_saved_vs_re']:.3f}, "
                  f"flat disagree K2 vs K2re {r['repro']['flat_disagree_K2_vs_K2re']}", flush=True)
            for rule in ("K2", "K2re", "Vwide"):
                c = r[rule]
                print(f"    {rule:6s} print s0.08 {c['print_s0.08_base'][0]:5.1f} -> {c['print_s0.08_rule'][0]:5.1f} | "
                      f"print s>=0.04 rule {c['print_hi_rule'][0]:5.1f} | small-s prints flat {100 * r['prints_flat_small_s'][rule]:5.1f} | "
                      f"scene cost pooled {c['scene_cost_pooled'][0]:4.1f} {c['scene_cost_pooled'][1:]} worst "
                      f"{c['scene_cost_worst'][0] if c.get('scene_cost_worst') else float('nan'):4.1f} | flat s>0 {c['scenes_flat_pooled'][0]:4.1f} | "
                      f"flat s=0 {c['scenes_flat_s0'][0]:4.1f} ({c['n_flat_s0']})", flush=True)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
