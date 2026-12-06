"""Compact tables of the R12 runs (refine_ba_match.py outputs, small npz): rigor_extract.py's row (same code, same fields)
plus the matcher's point counts match_n (3 frames x [frame, candidates, after the check, used]), the matching time match_s,
the matcher name, and for the lk_at_raft files the per-frame diagnostics pp_frame (3 x 8: frame, RAFT points, common points,
median |q_LK - q_RAFT|, rotation misfit RAFT / LK on the common points, parallax gain gamma, median |r_RAFT|).
Usage: r12_extract.py --raw_dir DIR --out OUT.npz [--filter f1_ood] [--workers 32]"""
import argparse, glob, os
from multiprocessing import Pool
import numpy as np
import rigor_extract as rx


def _pad(z, k, rows, cols):
    out = np.full((rows, cols), np.nan)
    if k in z.files:
        a = np.asarray(z[k], np.float64).reshape(-1, cols)
        out[:min(len(a), rows)] = a[:rows]
    return out


def _one(args):
    r = rx._one(args)
    if not isinstance(r, dict):
        return r
    z = np.load(args[0], allow_pickle=True)
    r["match_n"] = _pad(z, "match_n", 3, 4)
    r["match_s"] = float(z["match_s"]) if "match_s" in z.files else np.nan
    r["matcher"] = str(z["matcher"]) if "matcher" in z.files else ""
    r["pp_frame"] = _pad(z, "pp_frame", 3, 8)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw_dir", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--filter", default="f1_ood")
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "8")))
    a = ap.parse_args()
    files = sorted(glob.glob(os.path.join(a.raw_dir, "*.npz")))
    print(f"[r12_extract] {a.raw_dir}: {len(files)} files", flush=True)
    with Pool(a.workers) as pool:
        res = pool.map(_one, [(f, a.filter) for f in files], chunksize=32)
    errs = [r for r in res if isinstance(r, tuple)]
    rows = [r for r in res if isinstance(r, dict)]
    print(f"[r12_extract] kept {len(rows)}, skipped by filter {sum(r is None for r in res)}, errors {len(errs)}", flush=True)
    for e in errs[:10]:
        print("  ERR", e, flush=True)
    out = {k: np.array([r[k] for r in rows]) for k in rows[0]}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    np.savez_compressed(a.out, **out)
    print(f"[r12_extract] wrote {a.out}", flush=True)


if __name__ == "__main__":
    main()
