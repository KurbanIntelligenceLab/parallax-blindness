"""Compact per-sequence table of the decision-free RBA-select fields, for the rigour analysis (rigor_tables.py).

Reads only the small members of the refine_ba.py --decision select --lr_thresh inf --regions 3 outputs (np.load is lazy,
the big depth maps are never decompressed): rba_gate, rba_hyp (costs free/1/0/-1, sigma, LR0, LR-1, n), rba_hyp_params,
rba_regions (3x3 gains and point counts), rba_regions_cost, rba_lam_se, rba_params, rba_info (frame, rotation misfit,
fit misfit, evidence flag), cls_stats (classical two-view statistics on the RAFT points, VGGT runs only), ra_flag,
ra_runtime_s, runtime_s (the model's own inference time), ra_pose_err. Joins meta.json (s, class, achieved s, median depth,
rotation) and, when given, the SIFT off-plane fraction of classical_stats.jsonl (the "classical" baseline of the dev
sweeps). One row per sequence; rows whose seq_dir does not contain --filter are skipped.
Usage: rigor_extract.py --raw_dir DIR --out OUT.npz [--filter f1_ood_v2] [--sift a.jsonl b.jsonl] [--workers 32]"""
import argparse, glob, json, os
from multiprocessing import Pool
import numpy as np

_SIFT = {}
_KMAX = 9


def _get(z, k, shape):
    return np.asarray(z[k], dtype=np.float64).reshape(shape) if k in z.files else np.full(shape, np.nan)


def _regions(z, kmax):
    """rba_regions [K, 2] (gain, point count) padded with NaN to kmax rows (K = G*G grid cells; 9 for the frozen rule)."""
    out = np.full((kmax, 2), np.nan)
    if "rba_regions" in z.files:
        r = np.asarray(z["rba_regions"], np.float64).reshape(-1, 2)
        out[:min(len(r), kmax)] = r[:kmax]
    return out


def _one(args):
    f, flt = args
    try:
        z = np.load(f, allow_pickle=True)
        sd = str(z["seq_dir"]).rstrip("/")
        if flt not in sd:
            return None
        meta = json.load(open(sd + "/meta.json"))
    except Exception as e:                                      # unreadable file: reported by the caller
        return ("ERR", f, repr(e))
    info = _get(z, "rba_info", (-1, 4)) if "rba_info" in z.files else np.full((3, 4), np.nan)
    info3 = np.full((3, 4), np.nan); n = min(len(info), 3); info3[:n] = info[:n]
    cs = np.full((3, 6), np.nan)
    if "cls_stats" in z.files:
        c = np.asarray(z["cls_stats"], np.float64).reshape(-1, 6); cs[:min(len(c), 3)] = c[:3]
    pe = np.full((3, 3), np.nan)
    if "ra_pose_err" in z.files:
        c = np.asarray(z["ra_pose_err"], np.float64).reshape(-1, 3); pe[:min(len(c), 3)] = c[:3]
    rot = meta.get("rot_deg")
    return dict(
        fname=os.path.basename(f), seq_dir=sd, item=os.path.basename(sd), cls=meta["cls"], s=float(meta["s"]),
        s_ach=float(meta.get("s_achieved", np.nan)), zmed=float(meta.get("z_med", np.nan)),
        rot_max=float(np.max(rot)) if rot else np.nan, src_scene=str(meta.get("src_scene", "")),
        proc="rn" if ("_rn/" in sd) else "raw", has_rba=int("rba_hyp" in z.files),
        gate=int(z["rba_gate"]) if "rba_gate" in z.files else -1, flag=int(z["ra_flag"]) if "ra_flag" in z.files else -1,
        runtime=float(z["ra_runtime_s"]) if "ra_runtime_s" in z.files else np.nan,
        model_runtime=float(z["runtime_s"]) if "runtime_s" in z.files else np.nan,
        hyp=_get(z, "rba_hyp", (8,)), hyp_params=_get(z, "rba_hyp_params", (3, 4)), regions=_regions(z, _KMAX),
        regions_cost=float(z["rba_regions_cost"]) if "rba_regions_cost" in z.files else np.nan,
        lam_se=_get(z, "rba_lam_se", (2,)), params=_get(z, "rba_params", (5,)), info=info3, cls_stats=cs, pose_err=pe,
        decision=float(z["rba_decision"]) if "rba_decision" in z.files else np.nan,
        sift_opf=_SIFT.get(sd, np.nan))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw_dir", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--filter", default="f1_ood"); ap.add_argument("--sift", nargs="*", default=[])
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "8")))
    ap.add_argument("--kmax", type=int, default=9, help="rows kept of rba_regions (9 = 3x3 grid; 36 for the richness runs)")
    a = ap.parse_args()
    global _KMAX
    _KMAX = a.kmax
    for p in a.sift:
        for l in open(p):
            j = json.loads(l)
            _SIFT[j["seq_dir"].rstrip("/")] = np.nan if j["off_plane"] is None else float(j["off_plane"])
    files = sorted(glob.glob(os.path.join(a.raw_dir, "*.npz")))
    print(f"[rigor_extract] {a.raw_dir}: {len(files)} files, sift entries {len(_SIFT)}", flush=True)
    with Pool(a.workers) as pool:
        res = pool.map(_one, [(f, a.filter) for f in files], chunksize=32)
    errs = [r for r in res if isinstance(r, tuple)]
    rows = [r for r in res if isinstance(r, dict)]
    print(f"[rigor_extract] kept {len(rows)}, skipped by filter {sum(r is None for r in res)}, errors {len(errs)}", flush=True)
    for e in errs[:10]:
        print("  ERR", e, flush=True)
    out = {k: np.array([r[k] for r in rows]) for k in rows[0]}      # strings become fixed-width unicode (no pickle)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    np.savez_compressed(a.out, **out)
    print(f"[rigor_extract] wrote {a.out}", flush=True)


if __name__ == "__main__":
    main()
