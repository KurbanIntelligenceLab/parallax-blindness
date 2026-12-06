"""F9: model focal and per-frame rotation of the model cameras, from the small members of refine_ba.py outputs (read-only).

For every npz of a decision-free RBA run it keeps focal_px[0] (px of the depth grid) and the angle between the model cameras
0 and k (cam_quats, quaternions x y z w), k = 1..3 (NaN padded). These are the test-time quantities of the displacement
D_k = f0 * theta_k + rho_k of the F9 fit check (pilot/src/f9_fitcheck.py). The large depth maps are never read.

Usage: f9_extract_cams.py --dir DIR --out OUT.npz [--workers 6]
Output npz: fname [n] (npz base name), focal [n], rot_deg [n, 3], n_frames [n].
"""
import argparse, glob, os
from multiprocessing import Pool
import numpy as np


def one(f):
    try:
        z = np.load(f, allow_pickle=True)
        q = np.asarray(z["cam_quats"], float).reshape(-1, 4)
        q = q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
        ang = 2 * np.degrees(np.arccos(np.clip(np.abs(q[1:] @ q[0]), 0.0, 1.0)))
        out = np.full(3, np.nan); out[:min(3, len(ang))] = ang[:3]
        return os.path.basename(f), float(np.asarray(z["focal_px"], float).reshape(-1)[0]), out, len(q)
    except Exception as e:
        return ("ERR", f, repr(e)[:120])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True); ap.add_argument("--out", required=True); ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    files = sorted(glob.glob(os.path.join(a.dir, "*.npz")))
    print(f"[f9_extract_cams] {a.dir}: {len(files)} files", flush=True)
    with Pool(a.workers) as pool:
        res = pool.map(one, files, chunksize=64)
    errs = [r for r in res if r[0] == "ERR"]
    ok = [r for r in res if r[0] != "ERR"]
    print(f"[f9_extract_cams] ok {len(ok)} errors {len(errs)}", flush=True)
    for e in errs[:5]:
        print("  ERR", e, flush=True)
    np.savez_compressed(a.out, fname=np.array([r[0] for r in ok]), focal=np.array([r[1] for r in ok]), rot_deg=np.array([r[2] for r in ok]),
                        n_frames=np.array([r[3] for r in ok]))
    print("[f9_extract_cams] wrote", a.out, flush=True)


if __name__ == "__main__":
    main()
