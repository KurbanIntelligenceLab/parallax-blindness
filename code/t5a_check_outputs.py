"""Completeness / integrity check of run_models.py outputs for one model and one sequence list.

For every sequence: the npz exists, loads, has the expected fields, depth_z has one map per input frame,
and the fraction of non-finite depth values. Lists missing / unreadable files (e.g. a file written by two
jobs at once) so they can be re-run with --skip_existing after deletion.
"""
import argparse, glob, json, os
import numpy as np

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_root", required=True)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--list", required=True)
    ap.add_argument("--report", required=True)
    ap.add_argument("--n_frames", type=int, default=None, help="expected depth maps per file (default: number of input frames; 1 for run_netonly.py)")
    a = ap.parse_args()
    seqs = [l.strip() for l in open(a.list) if l.strip()]
    rep = {}
    for m in a.models:
        missing, bad, nonfinite = [], [], 0
        for sd in seqs:
            f = os.path.join(a.out_root, m, sd.rstrip("/").replace("/", "__")[-180:] + ".npz")
            if not os.path.exists(f):
                missing.append(sd); continue
            try:
                z = np.load(f, allow_pickle=True)
                d = z["depth_z"]; _ = z["conf"], z["cam_trans"], z["cam_quats"], z["focal_px"]
                n_in = a.n_frames or len(glob.glob(os.path.join(sd, "[0-9][0-9].png")))
                assert d.shape[0] == n_in, (d.shape, n_in)
                nonfinite += int(not np.isfinite(d).all())
            except Exception as e:
                bad.append([f, repr(e)[:200]])
        rep[m] = {"n_list": len(seqs), "n_missing": len(missing), "n_bad": len(bad), "n_with_nonfinite_depth": nonfinite,
                  "missing_examples": missing[:5], "bad": bad}
        print(m, json.dumps({k: v for k, v in rep[m].items() if k != "bad"}), "bad:", bad[:5], flush=True)
    json.dump(rep, open(a.report, "w"), indent=1)
