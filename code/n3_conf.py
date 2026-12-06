"""N3a comparator: the base model's own confidence per window, for the rows of a rigor table (rigor_extract.py).

Definition as conf_auroc.py / analyze_all.f1_rows: mean confidence of frame 0 over the central 80 % mask where the scene twin's GT
depth and the prediction are positive. Reads the base harness outputs (<model_dir>/<key>.npz, key = seq_dir with / -> __).
Usage: n3_conf.py --table tables/test_vggt.npz --model_dir $S/outputs/harness/base/vggt --out conf_test.npz [--workers 32]"""
import argparse, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze_all import load_out, conf2d, central_mask, resize_to


def one(sd_model):
    sd, model_dir = sd_model
    try:
        z = load_out(model_dir, sd)
        if z is None:
            return np.nan
        gt = np.load(os.path.join(sd.replace("/print/", "/scene/"), "gt_depth.npz"))["depth"][0].astype(np.float32)
        pred = z["depth_z"][0]; h, w = pred.shape
        m = central_mask(h, w) & (resize_to(gt, h, w) > 0) & (pred > 0)
        return float(np.mean(conf2d(z)[m])) if m.any() else np.nan
    except Exception:
        return np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", required=True); ap.add_argument("--model_dir", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "8")))
    a = ap.parse_args()
    Z = np.load(a.table)
    from multiprocessing import Pool
    with Pool(a.workers) as pool:
        conf = np.array(pool.map(one, [(str(sd), a.model_dir) for sd in Z["seq_dir"]], chunksize=16))
    np.savez(a.out, fname=Z["fname"], conf=conf)
    print(f"[conf] {a.table}: {int(np.isfinite(conf).sum())} / {len(conf)} rows with a value", flush=True)


if __name__ == "__main__":
    main()
