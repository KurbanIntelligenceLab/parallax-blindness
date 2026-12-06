"""Follow-up 21 Oct: copy run_models outputs for a list into a new root with depth_z and conf set to 0 outside
rows y0..y1-1 (all frames), so the square-input run is analysed on exactly the region the 512 x 384 crop
control sees (run_crop_control.py). Depth 0 is excluded by every analysis mask (pred > 0).
"""
import argparse, os
import numpy as np

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--src_root", required=True); ap.add_argument("--dst_root", required=True)
    ap.add_argument("--models", nargs="+", required=True); ap.add_argument("--list", required=True)
    ap.add_argument("--y0", type=int, default=64); ap.add_argument("--y1", type=int, default=448)
    a = ap.parse_args()
    seqs = [l.strip() for l in open(a.list) if l.strip()]
    for m in a.models:
        os.makedirs(os.path.join(a.dst_root, m), exist_ok=True); n = 0
        for sd in seqs:
            key = sd.rstrip("/").replace("/", "__")[-180:] + ".npz"
            f = os.path.join(a.src_root, m, key)
            if not os.path.exists(f):
                continue
            z = dict(np.load(f, allow_pickle=True))
            for k in ("depth_z", "conf"):
                x = z[k].copy(); assert x.shape[-2] == 512, x.shape
                x[..., :a.y0, :] = 0; x[..., a.y1:, :] = 0; z[k] = x
            z["mask_rows"] = np.array([a.y0, a.y1])
            np.savez_compressed(os.path.join(a.dst_root, m, key), **z); n += 1
        print(m, "copied", n, "of", len(seqs), flush=True)
