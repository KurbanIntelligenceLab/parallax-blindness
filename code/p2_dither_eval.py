"""P2: evaluate dithered readouts (p2_dither.py). For offset subsets n = 1 (no dither), 2 (offsets {0, 7}^2) and 4
(all 16): readout = mean (and median) over offsets of the shifted-back positions; EPE vs GT on confident points
(mean window mass above the per-frame median, forward-backward <= 1 patch) by class and s; and writes
p2_attn_corr-format npz dirs (<out_root>/<variant>/) so p2_rba_attn.py --readout_l 0 --readout_m 0 can run the
plane-vs-relief test on them."""
import argparse, glob, os
import numpy as np
from p2_common import gt_corr, seq_info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_dir", required=True); ap.add_argument("--out_root", required=True)
    a = ap.parse_args()
    acc = {}
    for f in sorted(glob.glob(os.path.join(a.in_dir, "*.npz"))):
        z = dict(np.load(f, allow_pickle=True)); sd = str(z["seq_dir"]); inf = seq_info(sd)
        offs = z["offsets"]; pos = z["pos"].astype(np.float64); mass = z["mass"].astype(np.float64)
        subsets = {"n1": [0], "n2": [i for i, o in enumerate(offs) if set(o) <= {0, 7}], "n4": list(range(len(offs)))}
        _, K, xy0, xyk, val = gt_corr(sd)
        for name, idx in subsets.items():
            for red in ("mean", "med"):
                p = pos[idx].mean(0) if red == "mean" else np.median(pos[idx], 0)
                m = mass[idx].mean(0)
                v = f"{name}_{red}"
                od = os.path.join(a.out_root, v); os.makedirs(od, exist_ok=True)
                np.savez_compressed(os.path.join(od, os.path.basename(f)), pos=p[None, None].astype(np.float32),
                                    mass=m[None, None].astype(np.float32), bwd=z["bwd"][None, None],
                                    **{k: z[k] for k in ("depth_z", "conf", "cam_trans", "cam_quats", "focal_px", "res", "seq_dir")})
                for k in range(len(xyk)):
                    ok = val[k] & (m[k] >= np.quantile(m[k], 0.5)) & (z["bwd"][k] <= 1)
                    if ok.sum() < 30:
                        continue
                    e = np.linalg.norm(p[k][ok] - xyk[k][ok], axis=1)
                    acc.setdefault((v, inf["cls"], inf["s"]), []).append((np.median(e), (e < 3).mean()))
    print("variant  cls   s     EPE   <3px")
    for (v, cls, s), r in sorted(acc.items()):
        r = np.array(r); print(f"{v:8s} {cls:5s} {s:<5.2f} {np.median(r[:, 0]):5.2f} {np.median(r[:, 1]):.2f}")


if __name__ == "__main__":
    main()
