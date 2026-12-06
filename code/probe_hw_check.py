"""Unit test + hardware check for probe_layers.py: compare its frame-0 depth / confidence (Big Red A100, hooks on)
with the base harness outputs of the same sequences (run_models.py, Quartz H100, no hooks).

Agreement means (i) the hooks do not change the computation and the inputs are fed as in run_models, and (ii) the
A100/H100 difference is small next to the scene/print effects the probe section reports. Printed per model:
relative depth difference (median, 99th pct, max over pixels), confidence relative difference, per-sequence
flatness score (RMS plane-fit residual / median depth, frame 0) agreement, and the scene-vs-print AUROC of mean
frame-0 confidence and of the flatness score from both machines on the same sequences.
"""
import argparse, json, os
import numpy as np
import cv2


def flatness(depth, K, res):
    """RMS residual of a least-squares plane through the back-projected frame-0 points, over median depth."""
    h, w = depth.shape
    f = K[0][0] * w / res
    u, v = np.meshgrid(np.arange(w) + 0.5 - w / 2, np.arange(h) + 0.5 - h / 2)
    z = depth.astype(np.float64)
    ok = np.isfinite(z) & (z > 0)
    P = np.stack([u[ok] * z[ok] / f, v[ok] * z[ok] / f, z[ok]], 1)
    c = P.mean(0)
    _, sv, _ = np.linalg.svd(P - c, full_matrices=False)
    return float(sv[-1] / np.sqrt(len(P)) / np.median(z[ok]))


def auroc(pos, neg):
    x = np.concatenate([pos, neg]); r = x.argsort().argsort() + 1.0
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe_npz", required=True, nargs="+")
    ap.add_argument("--ref_root", required=True, help="harness output root holding <model>/<key>.npz")
    a = ap.parse_args()
    for pf in a.probe_npz:
        d = np.load(pf)
        model = os.path.basename(pf).split("_shard")[0]
        print(f"== {model} ({pf}): feats {d['feats'].shape}, gpu {d['gpu']}, finite {np.isfinite(d['feats'].astype(np.float32)).all()}")
        rel_d, rel_c, fl = [], [], []
        for i, sd in enumerate(d["seq_dir"]):
            key = str(sd).rstrip("/").replace("/", "__")[-180:]
            r = np.load(os.path.join(a.ref_root, model, key + ".npz"))
            dz = cv2.resize(r["depth_z"][0], (74, 74), interpolation=cv2.INTER_AREA)
            cf = cv2.resize(r["conf"][0], (74, 74), interpolation=cv2.INTER_AREA)
            rel_d.append(np.abs(d["depth0"][i].astype(np.float32) - dz) / np.maximum(np.abs(dz), 1e-6))
            rel_c.append(np.abs(d["conf0"][i].astype(np.float32) - cf) / np.maximum(np.abs(cf), 1e-6))
            K = json.load(open(os.path.join(str(sd), "meta.json")))["K"]
            fl.append((flatness(d["depth0"][i].astype(np.float32), K, 518), flatness(dz, K, 518),
                       float(d["conf0"][i].astype(np.float32).mean()), float(cf.mean())))
        rel_d, rel_c, fl = np.stack(rel_d), np.stack(rel_c), np.array(fl)
        print(f"  depth rel diff: median {np.median(rel_d):.2e}  p99 {np.percentile(rel_d, 99):.2e}  max {rel_d.max():.2e}")
        print(f"  conf  rel diff: median {np.median(rel_c):.2e}  p99 {np.percentile(rel_c, 99):.2e}  max {rel_c.max():.2e}")
        print(f"  flatness score A100 vs H100: max rel diff {np.max(np.abs(fl[:, 0] - fl[:, 1]) / fl[:, 1]):.2e}, "
              f"Pearson {np.corrcoef(fl[:, 0], fl[:, 1])[0, 1]:.6f}")
        cls, s = d["cls"], d["s"]
        for lo in [0.0, 0.08]:
            sel = s >= lo if lo > 0 else s == 0
            p, q = sel & (cls == "print"), sel & (cls == "scene")
            if p.sum() and q.sum():
                print(f"  s {'>= 0.08' if lo else '== 0'} (n {p.sum()}+{q.sum()}): AUROC conf(scene>print) A100 {auroc(fl[q, 2], fl[p, 2]):.3f} H100 {auroc(fl[q, 3], fl[p, 3]):.3f}; "
                      f"AUROC flatness(print flatter) A100 {auroc(-fl[p, 0], -fl[q, 0]):.3f} H100 {auroc(-fl[p, 1], -fl[q, 1]):.3f}")
        # frame 0 differs between twins only by independent noise: at s = 0 the two classes' features should be close
        f = d["feats"].astype(np.float32)
        z = [i for i in range(len(cls)) if s[i] == 0 and cls[i] == "scene"]
        for i in z[:3]:
            j = [k for k in range(len(cls)) if cls[k] == "print" and s[k] == 0 and str(d["seq_dir"][k]).split("/")[-1] == str(d["seq_dir"][i]).split("/")[-1]]
            if j:
                dd = np.linalg.norm(f[i] - f[j[0]], axis=-1) / np.maximum(np.linalg.norm(f[i], axis=-1), 1e-6)
                print(f"  s=0 twin {str(d['seq_dir'][i]).split('/')[-1]}: rel feature diff per block (f0_patch) max {dd[:, 0].max():.3f} median {np.median(dd[:, 0]):.3f}")


if __name__ == "__main__":
    main()
