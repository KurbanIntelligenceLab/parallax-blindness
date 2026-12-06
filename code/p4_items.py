"""P4: DTU item list (pi3 mv_recon protocol: 22 test scans, every 5th image = DTU_mv-recon_seq-id-map-kf5.json, 10 views).

Data: Spann3R's preprocessed MVSNet DTU test set (dtu_test_mvsnet.zip: images 1600x1200, rendered depth .npy in mm,
binary_masks, MVSNet cams = w2c extrinsic + K). GT as pi3 datasets/dtu.py: mask (nearest-resized to the depth grid,
> 0.5, eroded by a 10x10 kernel) times depth; NaN -> 0 (invalid). p4_eval.load_gt reads it at stride 4 (300 x 400).
Usage: p4_items.py --root DTU_DIR --out FILE.json
"""
import argparse, json, os
import numpy as np

SCANS = [1, 4, 9, 10, 11, 12, 13, 15, 23, 24, 29, 32, 33, 34, 48, 49, 62, 75, 77, 110, 114, 118]
IDS = list(range(0, 50, 5))


def load_cam(p):
    w = open(p).read().split()
    E = np.array(w[1:17], float).reshape(4, 4)
    K = np.array(w[18:27], float).reshape(3, 3)
    return E, K


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    items = []
    for sc in SCANS:
        d = os.path.join(a.root, f"scan{sc}")
        cams = [load_cam(os.path.join(d, "cams", f"{i:08d}_cam.txt")) for i in IDS]
        items.append({"id": f"dtu_kf5_scan{sc}", "bench": "dtu", "setting": "kf5", "group": f"scan{sc}", "seq": f"scan{sc}",
                      "frames": IDS, "paths": [os.path.join(d, "images", f"{i:08d}.jpg") for i in IDS],
                      "gt_w2c": [c[0][:3].tolist() for c in cams], "gt_K": [c[1].tolist() for c in cams],
                      "gt_hw": [1200, 1600],
                      "depth": {"kind": "dtu", "files": [os.path.join(d, "depths", f"{i:08d}.npy") for i in IDS],
                                "masks": [os.path.join(d, "binary_masks", f"{i:08d}.png") for i in IDS]}})
    json.dump(items, open(a.out, "w"))
    print(len(items), "items ->", a.out)


if __name__ == "__main__":
    main()
