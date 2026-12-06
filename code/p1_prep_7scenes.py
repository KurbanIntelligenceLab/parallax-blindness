"""P1 Q3: 7-Scenes test sequences -> windows in the stimulus layout used by run_models.py / p1_flow.py / p1_solve.py.

Each window: N frames with a fixed frame stride, centre-cropped 480x480 and resized to 518x518 (square, aspect kept),
NN.png; gt_depth.npz {"depth": [N, 518, 518] float16, metres, 0 = invalid}; meta.json with K (colour intrinsics 525 px,
principal point at the centre, scaled to the crop), cams (R_cw, t_cw of each frame relative to frame 0, from the
camera-to-world pose files), s (median camera distance from frame 0 / median GT depth of frame 0) and src_scene.
7-Scenes depth is not registered to colour; as in the common evaluations (Spann3R / CUT3R) it is used as if it were.
Usage: p1_prep_7scenes.py --root D --out O [--n 16] [--stride 4] [--per_seq 5]
"""
import argparse, glob, json, os
import numpy as np
import cv2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=16); ap.add_argument("--stride", type=int, default=4)
    ap.add_argument("--per_seq", type=int, default=5); ap.add_argument("--res", type=int, default=518)
    a = ap.parse_args()
    lst = []
    for scene in sorted(os.listdir(a.root)):
        sp = os.path.join(a.root, scene)
        if not os.path.isfile(os.path.join(sp, "TestSplit.txt")):
            continue
        for seq in sorted(glob.glob(os.path.join(sp, "seq-*"))):
            frames = sorted(glob.glob(os.path.join(seq, "frame-*.color.png")))
            span = (a.n - 1) * a.stride + 1
            if len(frames) < span:
                continue
            starts = np.linspace(0, len(frames) - span, a.per_seq).astype(int)
            for st in starts:
                name = f"{scene}_{os.path.basename(seq)}_{st:04d}"
                od = os.path.join(a.out, f"n{a.n}_st{a.stride}", name)
                os.makedirs(od, exist_ok=True)
                ids = [int(st) + k * a.stride for k in range(a.n)]
                Ds, Ps = [], []
                for k, fi in enumerate(ids):
                    base = frames[fi][:-len(".color.png")]
                    im = cv2.imread(base + ".color.png")
                    d = cv2.imread(base + ".depth.png", cv2.IMREAD_UNCHANGED).astype(np.float32)
                    d[d >= 65535] = 0; d /= 1000.0
                    h, w = im.shape[:2]; x0 = (w - h) // 2
                    im = cv2.resize(im[:, x0:x0 + h], (a.res, a.res), interpolation=cv2.INTER_AREA)
                    d = cv2.resize(d[:, x0:x0 + h], (a.res, a.res), interpolation=cv2.INTER_NEAREST)
                    cv2.imwrite(os.path.join(od, f"{k:02d}.png"), im)
                    Ds.append(d); Ps.append(np.loadtxt(base + ".pose.txt"))
                sc = a.res / 480.0
                K = [[525.0 * sc, 0, (a.res - 1) / 2], [0, 525.0 * sc, (a.res - 1) / 2], [0, 0, 1]]
                T0 = Ps[0]
                cams = []
                for P in Ps:                                  # x_k = R_cw X0 + t_cw, X0 in frame-0 camera coordinates
                    Tk0 = np.linalg.inv(P) @ T0
                    cams.append({"R_cw": Tk0[:3, :3].tolist(), "t_cw": Tk0[:3, 3].tolist()})
                g0 = Ds[0][Ds[0] > 0]
                dist = np.median([np.linalg.norm(np.array(c["t_cw"])) for c in cams[1:]])
                s = float(dist / np.median(g0)) if len(g0) else float("nan")
                np.savez_compressed(os.path.join(od, "gt_depth.npz"), depth=np.stack(Ds).astype(np.float16))
                json.dump({"family": "7scenes", "cls": "scene", "K": K, "cams": cams, "s": s, "src_scene": scene, "n_frames": a.n,
                           "src_frames": ids, "seq": os.path.basename(seq)}, open(os.path.join(od, "meta.json"), "w"))
                lst.append(od)
    with open(os.path.join(a.out, f"list_n{a.n}_st{a.stride}.txt"), "w") as f:
        f.write("\n".join(lst) + "\n")
    print(len(lst), "windows")


if __name__ == "__main__":
    main()
