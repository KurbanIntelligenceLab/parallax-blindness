"""P1: ordinary-video windows (consecutive frames) from trajectory recordings (rgbd_to_traj.py layout: frame.NNNN.jpg,
frame.NNNN.z.npy, cams.json with K and per-frame R_cw / t_cw, valid_frac, rgb_mean), in the stimulus layout of
p1_prep_7scenes.py: N frames with a fixed stride, a square crop of side min(h, w) centred on the principal point (so the
principal point stays at the image centre, as the solver and the models assume), resized to 518; GT depth = sensor z
(0 = invalid); meta.json with K, cams relative to frame 0, s (median camera distance from frame 0 / median depth of
frame 0), src_scene. Windows are spread evenly over each recording; a window is skipped if any frame is dark
(rgb_mean < 20) or has valid_frac < 0.4.
Usage: p1_prep_traj.py --scenes LIST --out O [--n 16] [--stride 3] [--per_seq 4] [--tag test]
"""
import argparse, json, os
import numpy as np
import cv2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", required=True, help="text file, one recording directory per line")
    ap.add_argument("--out", required=True); ap.add_argument("--tag", default="test")
    ap.add_argument("--n", type=int, default=16); ap.add_argument("--stride", type=int, default=3)
    ap.add_argument("--per_seq", type=int, default=4); ap.add_argument("--res", type=int, default=518)
    a = ap.parse_args()
    lst = []
    for sdir in [l.strip() for l in open(a.scenes) if l.strip()]:
        m = json.load(open(os.path.join(sdir, "cams.json")))
        K0 = np.array(m["K"], dtype=np.float64); fr = m["frames"]
        ids = sorted(int(k) for k in fr)
        span = (a.n - 1) * a.stride + 1
        ok = lambda i: str(i) in fr and fr[str(i)].get("rgb_mean", 255) >= 20 and fr[str(i)].get("valid_frac", 1) >= 0.4
        cands = [s for s in range(ids[0], ids[-1] - span + 2) if all(ok(s + k * a.stride) for k in range(a.n))]
        if not cands:
            print("no window", sdir); continue
        pick = [cands[int(round(t))] for t in np.linspace(0, len(cands) - 1, a.per_seq)]
        pick = sorted(set(pick))
        im0 = cv2.imread(os.path.join(sdir, f"frame.{ids[0]:04d}.jpg")); h, w = im0.shape[:2]
        side = min(h, w)
        x0 = int(np.clip(round(K0[0, 2] - (side - 1) / 2), 0, w - side)); y0 = int(np.clip(round(K0[1, 2] - (side - 1) / 2), 0, h - side))
        sc = a.res / side
        K = [[K0[0, 0] * sc, 0, (K0[0, 2] - x0 + 0.5) * sc - 0.5], [0, K0[1, 1] * sc, (K0[1, 2] - y0 + 0.5) * sc - 0.5], [0, 0, 1]]
        scene = os.path.basename(sdir.rstrip("/"))
        for st in pick:
            od = os.path.join(a.out, f"{a.tag}_n{a.n}_st{a.stride}", f"{scene}_{st:05d}")
            os.makedirs(od, exist_ok=True)
            fids = [st + k * a.stride for k in range(a.n)]
            Ds, cams_w = [], []
            for k, fi in enumerate(fids):
                im = cv2.imread(os.path.join(sdir, f"frame.{fi:04d}.jpg"))[y0:y0 + side, x0:x0 + side]
                z = np.load(os.path.join(sdir, f"frame.{fi:04d}.z.npy")).astype(np.float32)[y0:y0 + side, x0:x0 + side]
                z[~np.isfinite(z) | (z <= 0)] = 0
                cv2.imwrite(os.path.join(od, f"{k:02d}.png"), cv2.resize(im, (a.res, a.res), interpolation=cv2.INTER_AREA))
                Ds.append(cv2.resize(z, (a.res, a.res), interpolation=cv2.INTER_NEAREST))
                cams_w.append((np.array(fr[str(fi)]["R_cw"]), np.array(fr[str(fi)]["t_cw"])))
            R0, t0 = cams_w[0]
            cams = []
            for Rk, tk in cams_w:                              # x_k = R X0 + t, X0 in frame-0 camera coordinates
                R = Rk @ R0.T
                cams.append({"R_cw": R.tolist(), "t_cw": (tk - R @ t0).tolist()})
            g0 = Ds[0][Ds[0] > 0]
            dist = np.median([np.linalg.norm(c["t_cw"]) for c in cams[1:]])
            np.savez_compressed(os.path.join(od, "gt_depth.npz"), depth=np.stack(Ds).astype(np.float16))
            json.dump({"family": "traj_video", "cls": "scene", "K": K, "cams": cams, "s": float(dist / np.median(g0)) if len(g0) else float("nan"),
                       "src_scene": scene, "n_frames": a.n, "src_frames": fids}, open(os.path.join(od, "meta.json"), "w"))
            lst.append(od)
    with open(os.path.join(a.out, f"list_{a.tag}_n{a.n}_st{a.stride}.txt"), "w") as f:
        f.write("\n".join(lst) + "\n")
    print(len(lst), "windows")


if __name__ == "__main__":
    main()
