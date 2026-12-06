"""Follow-up 21 Oct: Pi3X calls the textured hollow face convex again at s = 0.16 (25/25) after calling it
hollow at s = 0.04-0.08. Wrapper / orientation bug or model behaviour?

For a few seeds and both classes at the given levels, from the saved frame-0 depth (run_models output):
  t        = corr(predicted depth on the face, convex GT depth)  (the harness statistic; > 0 = convex answer)
  near_far = mean predicted depth on the GT-nose region (25% of face pixels nearest in the convex GT) minus mean
             predicted depth on the GT-rim region (25% farthest), divided by the face's mean predicted depth.
             < 0: the nose region is nearer (convex shape); > 0: the nose region is farther (hollow shape).
  The same near_far on the stimulus's own GT depth is the sanity check of the stimulus orientation, and the
  predicted depth range (min > 0?) checks for a sign flip of the output.
Also: one image per seed: input frames 0 and V-1, GT depth, predicted depth (face masked, near = bright).
"""
import argparse, json, os
import numpy as np
import cv2
from analyze_all import load_out, resize_to


def face_stats(pred, gt_convex, gt_own, dist):
    face = (gt_convex > 0) & (gt_convex < 1.5 * dist)
    zc = gt_convex[face]; lo, hi = np.quantile(zc, [0.25, 0.75])
    nose, rim = face & (gt_convex <= lo), face & (gt_convex >= hi)
    a_, b_ = pred[face] - pred[face].mean(), zc - zc.mean()
    t = float((a_ * b_).sum() / np.sqrt((a_ * a_).sum() * (b_ * b_).sum() + 1e-12))
    nf = lambda d: float((d[nose].mean() - d[rim].mean()) / d[face].mean())
    return {"t": t, "near_far_pred": nf(pred), "near_far_gt_own": nf(gt_own), "pred_face_min": float(pred[face].min()),
            "pred_face_max": float(pred[face].max()), "n_face_px": int(face.sum())}


def depth_img(d, mask, size=256):
    v = np.zeros_like(d, dtype=np.float32)
    if mask.any():
        lo, hi = np.quantile(d[mask], [0.02, 0.98]); v[mask] = 1 - np.clip((d[mask] - lo) / max(hi - lo, 1e-9), 0, 1)
    im = cv2.applyColorMap((v * 255).astype(np.uint8), cv2.COLORMAP_VIRIDIS); im[~mask] = 40
    return cv2.resize(im, (size, size), interpolation=cv2.INTER_NEAREST)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_root", required=True); ap.add_argument("--model", default="pi3x")
    ap.add_argument("--stim", required=True, help="e.g. R/stimuli/f3tex_pilot")
    ap.add_argument("--levels", default="0.08,0.16"); ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--out", required=True, help="output prefix (.json and .png)")
    ap.add_argument("--no_img", action="store_true")
    a = ap.parse_args()
    md = os.path.join(a.out_root, a.model)
    rows, tiles = [], []
    for sd_i in [int(x) for x in a.seeds.split(",")]:
        line = []
        for s in [float(x) for x in a.levels.split(",")]:
            for cls in ["convex", "hollow"]:
                sd = os.path.join(a.stim, f"s{s:.4f}", cls, f"r{sd_i:03d}")
                z = load_out(md, sd); meta = json.load(open(os.path.join(sd, "meta.json")))
                pred = z["depth_z"][0]
                gtc = resize_to(np.load(os.path.join(sd.replace("/hollow/", "/convex/"), "gt_depth.npz"))["depth"][0].astype(np.float32), *pred.shape)
                gto = resize_to(np.load(os.path.join(sd, "gt_depth.npz"))["depth"][0].astype(np.float32), *pred.shape)
                r = {"seed": sd_i, "s": s, "cls": cls, **face_stats(pred, gtc, gto, meta["dist"])}
                rows.append(r); print(json.dumps(r), flush=True)
                face = (gtc > 0) & (gtc < 1.5 * meta["dist"])
                f0 = cv2.resize(cv2.imread(os.path.join(sd, "00.png")), (256, 256))
                fl = cv2.resize(cv2.imread(sorted([os.path.join(sd, f) for f in os.listdir(sd) if f.endswith(".png")])[-1]), (256, 256))
                tile = np.concatenate([f0, fl, depth_img(gto, face), depth_img(pred, face)], 0)
                cv2.putText(tile, f"r{sd_i} s={s} {cls}", (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
                cv2.putText(tile, f"t={r['t']:+.2f} nf={r['near_far_pred']:+.3f}", (5, 1004), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                line.append(tile)
        tiles.append(np.concatenate(line, 1))
    if not a.no_img:
        cv2.imwrite(a.out + ".png", np.concatenate(tiles, 0))
    json.dump(rows, open(a.out + ".json", "w"), indent=1)
    print("rows: frame 0 | last frame | GT depth (own class) | predicted depth; near = bright; saved", a.out + ".png")
