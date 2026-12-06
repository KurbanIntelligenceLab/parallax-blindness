"""Print the decision statistic for every smoke-test output (quick sanity check)."""
import glob, json, os, sys
import numpy as np
from score import stat_f2
from analyze_all import plane_resid, central_mask, resize_to

root = sys.argv[1]
for m in sys.argv[2:]:
    for f in sorted(glob.glob(os.path.join(root, m, "*.npz"))):
        z = np.load(f, allow_pickle=True)
        sd = str(z["seq_dir"]); meta = json.load(open(os.path.join(sd, "meta.json")))
        pred = z["depth_z"][0]; h, w = pred.shape
        fam = meta["family"]
        if fam == "F2":
            t = stat_f2(pred, np.asarray(meta["uv"][0]), meta["relief_dome_ref"])
            tag = os.path.basename(os.path.dirname(sd))
        elif fam == "F1":
            gt = np.load(sd.replace("/print/", "/scene/") + "/gt_depth.npz")["depth"][0].astype(np.float32)
            gt = resize_to(gt, h, w); mm = central_mask(h, w) & (gt > 0) & (pred > 0)
            t = plane_resid(1 / pred, mm) / plane_resid(1 / gt, mm)
            tag = f"F1 {meta['cls']} s={meta['s']:.2f}"
        else:
            gt = resize_to(np.load(sd + "/gt_depth_ref.npz")["depth"].astype(np.float32), h, w)
            mm = central_mask(h, w) & (gt > 0) & (pred > 0)
            t = plane_resid(1 / pred, mm)
            tag = f"TUM {'flat' if meta['flat'] else '3D'} s={meta['s_target']:.3f} gt_relief={plane_resid(1 / gt, mm):.3f}"
        fov = float(np.degrees(2 * np.arctan((z["res"] / 2) / np.nanmedian(z["focal_px"]))))
        print(f"{m:12s} {tag:45s} t={t:+.3f} fov_pred={fov:5.1f} rt={float(z['runtime_s']):.2f}s")
