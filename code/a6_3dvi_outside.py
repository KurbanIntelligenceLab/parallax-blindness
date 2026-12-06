"""A6 step 3, collateral check: the frozen rule flattens frame 0 as a whole (one plane for the crop), but the 3DVI crops also hold real 3D
objects next to the illusion region (apple, cup, box ...). a6_3dvi.py measures the relief only inside the illusion mask; this script
measures what the switch does to the REST of the crop, against the L515 GT disparity (valid on the whole crop).

Per sequence (stereo and multi): inverse depth of frame 0, base and after rba_apply, against the GT disparity on the pixels outside the
illusion mask (mask eroded by 15 px at 518 px resolution): scale-free error  e = median |a * rho - d| / d  with one scale a = median(d / rho)
per sequence and depth map (the same scale rule as the depth metrics of the harness), and the same on the whole crop. Reports, for the
frames the rule switched and for all frames, the median error before / after and the share of switched frames whose outside-mask error grew.
Usage: a6_3dvi_outside.py --out $A6/3dvi --run $A6/outputs/3dvi_ms --run_multi $A6/outputs/3dvi_multi --json O.json
"""
import argparse, json, os
import numpy as np
import cv2
from a6_common import seq_key, rule_record


def err(depth, disp, region):
    m = region & (depth > 0) & np.isfinite(disp) & (disp > 0)         # the L515 disparity holds inf where it had no return
    if m.sum() < 200:
        return float("nan")
    rho = 1.0 / depth[m]; d = disp[m]
    a = np.median(d / rho)
    return float(np.median(np.abs(a * rho - d) / d))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True); ap.add_argument("--run", required=True); ap.add_argument("--run_multi", default=None)
    ap.add_argument("--json", required=True)
    a = ap.parse_args()
    res = {}
    for mode in ("stereo", "multi"):
        run = a.run_multi if (mode == "multi" and a.run_multi) else a.run
        rows = []
        for sd in [l.strip() for l in open(os.path.join(a.out, f"list_{mode}.txt")) if l.strip()]:
            k = seq_key(sd)
            fb, ff, fr = (os.path.join(run, d, "vggt", k + ".npz") for d in ("base", "final", "rba_raw"))
            if not (os.path.exists(fb) and os.path.exists(ff) and os.path.exists(fr)):
                continue
            rec = rule_record(dict(np.load(fr, allow_pickle=True)))
            pb = np.load(fb, allow_pickle=True)["depth_z"][0].astype(np.float64); pf = np.load(ff, allow_pickle=True)["depth_z"][0].astype(np.float64)
            g = np.load(os.path.join(sd, "gt.npz")); h, w = pb.shape
            mask = cv2.resize(g["mask"].astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
            disp = cv2.resize(g["disp"].astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST).astype(np.float64)
            outside = ~cv2.dilate(mask.astype(np.uint8), np.ones((31, 31), np.uint8)).astype(bool)
            meta = json.load(open(os.path.join(sd, "meta.json")))
            rows.append({"name": os.path.basename(sd), "scene": meta["scene"], "cat": meta["category"], "switch": bool(rec["switch"]),
                         "mask_frac": meta["mask_frac"], "n_out": int(outside.sum()),
                         "e_out_base": err(pb, disp, outside), "e_out_final": err(pf, disp, outside),
                         "e_all_base": err(pb, disp, np.ones_like(mask)), "e_all_final": err(pf, disp, np.ones_like(mask))})
        res[mode] = rows
        sw = [r for r in rows if r["switch"] and r["e_out_base"] == r["e_out_base"] and r["e_out_final"] == r["e_out_final"]]
        al = [r for r in rows if r["e_out_base"] == r["e_out_base"] and r["e_out_final"] == r["e_out_final"]]
        med = lambda rr, k: float(np.median([r[k] for r in rr])) if rr else float("nan")
        print(f"{mode}: n={len(rows)}; frames with enough outside-mask pixels {len(al)}; switched {len(sw)}")
        print(f"  outside-mask error, switched frames: base {med(sw, 'e_out_base'):.3f} -> after {med(sw, 'e_out_final'):.3f}; grew in "
              f"{np.mean([r['e_out_final'] > r['e_out_base'] + 1e-6 for r in sw]) if sw else float('nan'):.2f} of them")
        print(f"  outside-mask error, all frames:      base {med(al, 'e_out_base'):.3f} -> after {med(al, 'e_out_final'):.3f}")
        for cat in sorted({r["cat"] for r in sw}):
            cs = [r for r in sw if r["cat"] == cat]
            print(f"    {cat}: switched {len(cs)}  base {med(cs, 'e_out_base'):.3f} -> {med(cs, 'e_out_final'):.3f}  (whole crop {med(cs, 'e_all_base'):.3f} -> {med(cs, 'e_all_final'):.3f})")
    json.dump(res, open(a.json, "w"), indent=1, default=float)
    print("saved", a.json)


if __name__ == "__main__":
    main()
