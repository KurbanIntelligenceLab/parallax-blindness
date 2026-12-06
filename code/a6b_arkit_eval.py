"""A6b: ARKitScenes TV / monitor windows with the frozen RBA-select rule, whole-frame decision (no tuning, no method code).

Per window (sq: square crop centred on the TV; ns: whole upright frame) and per s: the base VGGT relief inside the planar region (the screen face of the
3D box, flat by construction; frame-0 mask), the relief of the rest of the crop (the room, real 3D), and the frozen rule's decision on the whole frame
(rule_record of the decision-free fields). "Base reads the TV region as 3D" = q > 0.5 with q = r_mask / 0.02 (a planar region has no GT relief to put
under the floor of the harness q, see a6_common). A switched frame 0 is an exact plane: r_mask = 0.

Usage: a6b_arkit_eval.py --root $A6B/ark --run_sq $A6B/ark/outputs/sq --run_ns $A6B/ark/outputs/ns --json out.json
"""
import argparse, json, os
import numpy as np
import cv2
from a6_common import FLOOR, relief, rule_record, seq_key, boot_ci


def rows_of(run, lst, variant):
    """run: one output root or several joined by commas (the list was split over GPU jobs; each sequence is read from the root that has it)."""
    runs = run.split(",")
    rows = []
    for sd in lst:
        k = seq_key(sd)
        run = next((r for r in runs if os.path.exists(os.path.join(r, "base", "vggt", k + ".npz"))), None)
        if run is None:
            continue
        base = os.path.join(run, "base", "vggt"); rba = os.path.join(run, "rba_raw", "vggt"); fin = os.path.join(run, "final", "vggt")
        fb = os.path.join(base, k + ".npz")
        z = np.load(fb, allow_pickle=True)
        pred = z["depth_z"][0].astype(np.float64); h, w = pred.shape
        g = np.load(os.path.join(sd, "gt.npz")); mask = g["mask"]
        if mask.shape != (h, w):
            mask = cv2.resize(mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
        meta = json.load(open(os.path.join(sd, "meta.json")))
        out = ~cv2.dilate(mask.astype(np.uint8), np.ones((15, 15), np.uint8)).astype(bool)
        r_in = relief(pred, None, mask)[0]
        r_out = relief(pred, None, out)[0]
        # the box face only approximates the screen and a depth map blurs across its edge: the plane residual of the full mask is edge-dominated, so the
        # relief is also read inside the mask eroded by 7 % and 13 % of its equivalent diameter sqrt(area) (>= 400 px must remain)
        diam = float(np.sqrt(mask.sum()))
        r_er = {}
        for fr in (0.07, 0.13):
            rad = max(1, int(round(fr * diam)))
            me = cv2.erode(mask.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rad + 1, 2 * rad + 1))) > 0
            r_er[fr] = relief(pred, None, me)[0] if me.sum() >= 400 else float("nan")
        zr = os.path.join(rba, k + ".npz")
        if os.path.exists(zr):                           # only the few small decision fields (an npz is read lazily per key)
            zz = np.load(zr, allow_pickle=True)
            rec = rule_record({q: zz[q] for q in ("rba_hyp", "rba_regions", "rba_gate", "rba_info") if q in zz.files})
        else:
            rec = rule_record(None)
        zf = os.path.join(fin, k + ".npz")
        try:                                              # a file that rba_apply is still writing counts as missing
            r_after = relief(np.load(zf, allow_pickle=True)["depth_z"][0].astype(np.float64), None, mask)[0] if os.path.exists(zf) else float("nan")
        except Exception:
            r_after = float("nan")
        rows.append({"sd": sd, "name": os.path.basename(sd), "scene": meta["scene"], "level": meta["level"], "s": meta["s_ach"], "z_tv": meta["z_tv"],
                     "mask_frac": meta["mask_frac"][0], "box_size": meta["box_size"], "rot_k": meta["rot_k"], "variant": variant,
                     "r_mask": r_in, "r_e7": r_er[0.07], "r_e13": r_er[0.13], "r_out": r_out, "q": r_in / FLOOR, "q_e7": r_er[0.07] / FLOOR, "q_e13": r_er[0.13] / FLOOR,
                     "r_after": r_after, **{k_: rec.get(k_) for k_ in
                     ("outcome", "switch", "gate", "lr0", "lrm", "rmax", "rot", "fit", "evid")}})
    return rows


def summ(rows, n_boot=2000):
    n = len(rows)
    if n == 0:
        return {"n": 0}
    grp = [r["scene"] for r in rows]
    q3 = np.array([r["q"] > 0.5 for r in rows], float); sw = np.array([bool(r["switch"]) for r in rows], float)
    ok13 = [r for r in rows if r["r_e13"] == r["r_e13"]]
    q13 = np.array([r["q_e13"] > 0.5 for r in ok13], float); sw13 = np.array([bool(r["switch"]) for r in ok13], float)
    out = {"n": n, "n_scenes": len(set(grp)), "r_mask_median": float(np.nanmedian([r["r_mask"] for r in rows])), "r_out_median": float(np.nanmedian([r["r_out"] for r in rows])),
           "r_e7_median": float(np.nanmedian([r["r_e7"] for r in rows])), "r_e13_median": float(np.nanmedian([r["r_e13"] for r in rows])),
           "p3d_e7": float(np.nanmean([r["q_e7"] > 0.5 for r in rows if r["r_e7"] == r["r_e7"]])) if any(r["r_e7"] == r["r_e7"] for r in rows) else float("nan"),
           "n_e13": len(ok13), "p3d_e13": float(q13.mean()) if len(ok13) else float("nan"), "p3d_e13_ci": boot_ci(q13, [r["scene"] for r in ok13], n_boot=n_boot) if len(ok13) else [float("nan")] * 2,
           "p_r_above_0.02_e13": float(np.mean([r["r_e13"] > 0.02 for r in ok13])) if ok13 else float("nan"),
           "p3d_after_e13": float((q13 * (1 - sw13)).mean()) if len(ok13) else float("nan"),
           "p3d_base": float(q3.mean()), "p3d_base_ci": boot_ci(q3, grp, n_boot=n_boot), "switch": float(sw.mean()), "switch_ci": boot_ci(sw, grp, n_boot=n_boot),
           "p3d_after": float((q3 * (1 - sw)).mean()), "mask_frac_median": float(np.median([r["mask_frac"] for r in rows])),
           "outcomes": {o: int(sum(1 for r in rows if r["outcome"] == o)) for o in sorted({r["outcome"] for r in rows})},
           "gate_open": float(np.mean([bool(r.get("gate")) for r in rows]))}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True); ap.add_argument("--run_sq", default=None); ap.add_argument("--run_ns", default=None); ap.add_argument("--json", required=True)
    a = ap.parse_args()
    res = {"variants": {}}
    allrows = {}
    for variant, run in (("sq", a.run_sq), ("ns", a.run_ns)):
        if not run:
            continue
        lst = [l.strip() for l in open(os.path.join(a.root, "lists", f"ark_{variant}.txt")) if l.strip()]
        rows = rows_of(run, lst, variant)
        allrows[variant] = rows
        d = {"all_s": summ(rows), "s>0.0": summ([r for r in rows if r["level"] > 0])}
        for lv in sorted({r["level"] for r in rows}):
            d[f"s{lv:g}"] = summ([r for r in rows if r["level"] == lv])
        res["variants"][variant] = d
        print(f"== {variant}: {len(rows)} windows of {len(lst)}, {len({r['scene'] for r in rows})} scenes")
        print(f"{'s':>6} {'n':>5} {'scenes':>6} {'r_TV':>7} {'r_e7':>7} {'r_e13':>7} {'r_room':>7} {'P3D full':>8} {'P3D e13':>8} {'[CI e13]':>12} {'flatten':>8} {'[CI]':>12} {'after e13':>9} | outcomes")
        for key in [k for k in d if k.startswith("s") and k != "s>0.0"] + ["s>0.0"]:
            t = d[key]
            if not t["n"]:
                continue
            print(f"{key[1:]:>6} {t['n']:>5d} {t['n_scenes']:>6d} {t['r_mask_median']:>7.4f} {t['r_e7_median']:>7.4f} {t['r_e13_median']:>7.4f} {t['r_out_median']:>7.4f} {t['p3d_base']:>8.2f} "
                  f"{t['p3d_e13']:>8.2f} [{t['p3d_e13_ci'][0]:.2f},{t['p3d_e13_ci'][1]:.2f}] {t['switch']:>8.3f} [{t['switch_ci'][0]:.3f},{t['switch_ci'][1]:.3f}] {t['p3d_after_e13']:>9.2f} | {t['outcomes']}")
    json.dump({"summary": res, "rows": allrows}, open(a.json, "w"), indent=1, default=float)
    print("saved", a.json)


if __name__ == "__main__":
    main()
