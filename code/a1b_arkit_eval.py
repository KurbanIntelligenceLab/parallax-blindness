"""A1b: the frozen region-level RBA-select rule (A1, ops/LOG.md 24 Oct 03:05) once on the real ARKitScenes TV windows of A6b
(pre-registered in ops/LOG.md 24 Oct 16:42 [A1b][PRE-REG]). Evaluation only; no method code.

Per window: base VGGT frame-0 depth (A6b run_models output), whole-frame rule (wf) decision from the A6b decision-free fields
(rba_raw, rba_region_eval.wf_fire), segment fields of rba_region.py (this pass). Outputs: base, wf (fire = exact plane), composite
(comp = rba_region_eval.comp: wf if it fires, else the frozen segment rule via flat_depth). Measures (A6b definitions, a6b_arkit_eval):
  TV interior   frame-0 box-face mask eroded by 13 % of sqrt(area) (>= 400 px); TV3D = relief r > 0.01 (q = r / 0.02 > 0.5)
  room          pixels outside the mask dilated 15x15; r_out = relief there; room flat share = fraction of it flat in the output;
                room flattened = room flat share >= 0.5
Usage: a1b_arkit_eval.py --root $S/a6b/ark --variant sq --runs $A/outputs/sq_00,$A/outputs/sq_01 --seg $S/a1b/seg_sq/vggt --json out.json
"""
import argparse, json, os
from multiprocessing import Pool
import numpy as np
import cv2
from a6_common import relief, seq_key, boot_ci
from rba_region import flat_depth
from rba_region_eval import wf_fire, seg_select

THETA = (1000, 0.5, 0, 0.02)          # frozen A1 rule: tau, lam_max, P, A_min
TV3D = 0.01
_A = None


def one(sd):
    runs, seg_dir = _A
    k = seq_key(sd)
    run = next((r for r in runs if os.path.exists(os.path.join(r, "base", "vggt", k + ".npz"))), None)
    if run is None:
        return None
    z = dict(np.load(os.path.join(run, "base", "vggt", k + ".npz"), allow_pickle=True))
    pred0 = z["depth_z"][0].astype(np.float32); h, w = pred0.shape
    fw = os.path.join(run, "rba_raw", "vggt", k + ".npz")
    wz = np.load(fw, allow_pickle=True) if os.path.exists(fw) else None
    fs_ = os.path.join(seg_dir, k + ".npz")
    sg = np.load(fs_, allow_pickle=True) if os.path.exists(fs_) else None
    mask = np.load(os.path.join(sd, "gt.npz"))["mask"]
    if mask.shape != (h, w):
        mask = cv2.resize(mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
    rad = max(1, int(round(0.13 * float(np.sqrt(mask.sum())))))
    me = cv2.erode(mask.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rad + 1, 2 * rad + 1))) > 0
    room = ~cv2.dilate(mask.astype(np.uint8), np.ones((15, 15), np.uint8)).astype(bool)
    meta = json.load(open(os.path.join(sd, "meta.json")))
    fire = wf_fire(wz)
    sub = seg_select(sg, THETA, h * w) if (sg is not None and not fire) else ()

    def m(pred, flat):
        r_in = relief(pred.astype(np.float64), None, me)[0] if me.sum() >= 400 else float("nan")
        return {"r_in": r_in, "r_out": relief(pred.astype(np.float64), None, room)[0],
                "tv_flat": float(flat[me].mean()) if me.any() else float("nan"), "room_flat": float(flat[room].mean())}

    zero = np.zeros((h, w), bool)
    base = m(pred0, zero)
    plane = {"r_in": 0.0 if me.sum() >= 400 else float("nan"), "r_out": 0.0, "tv_flat": 1.0, "room_flat": 1.0}   # wf fire: exact plane
    wf = plane if fire else base
    if fire:
        comp = plane
    elif sub:
        lab = sg["seg_labels"]
        comp = m(flat_depth(z, sg["seg_stats"], float(sg["seg_fs"]), lab, sub), np.isin(lab, np.array(sub) + 1))
    else:
        comp = base
    return {"name": os.path.basename(sd.rstrip("/")), "scene": meta["scene"], "level": meta["level"], "s": meta["s_ach"],
            "has_wf": wz is not None, "has_seg": sg is not None, "wf_fire": fire, "seg_gate": int(sg["seg_gate"]) if sg is not None else 0,
            "n_seg": int(len(sg["seg_stats"])) if sg is not None else 0, "n_sel": len(sub),
            "runtime": float(sg["seg_runtime_s"]) if sg is not None else float("nan"),
            "base": base, "wf": wf, "comp": comp}


def summ(R, nb=2000):
    if not R:
        return {"n": 0}
    g = [r["scene"] for r in R]
    ok = [r for r in R if r["base"]["r_in"] == r["base"]["r_in"]]
    go = [r["scene"] for r in ok]
    t3 = {o: np.array([r[o]["r_in"] > TV3D for r in ok], float) for o in ("base", "wf", "comp")}
    rf = {o: np.array([r[o]["room_flat"] >= 0.5 for r in R], float) for o in ("wf", "comp")}
    d_cw, d_cb = t3["comp"] - t3["wf"], t3["comp"] - t3["base"]
    rout = {o: np.array([r[o]["r_out"] for r in R]) for o in ("base", "wf", "comp")}
    return {"n": len(R), "n_scenes": len(set(g)), "n_in": len(ok),
            "tv3d": {o: float(v.mean()) for o, v in t3.items()},
            "tv3d_ci": {o: boot_ci(v, go, n_boot=nb) for o, v in t3.items()},
            "comp_minus_wf": float(d_cw.mean()), "comp_minus_wf_ci": boot_ci(d_cw, go, n_boot=nb),
            "comp_minus_base": float(d_cb.mean()), "comp_minus_base_ci": boot_ci(d_cb, go, n_boot=nb),
            "n_tv3d_fixed_by_seg": int(sum(1 for r in ok if r["wf"]["r_in"] > TV3D and r["comp"]["r_in"] <= TV3D)),
            "n_tv3d_made_by_seg": int(sum(1 for r in ok if r["wf"]["r_in"] <= TV3D and r["comp"]["r_in"] > TV3D)),
            "room_flattened": {o: int(v.sum()) for o, v in rf.items()},
            "room_flattened_share": {o: float(v.mean()) for o, v in rf.items()},
            "room_flattened_diff_ci": boot_ci(rf["comp"] - rf["wf"], g, n_boot=nb),
            "room_flat_share_mean": {o: float(np.mean([r[o]["room_flat"] for r in R])) for o in ("wf", "comp")},
            "room_flat_share_mean_seg_only": float(np.mean([r["comp"]["room_flat"] for r in R if not r["wf_fire"]])),
            "windows_any_room_flat_seg": int(sum(1 for r in R if not r["wf_fire"] and r["comp"]["room_flat"] > 0)),
            "tv_flat_share_mean": {o: float(np.nanmean([r[o]["tv_flat"] for r in R])) for o in ("wf", "comp")},
            "tv_flattened_half": {o: int(sum(1 for r in R if r[o]["tv_flat"] >= 0.5)) for o in ("wf", "comp")},
            "r_out_median": {o: float(np.nanmedian(v)) for o, v in rout.items()},
            "n_room_relief_halved": {o: int(np.sum(rout[o] < 0.5 * rout["base"])) for o in ("wf", "comp")},
            "seg_selected_windows": int(sum(1 for r in R if r["n_sel"] > 0)), "seg_gate_open": float(np.mean([r["seg_gate"] for r in R])),
            "n_seg_median": float(np.median([r["n_seg"] for r in R])), "wf_fire": int(sum(r["wf_fire"] for r in R)),
            "has_wf": int(sum(r["has_wf"] for r in R)), "has_seg": int(sum(r["has_seg"] for r in R)),
            "runtime_median": float(np.nanmedian([r["runtime"] for r in R]))}


def main():
    global _A
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True); ap.add_argument("--variant", default="sq"); ap.add_argument("--runs", required=True)
    ap.add_argument("--seg", required=True); ap.add_argument("--subset", default=None); ap.add_argument("--json", required=True)
    a = ap.parse_args()
    _A = (a.runs.split(","), a.seg)
    lst = [l.strip() for l in open(os.path.join(a.root, "lists", f"ark_{a.variant}.txt")) if l.strip()]
    with Pool(int(os.environ.get("SLURM_CPUS_PER_TASK", "4"))) as p:
        R = [r for r in p.map(one, lst, chunksize=8) if r is not None]
    res = {"variant": a.variant, "n_list": len(lst), "theta": THETA, "pooled": summ(R)}
    for lv in sorted({r["level"] for r in R}):
        res[f"s{lv:g}"] = summ([r for r in R if r["level"] == lv])
    if a.subset:
        names = {os.path.basename(l.strip().rstrip("/")) for l in open(a.subset) if l.strip()}
        S = [r for r in R if r["name"] in names]
        res["subset"] = {"file": a.subset, "n_list": len(names), "pooled": summ(S)}
        for lv in sorted({r["level"] for r in S}):
            res["subset"][f"s{lv:g}"] = summ([r for r in S if r["level"] == lv])
    json.dump({"summary": res, "rows": R}, open(a.json, "w"), default=float)
    P = res["pooled"]
    print(f"[a1b] {a.variant}: {len(R)}/{len(lst)} windows, seg {P['has_seg']}, wf fields {P['has_wf']}; saved {a.json}")


if __name__ == "__main__":
    main()
