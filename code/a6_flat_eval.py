"""A6 steps 1-2: real flat-surface evidence for the frozen RBA-select rule (no tuning, no method code).

  tum     real flat floors (TUM fr3 nostructure_texture far / near_withloop) in the OOD v2 twin layout, scene (real frame) side only:
          base VGGT output + the decision-free RBA fields (refine_ba.py --decision select --lr_thresh inf --regions 3)
  v2flat  the near-planar OOD v2 test items (GT relief of the scene twin < 0.02, which the harness drops from the scene
          statistics), read from the existing base outputs and rba_sel4_raw fields; plus the matching 3D control rows
          (tum-fr3-stf / stn scene side, relief >= 0.02, the same recordings that sit in the test set)

Per s: P(model reports 3D) for the base (q > 0.5, q = predicted relief / max(GT relief, 0.02), see a6_common), the share of
windows the frozen rule flattens (switch), P(3D) after the rule (a switched frame 0 is an exact plane, q = 0) and the
abstain breakdown. Bootstrap: windows (tum) or physical scenes (v2flat, ood_scenes.py), 2000 draws, percentile 95 %.
Usage:
  a6_flat_eval.py tum --list L --base_dir B --rba_dir D --out J [--label rn]
  a6_flat_eval.py v2flat --base_report report_v3_vggt.json --base_dir B --rba_dir D --v2_root V --out J
"""
import argparse, json, os, sys
import numpy as np
from a6_common import FLOOR, central_mask, relief, q_reported, rule_record, seq_key, boot_ci

OUTCOMES = ["switch", "keep_region", "keep_lr", "poor_fit", "no_evidence", "single_frame", "missing"]


def load_npz(d, sd):
    f = os.path.join(d, seq_key(sd) + ".npz")
    return dict(np.load(f, allow_pickle=True)) if os.path.exists(f) else None


def gt_inverse(sd, hw):
    import cv2
    gt = np.load(os.path.join(sd, "gt_depth.npz"))["depth"][0].astype(np.float32)
    gt = cv2.resize(gt, (hw[1], hw[0]), interpolation=cv2.INTER_NEAREST)
    return np.where(gt > 0, 1.0 / np.maximum(gt, 1e-9), 0.0).astype(np.float64)


def item_row(sd, base_dir, rba_dir, final_dir=None):
    """Record of one scene-side window: relief of the base output (q, q_strict) and the frozen rule's outcome. With final_dir
    (rba_apply.py output) also the relief of the depth that rba_apply wrote (r_after), a check of the offline decision."""
    zb = load_npz(base_dir, sd)
    if zb is None:
        return None
    pred = zb["depth_z"][0].astype(np.float64)
    gi = gt_inverse(sd, pred.shape)
    r, rg, n = relief(pred, gi)
    if r != r:
        return None
    q, qs = q_reported(r, rg)
    meta = json.load(open(os.path.join(sd, "meta.json")))
    row = {"sd": sd, "item": os.path.basename(sd.rstrip("/")), "s": float(meta["s"]), "s_ach": float(meta.get("s_achieved", meta["s"])),
           "src": meta.get("src_scene", ""), "r_pred": r, "r_gt": rg, "q": q, "q_strict": qs, "n_px": n}
    row.update(rule_record(load_npz(rba_dir, sd)))
    if final_dir is not None:
        zf = load_npz(final_dir, sd)
        row["r_after"] = relief(zf["depth_z"][0].astype(np.float64), gi)[0] if zf is not None else float("nan")
    return row


def summarize(rows, cluster=None, n_boot=2000):
    """Statistics of a set of windows. cluster(row) -> group id for the bootstrap (None: windows)."""
    n = len(rows)
    if n == 0:
        return {"n": 0}
    grp = None if cluster is None else [cluster(r) for r in rows]
    q3 = np.array([r["q"] > 0.5 for r in rows], float)
    q3s = np.array([r["q_strict"] > 0.5 for r in rows], float)
    sw = np.array([bool(r["switch"]) for r in rows], float)
    after = q3 * (1 - sw)
    out = {"n": n, "n_clusters": len(set(grp)) if grp else None,
           "p3d_base": float(q3.mean()), "p3d_base_ci": boot_ci(q3, grp, n_boot=n_boot),
           "p3d_base_strict": float(q3s.mean()),
           "switch": float(sw.mean()), "switch_ci": boot_ci(sw, grp, n_boot=n_boot),
           "p3d_after": float(after.mean()), "p3d_after_ci": boot_ci(after, grp, n_boot=n_boot),
           "n_called3d": int(q3.sum()), "n_switch": int(sw.sum()), "n_switch_of_called3d": int((q3 * sw).sum()),
           "p_r_above_0.02": float(np.mean([r["r_pred"] > 0.02 for r in rows])),
           "n_r_above_0.02": int(sum(r["r_pred"] > 0.02 for r in rows)), "n_switch_of_r_above_0.02": int(sum(r["r_pred"] > 0.02 and bool(r["switch"]) for r in rows)),
           "ratio_median": float(np.median([r["r_pred"] / max(r["r_gt"], 1e-9) for r in rows])),
           "r_pred_median": float(np.median([r["r_pred"] for r in rows])),
           "r_pred_q25_q75": np.percentile([r["r_pred"] for r in rows], [25, 75]).tolist(),
           "r_gt_median": float(np.median([r["r_gt"] for r in rows])),
           "outcomes": {o: int(sum(1 for r in rows if r["outcome"] == o)) for o in OUTCOMES if any(r["outcome"] == o for r in rows)}}
    if all("r_after" in r for r in rows):
        ra = np.array([r["r_after"] for r in rows])
        out["p3d_after_from_final"] = float(np.mean(ra / FLOOR > 0.5))
        out["final_matches_offline_switch"] = int(np.sum((ra < 1e-6) == (sw > 0.5))); out["final_n"] = int(len(ra))
    g = [r for r in rows if r.get("gate")]
    out["gate_open"] = float(len(g) / n)
    if g:
        out["lr0_median_gate_open"] = float(np.median([r["lr0"] for r in g]))
    return out


def table(rows_by_s, label, extra=""):
    print(f"== {label} {extra}")
    print(f"{'s':>6} {'n':>4} {'P3D base':>9} {'[CI]':>13} {'strict':>6} {'r>.02':>5} {'r_pred med':>10} {'r_gt med':>8} | {'switch':>7} {'[CI]':>13} {'P3D after':>9} | outcomes")
    for s in sorted(rows_by_s):
        t = rows_by_s[s]
        if not t["n"]:
            continue
        print(f"{s:>6g} {t['n']:>4d} {t['p3d_base']:>9.2f} [{t['p3d_base_ci'][0]:.2f},{t['p3d_base_ci'][1]:.2f}] {t['p3d_base_strict']:>6.2f} "
              f"{t['p_r_above_0.02']:>5.2f} {t['r_pred_median']:>10.4f} {t['r_gt_median']:>8.4f} | {t['switch']:>7.2f} [{t['switch_ci'][0]:.2f},{t['switch_ci'][1]:.2f}] "
              f"{t['p3d_after']:>9.2f} | {t['outcomes']}")


def run_tum(a):
    lines = [l.strip() for l in open(a.list) if l.strip()]
    rows = [r for r in (item_row(sd, a.base_dir, a.rba_dir, a.final_dir) for sd in lines) if r is not None]
    print(f"[tum {a.label}] windows {len(rows)} of {len(lines)} listed")
    out = {"label": a.label, "floor": FLOOR, "n_listed": len(lines), "n": len(rows), "per_s": {}, "per_rec_s": {}, "rows": rows}
    for s in sorted({r["s"] for r in rows}):
        out["per_s"][f"{s:g}"] = summarize([r for r in rows if r["s"] == s])
    for rec in sorted({r["src"] for r in rows}):
        out["per_rec_s"][rec] = {f"{s:g}": summarize([r for r in rows if r["src"] == rec and r["s"] == s]) for s in sorted({r["s"] for r in rows})}
    table({float(k): v for k, v in out["per_s"].items()}, f"floors {a.label}: both recordings pooled")
    for rec, d in out["per_rec_s"].items():
        table({float(k): v for k, v in d.items()}, f"floors {a.label}: {rec}")
    json.dump(out, open(a.out, "w"), indent=1, default=float)
    print("saved", a.out)


def run_v2flat(a):
    from ood_scenes import ood_scene
    rep = json.load(open(a.base_report))
    todo = []
    for st, tag in (("oodtum", "tum"), ("oodeth", "eth")):
        rel = rep[f"f1_{st}_relief"]; rows = rep[f"f1_{st}_rows"]
        for item, d in rel.items():
            for s, rg in d.items():
                if "scene" in rows[item].get(s, {}):
                    todo.append((tag, item, s, rg))
    control = set(a.control.split(",")) if a.control else set()
    flat, ctrl, nmis = [], [], 0
    for tag, item, s, rg in todo:
        rec = item.rsplit("_", 1)[0]
        near = rg < FLOOR
        if not near and rec not in control:
            continue
        sd = f"{a.v2_root}/traj/scene/s{float(s):.4f}/{item}"
        row = item_row(sd, a.base_dir, a.rba_dir)
        if row is None:
            nmis += 1
            continue
        row.update(set=tag, rec=rec, scene=ood_scene(rec), rg_report=float(rg), q_report=float(rep[f"f1_ood{tag}_rows"][item][s]["scene"]))
        (flat if near else ctrl).append(row)
    print(f"[v2flat] near-planar scene items {len(flat)}, control items {len(ctrl)}, missing {nmis}")
    # cross-check against the base report: relief and q of every row (the harness numbers)
    d_rel = max((abs(r["r_gt"] - r["rg_report"]) for r in flat + ctrl), default=0.0)
    d_q = max((abs(r["q_strict"] - r["q_report"]) / max(r["q_report"], 1e-9) for r in flat + ctrl), default=0.0)
    print(f"[v2flat] max |GT relief - report| = {d_rel:.2e}, max relative |q_strict - report q| = {d_q:.2e}")
    cl = lambda r: r["scene"]
    out = {"floor": FLOOR, "crosscheck": {"max_abs_gt_relief": d_rel, "max_rel_q": d_q}, "n_flat": len(flat), "n_control": len(ctrl),
           "flat_rows": flat, "control_rows": ctrl, "flat": {}, "control": {}}
    for name, rows in (("flat", flat), ("control", ctrl)):
        grp = {"all": rows, "tum": [r for r in rows if r["set"] == "tum"], "eth": [r for r in rows if r["set"] == "eth"]}
        for g, rr in grp.items():
            out[name][g] = {f"{s:g}": summarize([r for r in rr if r["s"] == s], cluster=cl) for s in sorted({r["s"] for r in rr})}
            out[name][g]["pooled_s>0"] = summarize([r for r in rr if r["s"] > 0], cluster=cl)
        out[name]["by_recording"] = {rec: summarize([r for r in rows if r["rec"] == rec and r["s"] > 0], cluster=cl)
                                     for rec in sorted({r["rec"] for r in rows})}
        table({float(k): v for k, v in out[name]["all"].items() if k != "pooled_s>0"}, f"v2 {name} items (TUM + ETH)")
        table({0.5: out[name]["all"]["pooled_s>0"]}, f"v2 {name} items pooled over s > 0 (row label 0.5 is not an s)")
    json.dump(out, open(a.out, "w"), indent=1, default=float)
    print("saved", a.out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("tum"); t.add_argument("--list", required=True); t.add_argument("--base_dir", required=True)
    t.add_argument("--rba_dir", required=True); t.add_argument("--out", required=True); t.add_argument("--label", default="rn")
    t.add_argument("--final_dir", default=None, help="rba_apply.py output dir (checks the offline decision against the written depth)")
    v = sub.add_parser("v2flat"); v.add_argument("--base_report", required=True); v.add_argument("--base_dir", required=True)
    v.add_argument("--rba_dir", required=True); v.add_argument("--v2_root", required=True); v.add_argument("--out", required=True)
    v.add_argument("--control", default="tum-fr3-stf,tum-fr3-stn")
    a = ap.parse_args()
    {"tum": run_tum, "v2flat": run_v2flat}[a.cmd](a)
