"""R2b checkpoint selection on the real dev set ooddev. The rule was fixed on 23 Oct 2026, before any variant had a dev number.

Inputs: harness_report.py reports (f1_ooddev_rows = q per item / s / class, f1_ooddev_relief = GT relative relief of the
scene twin) of base VGGT and of each checkpoint, plus the select_ckpt.py validation JSON(s) of the three variants.
The harness score q is the predicted relief over the GT relief of the scene twin; a sequence is reported 3D when q > 0.5.
Definitions are those of rba_sweep.summary (the RBA-select dev rule, ops/LOG.md 23 Oct 01:15):
  P(scene 3D)  = share of scene sequences with GT relief >= 0.02 (near-planar rule) reported 3D, per s level.
  scene drop   = base P(scene 3D) - checkpoint P(scene 3D): pooled over all s > 0 (weighted by the number of scene
                 sequences per level = pooled over sequences), and per s level (a level counts when it has >= 30 scene sequences).
  P(print 3D)  = share of print sequences (all of them, near-planar sources included) reported 3D, pooled over s >= 0.04.
A checkpoint is ELIGIBLE iff
  (1) pooled scene drop over s > 0 <= 0.02,
  (2) scene drop <= 0.05 at every s level with >= 30 scene sequences (s = 0 is such a level: 'every s level' read literally;
      the s > 0 only reading of rba_sweep is reported as a sensitivity check, it is not the criterion), and
  (3) it qualifies under select_ckpt.py (val P(scene 3D) >= 0.9 at every s, val replay AbsRel <= 1.05 x base, val-CO3D AUC@30 >= 0.95 x base).
Pick = eligible checkpoint with the lowest pooled P(print 3D) over s >= 0.04 (ties: listing order). If none is eligible: the
checkpoint with the smallest pooled scene drop over s > 0, and the output says so. Reference checkpoints (--ref, e.g. r2_mix step 1500)
are tabulated but never picked.

usage: python3 r2b_dev_select.py --base base_dev/report_v3_vggt.json --val val_sel.json [val_sel2.json ...]
          --ckpt r2g2:500=<report> r2g2:1000=<report> ... --ref r2_mix:1500=<report> --out r2b_dev_selection.json
"""
import argparse, json, math, os, re
import numpy as np

SET = "ooddev"
EPS = 1e-9
MAX_POOLED_DROP, MAX_LEVEL_DROP, MIN_SCENES_LEVEL, MIN_RELIEF = 0.02, 0.05, 30, 0.02


def level_tables(rep, base_rel=None, name=SET, min_relief=MIN_RELIEF):
    """{s: {'print': (p, n), 'scene': (p, n)}} from a harness report. The scene mask (GT relief >= min_relief) comes from
    base_rel (the base report) when given, so that base and checkpoint always use the same sequences. NaN scores are skipped."""
    rows, rel = rep[f"f1_{name}_rows"], rep[f"f1_{name}_relief"]
    rel = base_rel if base_rel is not None else rel
    keys = sorted({k for it in rows.values() for k in it}, key=float)
    out, n_nan = {}, 0
    for k in keys:
        cell = {}
        for cls in ("print", "scene"):
            v = []
            for it, d in rows.items():
                if k not in d or cls not in d[k]:
                    continue
                if cls == "scene" and rel[it][k] < min_relief:
                    continue
                q = d[k][cls]
                if q is None or not math.isfinite(q):
                    n_nan += 1
                    continue
                v.append(q > 0.5)
            cell[cls] = (float(np.mean(v)) if v else float("nan"), len(v))
        out[float(k)] = cell
    return out, n_nan


def summarize(base, ft):
    """Selection quantities of one checkpoint against base (both from level_tables)."""
    levels = sorted(base)
    pos = [s for s in levels if s > 0]
    for s in levels:
        assert base[s]["scene"][1] == ft[s]["scene"][1], f"scene counts differ at s={s}: {base[s]['scene'][1]} vs {ft[s]['scene'][1]}"
        assert base[s]["print"][1] == ft[s]["print"][1], f"print counts differ at s={s}: {base[s]['print'][1]} vs {ft[s]['print'][1]}"
    drop = {s: base[s]["scene"][0] - ft[s]["scene"][0] for s in levels}
    n_sc = {s: base[s]["scene"][1] for s in levels}
    pooled = sum(drop[s] * n_sc[s] for s in pos) / max(sum(n_sc[s] for s in pos), 1)
    lv_all = [s for s in levels if n_sc[s] >= MIN_SCENES_LEVEL]
    lv_pos = [s for s in lv_all if s > 0]
    worst_all = max((drop[s] for s in lv_all), default=0.0)               # no level with >= 30 scenes: the per-level check is vacuous
    worst_pos = max((drop[s] for s in lv_pos), default=0.0)
    hi = [s for s in levels if s >= 0.04]
    n_pr = sum(ft[s]["print"][1] for s in hi)
    pr_ft = sum(ft[s]["print"][0] * ft[s]["print"][1] for s in hi) / max(n_pr, 1)
    pr_base = sum(base[s]["print"][0] * base[s]["print"][1] for s in hi) / max(n_pr, 1)
    return {"scene_drop_pooled_spos": pooled, "scene_drop_worst_all_levels": worst_all, "scene_drop_worst_spos_levels": worst_pos,
            "worst_level_all": max(lv_all, key=lambda s: drop[s]) if lv_all else None, "print_pooled_hi": pr_ft, "print_pooled_hi_base": pr_base,
            "per_s": {str(s): {"print": ft[s]["print"][0], "print_n": ft[s]["print"][1], "scene": ft[s]["scene"][0], "scene_n": n_sc[s],
                               "scene_drop": drop[s], "print_base": base[s]["print"][0], "scene_base": base[s]["scene"][0]} for s in levels},
            "ok_pooled": bool(pooled <= MAX_POOLED_DROP + EPS), "ok_levels": bool(worst_all <= MAX_LEVEL_DROP + EPS),
            "ok_levels_spos_only": bool(worst_pos <= MAX_LEVEL_DROP + EPS)}


def select(rows, ref_tags=()):
    """rows: list of dicts with keys tag, scene_drop_pooled_spos, print_pooled_hi, ok_pooled, ok_levels, ok_val (None = unknown, counts as failed).
    Returns (pick row, note). Reference rows never compete."""
    cand = [r for r in rows if r["tag"] not in ref_tags]
    for r in cand:
        r["eligible"] = bool(r["ok_pooled"] and r["ok_levels"] and r["ok_val"])
        r["eligible_spos_levels"] = bool(r["ok_pooled"] and r["ok_levels_spos_only"] and r["ok_val"])
    el = [r for r in cand if r["eligible"]]
    if el:
        return min(el, key=lambda r: r["print_pooled_hi"]), "lowest pooled print P(3D) (s >= 0.04) among eligible checkpoints"
    return min(cand, key=lambda r: r["scene_drop_pooled_spos"]), "NONE ELIGIBLE: smallest pooled scene drop over s > 0 (fallback rule)"


def load_val(paths):
    """{tag: select_ckpt row} from select_ckpt.py JSON files (tag like r2g2_step500)."""
    out = {}
    for p in paths:
        for r in json.load(open(p))["rows"]:
            out[r["tag"]] = r
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True); ap.add_argument("--val", nargs="*", default=[])
    ap.add_argument("--ckpt", nargs="+", required=True, help="run:step=report_v3_vggt.json (the three variants, in listing order)")
    ap.add_argument("--ref", nargs="*", default=[], help="reference checkpoints, tabulated but never picked")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    brep = json.load(open(a.base))
    base, nb = level_tables(brep)
    base_rel = brep[f"f1_{SET}_relief"]
    val = load_val(a.val)
    rows = []
    for spec, is_ref in [(s, False) for s in a.ckpt] + [(s, True) for s in a.ref]:
        name, path = spec.split("=", 1)
        run, step = name.split(":")
        tag = f"{run}_step{step}"
        ft, nf = level_tables(json.load(open(path)), base_rel)
        r = {"tag": tag, "run": run, "step": int(step), "reference": is_ref, "report": path, "n_nan_scores": nf, **summarize(base, ft)}
        v = val.get(tag)
        r["val"] = None if v is None else {k: v[k] for k in ("qualifies", "ok_scene", "ok_replay", "ok_co3d", "scene_min", "absrel", "auc30")}
        r["ok_val"] = None if v is None else bool(v["qualifies"])
        rows.append(r)
    ref_tags = {r["tag"] for r in rows if r["reference"]}
    pool = [r for r in rows if not r["reference"]]
    for r in pool:
        assert r["ok_val"] is not None, f"no select_ckpt validation row for {r['tag']}"
    pick, note = select(rows, ref_tags)
    alt = select([dict(r, ok_levels=r["ok_levels_spos_only"]) for r in rows], ref_tags)[0]["tag"]
    for r in rows:
        r.setdefault("eligible", None); r.setdefault("eligible_spos_levels", None)
    out = {"set": SET, "base_report": a.base, "n_nan_base": nb, "criteria": {"max_pooled_drop_spos": MAX_POOLED_DROP, "max_level_drop": MAX_LEVEL_DROP,
           "min_scenes_per_level": MIN_SCENES_LEVEL, "min_relief": MIN_RELIEF, "levels_for_per_level_check": "all s incl. 0"},
           "rows": rows, "pick": pick["tag"], "pick_note": note, "none_eligible": not any(r["eligible"] for r in pool),
           "pick_if_levels_spos_only": alt, "pick_differs_under_spos_only_reading": alt != pick["tag"]}
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)
    lv = sorted(float(k) for k in rows[0]["per_s"])
    print(f"{'checkpoint':16s} {'drop pooled':>11s} {'worst/lvl':>9s} {'print>=.04':>10s}  val  elig | scene P(3D) by s " + " ".join(f"{s:>5g}" for s in lv) + " | print P(3D) " + " ".join(f"{s:>5g}" for s in lv))
    bs = " ".join(f"{base[s]['scene'][0]:5.2f}" for s in lv); bp = " ".join(f"{base[s]['print'][0]:5.2f}" for s in lv)
    print(f"{'base VGGT':16s} {'':11s} {'':9s} {rows[0]['print_pooled_hi_base']:10.3f}  {'':3s}  {'':4s} | {'':21s}{bs} | {'':12s}{bp}")
    for r in rows:
        sc = " ".join(f"{r['per_s'][str(s)]['scene']:5.2f}" for s in lv); pr = " ".join(f"{r['per_s'][str(s)]['print']:5.2f}" for s in lv)
        tagname = r["tag"] + ("*" if r["reference"] else "")
        print(f"{tagname:16s} {r['scene_drop_pooled_spos']:+11.3f} {r['scene_drop_worst_all_levels']:+9.3f} {r['print_pooled_hi']:10.3f}  {'Y' if r['ok_val'] else ('-' if r['ok_val'] is None else 'N'):3s}  {str(r['eligible'])[0] if r['eligible'] is not None else '-':4s} | {'':21s}{sc} | {'':12s}{pr}")
    print("n scene per s:", {s: base[s]["scene"][1] for s in lv}, "n print:", {s: base[s]["print"][1] for s in lv})
    print("PICK:", pick["tag"], "-", note)
    print("pick if the per-level check covered s > 0 only:", alt, "(differs)" if alt != pick["tag"] else "(same)")


if __name__ == "__main__":
    main()
