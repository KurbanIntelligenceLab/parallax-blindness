"""Unit test of r2b_dev_select.py on synthetic harness reports (known counts): boundaries of the three eligibility conditions,
the s = 0 level, levels with < 30 scenes, the near-planar rule, the fallback rule and reference checkpoints."""
import json, os, subprocess, sys, tempfile
import r2b_dev_select as R

LEVELS = ["0.0", "0.01", "0.02", "0.04", "0.08"]
N_ITEMS = 100                                   # sequences per level; 5 of them near-planar (relief 0.01) on the scene side
NP = 5


def make_report(scene_3d, print_3d, n_items=N_ITEMS, present=None):
    """scene_3d / print_3d: {level: number of 3D-reported sequences among the first k of the valid ones}; the first NP scene sequences are near-planar.
    present: {level: number of items that have this level} (default: all items have every level)."""
    rows, rel = {}, {}
    for i in range(n_items):
        it = f"item{i:03d}"
        rows[it], rel[it] = {}, {}
        for s in LEVELS:
            if present and s in present and i >= present[s]:
                continue
            valid_rank = i - NP                                              # scene sequences 0..NP-1 are near-planar (excluded)
            sq = 0.9 if (valid_rank >= 0 and valid_rank < scene_3d[s]) else 0.1
            if valid_rank < 0:
                sq = 0.9                                                      # near-planar items must not matter
            pq = 0.9 if i < print_3d[s] else 0.1
            rows[it][s] = {"scene": sq, "print": pq}
            rel[it][s] = 0.01 if i < NP else 0.05
    return {"f1_ooddev_rows": rows, "f1_ooddev_relief": rel}


def tabs(rep, base_rel=None):
    return R.level_tables(rep, base_rel)[0]


full = {s: N_ITEMS - NP for s in LEVELS}                                    # 95 valid scene sequences per level, all 3D
base = make_report(full, {s: 90 for s in LEVELS})
bt = tabs(base)
assert all(bt[float(s)]["scene"][1] == 95 and abs(bt[float(s)]["scene"][0] - 1.0) < 1e-12 for s in LEVELS), bt
assert all(bt[float(s)]["print"][1] == 100 and abs(bt[float(s)]["print"][0] - 0.9) < 1e-12 for s in LEVELS)


def summ(scene_drop_counts, print_counts):
    """scene_drop_counts: {level: number of scene sequences flipped to non-3D}."""
    ft = make_report({s: 95 - scene_drop_counts.get(s, 0) for s in LEVELS}, print_counts)
    return R.summarize(bt, tabs(ft, base["f1_ooddev_relief"]))


P_BASE = {s: 90 for s in LEVELS}
z = summ({}, P_BASE)
assert z["scene_drop_pooled_spos"] == 0 and z["ok_pooled"] and z["ok_levels"] and abs(z["print_pooled_hi"] - 0.9) < 1e-12

# pooled drop exactly 0.02 over s > 0 (4 levels x 95 sequences = 380; 0.02 * 380 = 7.6 -> not integer; use 8 flips = 0.02105 > 0.02, 7 flips = 0.01842)
z = summ({"0.01": 7}, P_BASE); assert abs(z["scene_drop_pooled_spos"] - 7 / 380) < 1e-12 and z["ok_pooled"]
z = summ({"0.01": 8}, P_BASE); assert abs(z["scene_drop_pooled_spos"] - 8 / 380) < 1e-12 and not z["ok_pooled"]
# per-level: a drop of exactly 0.05 on 100 scenes is ok, more is not (use a level with 95 sequences: 5/95 = 0.0526 > 0.05, 4/95 = 0.042 ok)
z = summ({"0.02": 4}, P_BASE); assert z["ok_levels"] and abs(z["scene_drop_worst_all_levels"] - 4 / 95) < 1e-12 and z["worst_level_all"] == 0.02
z = summ({"0.02": 5}, P_BASE); assert not z["ok_levels"] and z["ok_pooled"] is True            # 5/380 = 0.013 pooled, but 0.0526 at one level
# s = 0 level counts for the per-level check (literal reading) but not for the pooled one; the s > 0 only reading is kept as a sensitivity
z = summ({"0.0": 6}, P_BASE); assert not z["ok_levels"] and z["ok_levels_spos_only"] and z["scene_drop_pooled_spos"] == 0 and z["ok_pooled"]
# print side: a lower print P(3D) at s >= 0.04 is reported pooled over 0.04 and 0.08 (n 100 each)
z = summ({}, {**P_BASE, "0.04": 40, "0.08": 20}); assert abs(z["print_pooled_hi"] - 0.30) < 1e-12 and abs(z["print_pooled_hi_base"] - 0.9) < 1e-12

# a level with fewer than 30 scene sequences (here 0.04: 30 items present, 5 near-planar -> 25 valid) is ignored by the per-level check
PRES = {"0.04": 30}
small_base = make_report(full, {s: 90 for s in LEVELS}, present=PRES)
st = tabs(small_base)
assert st[0.04]["scene"][1] == 25 and st[0.08]["scene"][1] == 95
ft_small = make_report({**full, "0.04": 0}, {s: 90 for s in LEVELS}, present=PRES)               # all 25 valid scenes of level 0.04 flipped
zs = R.summarize(st, tabs(ft_small, small_base["f1_ooddev_relief"]))
assert zs["ok_levels"] and zs["scene_drop_worst_all_levels"] == 0.0 and not zs["ok_pooled"]       # level 0.04 not checked (n = 25); pooled 25 / 310 = 0.081 fails
assert abs(zs["scene_drop_pooled_spos"] - 25 / 310) < 1e-12
# no level has >= 30 scenes at all: vacuous per-level check, no crash
tiny = make_report({s: 20 for s in LEVELS}, {s: 20 for s in LEVELS}, n_items=25)
assert R.summarize(tabs(tiny), tabs(tiny, tiny["f1_ooddev_relief"]))["ok_levels"]

# the count mismatch guard
try:
    R.summarize(bt, tabs(make_report(full, P_BASE, n_items=90), base["f1_ooddev_relief"])); raise SystemExit("expected an assertion")
except AssertionError:
    pass

# selection logic
def row(tag, drop, pr, okp=True, okl=True, okv=True, okl_spos=None):
    return {"tag": tag, "scene_drop_pooled_spos": drop, "print_pooled_hi": pr, "ok_pooled": okp, "ok_levels": okl,
            "ok_levels_spos_only": okl if okl_spos is None else okl_spos, "ok_val": okv}

rows = [row("a_step500", 0.01, 0.50), row("a_step1000", 0.015, 0.30), row("b_step500", 0.03, 0.05, okp=False), row("ref_step1500", 0.0, 0.01), row("c_step500", 0.0, 0.40, okv=False)]
pick, note = R.select(rows, ref_tags={"ref_step1500"})
assert pick["tag"] == "a_step1000" and "eligible" in note and rows[0]["eligible"] and not rows[2]["eligible"] and not rows[4]["eligible"], (pick, note)
rows = [row("a_step500", 0.05, 0.50, okp=False), row("a_step1000", 0.03, 0.30, okp=False), row("ref_step1500", 0.0, 0.01)]
pick, note = R.select(rows, ref_tags={"ref_step1500"})
assert pick["tag"] == "a_step1000" and note.startswith("NONE ELIGIBLE"), (pick, note)            # fallback: smallest pooled scene drop, reference excluded
rows = [row("a_step500", 0.01, 0.40, okl=False, okl_spos=True), row("a_step1000", 0.01, 0.45)]
pick, _ = R.select(rows)
assert pick["tag"] == "a_step1000"
alt, _ = R.select([dict(r, ok_levels=r["ok_levels_spos_only"]) for r in rows])
assert alt["tag"] == "a_step500"

# end to end through the CLI with files
with tempfile.TemporaryDirectory() as d:
    def w(name, obj):
        p = os.path.join(d, name); json.dump(obj, open(p, "w")); return p
    bp = w("base.json", base)
    vals = w("val.json", {"rows": [{"tag": t, "qualifies": q, "ok_scene": True, "ok_replay": True, "ok_co3d": True, "scene_min": 1.0, "absrel": 0.02, "auc30": 88.0}
                                    for t, q in (("r2a_step500", True), ("r2a_step1000", True), ("r2b_step500", False), ("r2_mix_step1500", True))]})
    c1 = w("c1.json", make_report({s: 95 - (3 if s == "0.01" else 0) for s in LEVELS}, {s: 60 for s in LEVELS}))
    c2 = w("c2.json", make_report({s: 95 for s in LEVELS}, {s: 30 for s in LEVELS}))        # lowest print but val-ineligible
    c3 = w("c3.json", make_report({s: 95 - 20 for s in LEVELS}, {s: 5 for s in LEVELS}))   # big scene loss
    ref = w("ref.json", make_report({s: 95 for s in LEVELS}, {s: 1 for s in LEVELS}))
    out = os.path.join(d, "out.json")
    here = os.path.dirname(os.path.abspath(__file__))
    subprocess.run([sys.executable, "r2b_dev_select.py", "--base", bp, "--val", vals, "--ckpt", f"r2a:500={c1}", f"r2b:500={c2}", f"r2a:1000={c3}",
                    "--ref", f"r2_mix:1500={ref}", "--out", out], cwd=here, check=True, capture_output=True)
    res = json.load(open(out))
    assert res["pick"] == "r2a_step500" and not res["none_eligible"], res["pick"]
    el = {r["tag"]: r["eligible"] for r in res["rows"]}
    assert el == {"r2a_step500": True, "r2b_step500": False, "r2a_step1000": False, "r2_mix_step1500": None}, el
print("test_r2b_dev_select OK")
