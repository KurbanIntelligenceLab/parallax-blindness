"""Unit tests for h13_table1_k2.py (run: python test_h13_table1_k2.py). Each measure first reproduces a number already on record:
  gate_k2      == f9_fitcheck.gate_f9(T, 0, "min2nf") on VGGT dev and test, where the camera file exists; synthetic nf = 1 case
  cells()      with the frozen gate reproduces R9_data/permodel_summary.csv (all 7 models x 2 sets, incl. the scene-drop CI)
  cells()      with K2 reproduces F9_data/test.json (VGGT: prints s >= 0.04, scene drop pooled / worst and its CI, s = 0.08)
  scenes_flat  with K2 reproduces D1 (VGGT real scenes flattened at 0 < s < 0.04: 6/552 TUM, 9/415 ETH3D; Supp. D 1.1% / 2.2%)
  wilson()     reproduces textbook values (0/10 -> [0, 0.2775]; 13/16 -> [0.570, 0.934] as in the advisor's Action_Items H13)"""
import csv, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from h13_table1_k2 import gate_k2, flat_k2, cells, wilson, load_test, load_dev, SETS
from rigor_tables import sub, flat_final, MODELS
from f9_fitcheck import gate_f9, add_cams

REP = os.path.join(HERE, "..", "..", "ops", "reports")
DATA = os.path.join(REP, "scratch_results", "rigor")


def test_wilson():
    lo, hi = wilson(0, 10)
    assert lo == 0.0 and abs(hi - 0.2775) < 5e-5, (lo, hi)
    lo, hi = wilson(13, 16)
    assert abs(lo - 0.570) < 5e-4 and abs(hi - 0.934) < 5e-4, (lo, hi)
    lo, hi = wilson(5, 10)                                       # symmetric around 0.5
    assert abs((lo + hi) / 2 - 0.5) < 1e-12 and abs(hi - 0.7634) < 5e-4, (lo, hi)


def test_gate_synthetic():
    nan = np.nan
    # info[:, k] = (frame index, rotation misfit rho, fit error e, unused); window 0: two-frame input (nf = 1), one usable frame
    info = np.array([[[1, 2.0, 0.5, 1], [nan, nan, nan, nan], [nan, nan, nan, nan]],
                     [[1, 2.0, 0.5, 1], [2, 0.0, 0.4, 1], [3, 0.0, 0.4, 1]],      # nf = 3, one usable frame -> closed
                     [[1, 2.0, 0.5, 1], [2, 2.5, 1.4, 1], [3, 3.0, 2.0, 1]],      # median fit 1.4 <= 1.5 -> open
                     [[1, 2.0, 1.6, 1], [2, 2.5, 1.7, 1], [3, 3.0, 2.0, 1]]])     # median fit 1.7 > 1.5 -> closed
    g = gate_k2({"info": info})
    assert g.tolist() == [True, False, True, False], g


def test_gate_equals_f9():
    for T, cams in ((load_dev(DATA), "f9_cams_dev.npz"), (load_test(DATA, "vggt"), "f9_cams_test.npz")):
        U = add_cams(dict(T), os.path.join(REP, "F9_data", cams))
        g_ref = gate_f9(U, 0.0, "min2nf")[0]
        g = gate_k2(T)
        assert U["cams_missing"] == 0, U["cams_missing"]
        assert (g == g_ref).all(), int((g != g_ref).sum())


def test_frozen_reproduces_r9_permodel():
    ref = {(r["model"], r["set"]): r for r in csv.DictReader(open(os.path.join(REP, "R9_data", "permodel_summary.csv")))}
    for m in MODELS:
        T = load_test(DATA, m)
        for st in SETS:
            Ts = sub(T, T["set"] == st); c = cells(Ts, flat_final(Ts)); r = ref[(m, st)]
            got = {"print_s0.08_base": c["print_s0.08_base"]["diff"], "print_s0.08_rule": c["print_s0.08_rule"]["diff"],
                   "print_hi_base": c["print_hi_base"]["diff"], "print_hi_rule": c["print_hi_rule"]["diff"],
                   "scene_drop_pooled": c["scene_cost_pooled"]["diff"], "scene_drop_worst": c["scene_cost_worst"]["diff"],
                   "scene_drop_ci_lo(diff)": -c["scene_cost_pooled"]["hi"], "scene_drop_ci_hi(diff)": -c["scene_cost_pooled"]["lo"],
                   "switch_rate_scenes_s>0": c["scenes_flat_pooled"]["diff"], "switch_rate_prints_s>=0.04": c["prints_flat_hi"]["diff"]}
            for k, v in got.items():
                assert abs(round(v, 4) - float(r[k])) < 1.5e-4, (m, st, k, v, r[k])


def test_k2_reproduces_f9_test():
    J = json.load(open(os.path.join(REP, "F9_data", "test.json")))["sets"]
    T = load_test(DATA, "vggt")
    for st in SETS:
        Ts = sub(T, T["set"] == st); c = cells(Ts, flat_k2(Ts)); e = J[st]["eval"]["f9"]; p = J[st]["paired"]
        assert abs(c["print_hi_rule"]["diff"] - e["print_hi"]) < 1e-12
        assert abs(c["scene_cost_pooled"]["diff"] - e["scene_drop_pooled"]) < 1e-12
        assert abs(c["scene_cost_worst"]["diff"] - e["scene_drop_worst"]) < 1e-12
        assert abs(c["print_s0.08_rule"]["diff"] - e["per_s"]["0.08"]["print"]) < 1e-12
        ci = p["scenes_s>0"]["f9-base"]["ci"]                     # rule - base; cells() reports base - rule
        assert abs(c["scene_cost_pooled"]["lo"] + ci[1]) < 1e-12 and abs(c["scene_cost_pooled"]["hi"] + ci[0]) < 1e-12, (c["scene_cost_pooled"], ci)
        ci = p["prints_s>=0.04"]["f9-base"]["ci"]
        assert abs(c["print_hi_rule"]["diff"] - c["print_hi_base"]["diff"] - p["prints_s>=0.04"]["f9-base"]["diff"]) < 1e-12


def test_k2_reproduces_d1_small_s():
    T = load_test(DATA, "vggt")
    for st, (k, n) in (("oodtum", (6, 552)), ("oodeth", (9, 415))):
        Ts = sub(T, T["set"] == st); c = cells(Ts, flat_k2(Ts))
        assert (c["n_flat_small"], c["scenes_flat_small"]["n"]) == (k, n), (st, c["n_flat_small"], c["scenes_flat_small"]["n"])


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn(); print("ok", name)
