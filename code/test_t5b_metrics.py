"""Unit tests for the T5b metrics (harness_report_t5b.py).

Synthetic: (1) F3 table with P(convex | hollow) = 1 up to s = 0.005 and 0 from 0.01 on -> s* is
the log-midpoint 0.00707 with a zero-width CI, area = 2/7; (2) a contrast of a table with itself
gives delta 0 [0, 0]; a table vs its 'never flips' version gives delta area = area - 1;
(3) F2 table with P(dome | bowl) = 1 up to FoV 8 and 0 from 15 -> crossover FoV = sqrt(8 * 15).
Real data (optional --out_root, --f3tex list): f3_summary reproduces harness_report.f3_metrics
(point estimates of P(convex | hollow) per s and s*) on the pilot outputs.
"""
import argparse, json
import numpy as np
from harness_report_t5b import f3_summary, f3_contrast, f2_summary, f3_table
from harness_report import f3_metrics

LV = [0, 0.005, 0.01, 0.02, 0.04, 0.08, 0.16]


def synth_f3(flip_from=0.01, n=25, rng=None):
    rng = rng or np.random.default_rng(0)
    tab = {}
    for i in range(n):
        tab[f"x_r{i:03d}"] = {s: {"convex": 0.9 + 0.01 * rng.standard_normal(),
                                  "hollow": (0.5 if s < flip_from else -0.5) + 0.01 * rng.standard_normal()} for s in LV}
    return tab


def run_synthetic():
    res = {}
    t = synth_f3()
    o = f3_summary(t, 200)
    res["sstar"] = o["crossover_s"]; res["sstar_ci"] = o["crossover_s_ci"]; res["area"] = o["prior_area"]
    assert abs(o["crossover_s"] - np.sqrt(0.005 * 0.01)) < 1e-9, o["crossover_s"]
    assert o["crossover_s_ci"][0] == o["crossover_s_ci"][1]
    assert abs(o["prior_area"] - 2 / 7) < 1e-9
    assert all(abs(r["p_convex_on_convex"] - 1) < 1e-9 for r in o["per_s"])
    never = synth_f3(flip_from=1.0)
    o2 = f3_summary(never, 200)
    assert o2["crossover_s"] == "> 0.16" and o2["crossover_boot_undefined"] == 200
    c0 = f3_contrast(t, t, 200)
    assert c0["delta_area"] == 0 and c0["delta_area_ci"] == [0.0, 0.0] and c0["delta_log10_sstar"] == 0
    c1 = f3_contrast(t, never, 200)
    assert abs(c1["delta_area"] - (2 / 7 - 1)) < 1e-9 and c1["delta_log10_sstar"] is None
    res["contrast_self"] = c0; res["contrast_never"] = c1
    fovs = [1, 2, 4, 8, 15, 30, 60]
    t2 = {f"s{i:03d}": {fv: {"dome": 0.8, "bowl": 0.5 if fv <= 8 else -0.5} for fv in fovs} for i in range(30)}
    o3 = f2_summary(t2, 200)
    assert abs(o3["crossover_fov"] - np.sqrt(8 * 15)) < 1e-9, o3["crossover_fov"]
    res["f2_crossover"] = o3["crossover_fov"]
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_root")
    ap.add_argument("--models", nargs="*", default=[])
    ap.add_argument("--f3tex")
    ap.add_argument("--report", required=True)
    a = ap.parse_args()
    res = {"synthetic": run_synthetic()}
    for m in a.models:
        md = f"{a.out_root}/{m}"
        new = f3_summary(f3_table(md, a.f3tex), 200)
        old = f3_metrics(md, a.f3tex, 200)
        pn = [r["p_convex_on_hollow"] for r in new["per_s"]]; po = [r["p_convex_on_hollow"] for r in old["per_s"]]
        res[m] = {"p_new": pn, "p_old": po, "sstar_new": new["crossover_s"], "sstar_old": old["crossover_s"],
                  "match": bool(np.allclose(pn, po) and str(new["crossover_s"]) == str(old["crossover_s"]))}
        assert res[m]["match"], res[m]
    json.dump(res, open(a.report, "w"), indent=1, default=float)
    print(json.dumps(res, indent=1, default=float))
