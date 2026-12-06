"""Unit tests of rba_region_eval.py's metrics and rule logic on synthetic arrays (no cluster files).
(1) twin_metrics reproduces the harness q (harness_report.f1_table: plane residual of 1/pred over the scene GT's, central
mask); (2) region_metrics: a frame whose picture region is replaced by an exact plane gives q_p = 0, the untouched remainder
keeps its q_r, the flattened shares are 1 and 0; a flat frame gives q_p = q_r = 0; (3) seg_select applies every condition
of the segment rule; (4) comp(): the whole-frame rule takes precedence, rule -1 = whole-frame rule only, None = base;
(5) scene_drop and paired_boot on a hand-made example. Run: python test_rba_region_eval.py"""
import numpy as np
import rba_region_eval as E
from analyze_all import plane_resid, central_mask
from rba_region import SEG_COLS

H = W = 518


def main():
    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[0:H, 0:W]
    gt = 2.0 + 0.5 * np.sin(xx / 40.0) * np.cos(yy / 50.0)
    pred = gt * (1 + 0.1 * np.sin(xx / 17.0))
    ok = []
    # (1)
    m = central_mask(H, W) & (gt > 0) & (pred > 0)
    q_ref = plane_resid(1 / pred, m) / plane_resid(1 / gt, m)
    tm = E.twin_metrics(pred.astype(np.float32), gt.astype(np.float32), np.zeros((H, W), bool))
    ok.append(abs(tm["q"] - q_ref) < 1e-5); print("1 twin q", tm["q"], q_ref)
    # (2)
    pm = np.zeros((H, W), bool); pm[100:300, 120:330] = True
    plane = 1 / (0.4 + 0.001 * xx + 0.0005 * yy)
    depicted = 3.0 + np.cos(xx / 30.0)
    gtd = {"depth": np.stack([np.where(pm, plane, gt)] * 4).astype(np.float16), "poster_mask": np.stack([pm] * 4),
           "depicted": np.where(pm, depicted, 0).astype(np.float16)}
    pred_b = np.where(pm, plane * (1 + 0.2 * np.sin(xx / 13.0)), pred).astype(np.float32)      # hallucinated relief inside
    b = E.region_metrics(pred_b, gtd, np.zeros((H, W), bool))
    pred_f = np.where(pm, plane, pred).astype(np.float32)
    f = E.region_metrics(pred_f, gtd, pm)
    z = E.region_metrics(np.ones((H, W), np.float32), gtd, np.ones((H, W), bool))
    print("2 base", {k: round(v, 4) for k, v in b.items()}, "\n  flat poster", {k: round(v, 4) for k, v in f.items()},
          "\n  flat frame", {k: round(v, 4) for k, v in z.items()})
    ok.append(b["q_p"] > 0.05 and f["q_p"] < 1e-4 and abs(f["q_r"] - b["q_r"]) < 1e-9 and f["fp"] == 1 and f["fr"] == 0
              and z["q_p"] < 1e-6 and z["q_r"] < 1e-6)
    # (3)
    ci = {k: i for i, k in enumerate(SEG_COLS)}
    st = np.full((2, len(SEG_COLS)), np.nan, np.float32)
    for j in range(2):
        st[j, ci["area_px"]] = 0.1 * H * W; st[j, ci["med_res0"]] = 0.4; st[j, ci["D"]] = 5000; st[j, ci["delta_px"]] = 2.5
        st[j, ci["lam_free"]] = 0.1; st[j, ci["max_sub_lam"]] = 0.2
    st[1, ci["max_sub_lam"]] = 0.6
    sg = {"seg_gate": np.int8(1), "seg_stats": st}
    t = [E.seg_select(sg, (1000, 0.3, 2, 0.02), H * W) == (0,), E.seg_select(sg, (1000, 0.5, 2, 0.02), H * W) == (0,),
         E.seg_select(sg, (1000, 0.7, 2, 0.02), H * W) == (0, 1), E.seg_select(sg, (10000, 0.7, 2, 0.02), H * W) == (),
         E.seg_select(sg, (1000, 0.7, 3, 0.02), H * W) == (), E.seg_select(sg, (1000, 0.7, 2, 0.2), H * W) == (),
         E.seg_select({"seg_gate": np.int8(0), "seg_stats": st}, (0, 0.7, 0, 0.02), H * W) == ()]
    st2 = st.copy(); st2[0, ci["med_res0"]] = 2.0
    t.append(E.seg_select({"seg_gate": np.int8(1), "seg_stats": st2}, (1000, 0.7, 2, 0.02), H * W) == (1,))
    print("3 seg_select", t); ok.append(all(t))
    # (4)
    r = {"wf": True, "wf_m": {"q": 0.0}, "base": {"q": 0.9}, "subsets": [{"q": 0.9}, {"q": 0.3}], "rule_sub": [1]}
    r2 = dict(r, wf=False)
    t = [E.comp(r, 0)["q"] == 0.0, E.comp(r, -1)["q"] == 0.0, E.comp(r, None)["q"] == 0.9,
         E.comp(r2, 0)["q"] == 0.3, E.comp(r2, -1)["q"] == 0.9]
    print("4 comp", t); ok.append(all(t))
    # (5)
    R = []
    for i in range(40):
        R.append({"s": 0.08, "cls": "scene", "scene": f"c{i % 5}", "base": {"q": 0.9, "rel": 0.1}, "wf": False, "wf_m": {"q": 0.0},
                  "subsets": [{"q": 0.9}, {"q": 0.1}], "rule_sub": [1 if i < 4 else 0]})
    pooled, worst = E.scene_drop(R, 0)
    pb = E.paired_boot([(x, float(E.comp(x, 0)["q"] > 0.5)) for x in R], [(x, float(x["base"]["q"] > 0.5)) for x in R])
    print("5 scene drop", pooled, worst, pb)
    ok.append(abs(pooled - 0.1) < 1e-9 and abs(worst - 0.1) < 1e-9 and abs(pb["diff"] + 0.1) < 1e-9 and pb["ci"][0] <= -0.1 <= pb["ci"][1])
    print("PASS" if all(ok) else f"FAIL {ok}")


if __name__ == "__main__":
    main()
