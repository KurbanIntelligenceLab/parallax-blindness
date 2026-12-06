"""Unit tests for t5c_threshold.py (numpy only, no GPU; run: python test_t5c_threshold.py).

1. Recovery: scene ~ N(D(s), 1) vs print ~ N(0, 1) has d'(s) = D(s) exactly (equal-variance Gaussians); with D(s) =
   sqrt(s / 0.1) the d' = 1 threshold interpolated in log s is known (threshold_at on the exact curve) and the estimate from
   the scores (AUROC -> d' -> threshold) recovers it within tolerance; its bootstrap CI contains it.
2. Brackets: a curve already above 1 at the lowest s -> kind 'below', text '< 0.01', no CI/value extrapolated; a curve that
   never reaches 1 -> 'never', '> 0.64'; an uncomputable level that hides a crossing -> 'undefined'.
3. Bootstrap clusters: every resample contains whole scenes (all items of a scene the same number of times).
4. Pairing: two observers with identical scores give identical curves in every resample and ratio exactly 1, CI [1, 1];
   a classical threshold below the lowest level gives a LOWER BOUND on the ratio (upper end unbounded).
5. Near-planar rule drops the pairs for every observer; classical NaN: 'drop' removes the pair, 'nanlow' keeps it (tie).
6. The per-s d' equals harness_report.f1_metrics (dprime) on the same table; extract_model / extract_classical read the
   real file layout (f1_table keying) on a tiny synthetic stimulus tree.
"""
import json, os, tempfile
import numpy as np
from scipy.stats import norm
import harness_report as hr
import t5c_threshold as T
from score import threshold_at

LEVELS = [0.01, 0.02, 0.04, 0.08, 0.16, 0.32, 0.64]


def synth(delta, n_scenes=300, per_scene=10, seed=0, scene_sd=0.0, nan_frac=0.0, rg=None):
    """Cache-like dict: items 'ai_<scene>_001_0000_r<k>' (scene_of -> 'ai_<scene>_001'); scene q ~ N(delta(s), 1), print q ~ N(0, 1)."""
    rng = np.random.default_rng(seed)
    items = [f"ai_{g:03d}_001_{k:04d}_r0" for g in range(n_scenes) for k in range(per_scene)]
    n = len(items)
    off = np.repeat(rng.normal(0, scene_sd, n_scenes), per_scene)[:, None]
    d = np.array([delta(s) for s in LEVELS])[None, :]
    qs = rng.normal(0, 1, (n, len(LEVELS))) + d + off
    qp = rng.normal(0, 1, (n, len(LEVELS))) + off
    if nan_frac:
        qs[rng.random(qs.shape) < nan_frac] = np.nan
        qp[rng.random(qp.shape) < nan_frac] = np.nan
    return {"items": np.array(items), "levels": np.array(LEVELS), "qs": qs, "qp": qp,
            "rg": np.full(qs.shape, 0.2) if rg is None else rg,
            "has_s": np.ones(qs.shape, bool), "has_p": np.ones(qs.shape, bool)}


def test_recovery():
    delta = lambda s: np.sqrt(s / 0.1)
    exact = threshold_at(LEVELS, [delta(s) for s in LEVELS])
    assert abs(exact - 0.0975) < 2e-3, exact                                   # linear-in-log-s interpolation of the exact curve
    c = synth(delta, n_scenes=300, per_scene=10)
    rep = T.analyze({"m": c}, synth(lambda s: 3.0, seed=5), n_boot=300, seed=1)
    m = rep["methods"]["m"]
    for j, s in enumerate(LEVELS):
        assert abs(m["dprime"][j] - delta(s)) < 0.12, (s, m["dprime"][j], delta(s))
    t = m["threshold"]
    assert t["kind"] == "crossing" and abs(np.log(t["value"] / exact)) < 0.15, (t, exact)
    assert t["ci"][0] <= exact <= t["ci"][1], (t["ci"], exact)
    assert t["n_boot_crossing"] == 300 and t["n_boot_undefined"] == 0
    assert rep["n_scenes"] == 300 and rep["n_items"] == 3000
    md = T.to_markdown(rep, "unit test")
    assert "| m |" in md and "classical_drop" in md and "s = 0.64" in md and "m@cs" in md
    return t, exact


def test_brackets():
    c_below = synth(lambda s: 1.8, n_scenes=100, per_scene=6)
    rep = T.analyze({"m": c_below}, synth(lambda s: 0.0, seed=7, n_scenes=100, per_scene=6), n_boot=100, seed=2)
    t = rep["methods"]["m"]["threshold"]
    assert t["kind"] == "below" and t["text"] == "< 0.01" and t["value"] == 0.01 and t["ci"] is None, t
    assert t["n_boot_below"] == 100 and t["n_boot_crossing"] == 0
    rep = T.analyze({"m": synth(lambda s: 0.3, n_scenes=100, per_scene=6)}, synth(lambda s: 0.0, seed=7, n_scenes=100, per_scene=6), n_boot=100, seed=2)
    t = rep["methods"]["m"]["threshold"]
    assert t["kind"] == "never" and t["text"] == "> 0.64" and t["ci"] is None and t["n_boot_never"] == 100, t
    # bracket() directly
    assert T.bracket(LEVELS, [0.2, 0.5, np.nan, 1.2, 1.5, 1.6, 1.7])["kind"] == "undefined"      # no adjacent finite pair crosses
    assert T.bracket(LEVELS, [np.nan, 0.5, 0.7, 0.9, 1.2, 1.5, 1.6])["kind"] == "undefined"
    assert T.bracket(LEVELS, [0.2, np.nan, 0.7, 0.9, 0.95, 0.7, 0.6])["kind"] == "undefined"      # NaN could hide the crossing
    b = T.bracket(LEVELS, [0.2, 0.5, 0.8, 1.2, 1.1, 0.9, 1.3])                                      # first upward crossing
    assert b["kind"] == "crossing" and 0.04 < b["value"] < 0.08, b
    assert T.bracket(LEVELS, [1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6])["kind"] == "below"                # d' = target at the lowest level


def test_clusters_and_pairing():
    c = synth(lambda s: np.sqrt(s / 0.1), n_scenes=40, per_scene=5)
    # unequal scene sizes: drop some items of some scenes
    keep = np.array([not (int(it.split("_")[1]) % 3 == 0 and int(it.split("_")[3]) >= 2) for it in c["items"]])
    c = {k: (v[keep] if isinstance(v, np.ndarray) and v.ndim >= 1 and len(v) == len(keep) else v) for k, v in c.items()}
    items = c["items"].tolist()
    scene = np.array([T.scene_of(k) for k in items])
    methods = {"a": (c["qs"], c["qp"]), "b": (c["qs"].copy(), c["qp"].copy())}
    point, reps, keylog = T.run_bootstrap(methods, items, c["levels"].tolist(), n_boot=100, seed=3)
    assert len(reps) == 100
    for idx in keylog:
        cnt = np.bincount(idx, minlength=len(items))
        mult = {}
        for g in np.unique(scene):
            cg = cnt[scene == g]
            assert cg.min() == cg.max(), "scene split across the resample"        # all items of a scene appear equally often
            mult[g] = cg[0]
        assert sum(mult.values()) == len(np.unique(scene))                         # as many scene draws as scenes
    for r in reps:                                                                 # same resample for both observers (pairing)
        assert np.array_equal(r["a"][0], r["b"][0], equal_nan=True) and np.array_equal(r["a"][1], r["b"][1])
    rep = T.summarize(c["levels"], ["a", "b"], point, reps, [("a", "b")])
    r = rep["ratios"]["a/b"]
    assert r["point_lo"] == 1.0 and r["point_hi"] == 1.0 and r["ci_lo"] == 1.0 and r["ci_hi"] == 1.0, r


def test_ratio_lower_bound():
    model = synth(lambda s: np.sqrt(s / 0.1), n_scenes=200, per_scene=8)
    cls = synth(lambda s: 2.5, n_scenes=200, per_scene=8, seed=9)                    # classical already above d' = 1 at s = 0.01
    rep = T.analyze({"m": model}, cls, n_boot=200, seed=4)
    ct = rep["methods"]["classical_drop"]["threshold"]
    assert ct["kind"] == "below" and ct["text"] == "< 0.01"
    r = rep["ratios"]["m@cs/classical_drop"]
    m_thr = rep["methods"]["m"]["threshold"]["value"]
    assert r["point_hi_inf"] and abs(r["point_lo"] - m_thr / 0.01) < 1e-9, r
    assert r["text"].startswith(">= ") and r["ci_hi_inf"] and r["ci_lo"] > 0.7 * m_thr / 0.01, r
    # classical never reaches 1 (model below): ratio is an upper bound
    rep = T.analyze({"m": synth(lambda s: 2.5, n_scenes=100, per_scene=6)}, synth(lambda s: 0.2, n_scenes=100, per_scene=6, seed=2), n_boot=50)
    r = rep["ratios"]["m@cs/classical_drop"]
    assert r["point_lo"] == 0.0 and abs(r["point_hi"] - 0.01 / 0.64) < 1e-12 and r["text"] == "<= 0.0156", r


def test_near_planar_and_nan():
    n_sc, per = 60, 5
    c = synth(lambda s: np.sqrt(s / 0.1), n_scenes=n_sc, per_scene=per)
    rg = np.full(c["qs"].shape, 0.2)
    flat = np.arange(len(c["items"])) % 4 == 0                                       # a quarter of the items are near-planar
    rg[flat, :] = 0.01
    c["rg"] = rg
    cls = synth(lambda s: 3.0, n_scenes=n_sc, per_scene=per, seed=11)
    cls["qs"][:20, :] = np.nan; cls["qp"][20:50, :] = np.nan                           # the classical test failed on some twins
    rep = T.analyze({"m": c}, cls, min_relief=0.02, n_boot=20, seed=0)
    n_keep = int((~flat).sum())
    assert rep["methods"]["m"]["n_pairs"] == [n_keep] * len(LEVELS), rep["methods"]["m"]["n_pairs"]
    nd = rep["methods"]["classical_drop"]["n_pairs"][0]; nl = rep["methods"]["classical_nanlow"]["n_pairs"][0]
    ok = (~flat) & ~(np.arange(len(flat)) < 50)
    assert nd == int(ok.sum()), (nd, int(ok.sum()))                                  # NaN pairs dropped
    assert nl == n_keep, (nl, n_keep)                                                # NaN kept as 'no evidence'
    assert rep["methods"]["m@cs"]["n_pairs"][0] == nd, "common support must be the classical-valid pairs"
    assert "m@cs/classical_drop" in rep["ratios"] and "m/classical_nanlow" in rep["ratios"]
    assert rep["n_near_planar_excluded_pairs"] == [int(flat.sum())] * len(LEVELS)
    # a classical test that fails on everything: nanlow -> all ties -> d' = 0; drop -> not computable
    cls2 = synth(lambda s: 3.0, n_scenes=20, per_scene=5, seed=1); cls2["qs"][:] = np.nan; cls2["qp"][:] = np.nan
    rep = T.analyze({"m": synth(lambda s: 1.0, n_scenes=20, per_scene=5)}, cls2, n_boot=10)
    assert all(abs(x) < 1e-9 for x in rep["methods"]["classical_nanlow"]["dprime"]), rep["methods"]["classical_nanlow"]["dprime"]
    assert all(x is None for x in rep["methods"]["classical_drop"]["dprime"])


def test_sparse_level_dropped():
    c = synth(lambda s: np.sqrt(s / 0.1), n_scenes=60, per_scene=5)
    keep_n = 8                                                                       # lowest level: only 8 listed pairs
    for k in ("qs", "qp"):
        c[k][keep_n:, 0] = np.nan
    for k in ("has_s", "has_p"):
        c[k][keep_n:, 0] = False
    cls = synth(lambda s: 3.0, n_scenes=60, per_scene=5, seed=3)
    rep = T.analyze({"m": c}, cls, n_boot=30, min_level_pairs=20)
    assert rep["levels_dropped"] == [0.01] and rep["levels"][0] == 0.02 and len(rep["levels"]) == len(LEVELS) - 1
    assert rep["methods"]["classical_drop"]["threshold"]["text"] == "< 0.02"          # the bracket moves to the lowest USED level
    assert rep["classical_pairs_listed"][0] == 300 and rep["classical_nan_pairs"] == [0] * len(rep["levels"])


def test_classical_extra_low_levels():
    """Classical measured at lower levels than the model: the model is judged on its own levels, the ratio is then two-sided."""
    global LEVELS
    old = LEVELS
    try:
        LEVELS = [0.001, 0.0025, 0.005, 0.01, 0.02, 0.04, 0.08, 0.16]
        model = synth(lambda s: np.sqrt(s / 0.1), n_scenes=100, per_scene=6)
        cls = synth(lambda s: np.sqrt(s / 0.004), n_scenes=100, per_scene=6, seed=4)           # d' = 1 at 0.004
        for k in ("qs", "qp"):
            model[k][:, :3] = np.nan
        for k in ("has_s", "has_p"):
            model[k][:, :3] = False
        rep = T.analyze({"m": model}, cls, n_boot=100, seed=1)
    finally:
        LEVELS = old
    c = rep["methods"]["classical_nanlow"]["threshold"]; m = rep["methods"]["m"]["threshold"]
    assert c["kind"] == "crossing" and 0.0025 < c["value"] < 0.005, c
    assert m["kind"] == "crossing" and 0.07 < m["value"] < 0.13, m
    r = rep["ratios"]["m/classical_nanlow"]
    assert not r["point_hi_inf"] and 15 < r["point_lo"] < 40 and r["point_lo"] == r["point_hi"], r


def test_matches_harness_report():
    rng = np.random.default_rng(5)
    tab = {}
    for g in range(30):
        for k in range(3):
            it = f"ai_{g:03d}_001_{k:04d}_r0"
            tab[it] = {s: {"scene": (float(rng.normal(0.5 + 3 * s, 0.4)), 0.0, f"/x/scene/{s}/{it}", 0.2),
                           "print": (float(rng.normal(0.3, 0.4)), 0.0, f"/x/print/{s}/{it}", 0.2)} for s in LEVELS}
    ref = hr.f1_metrics(tab, n_boot=5)
    c = T.pack_table(tab)
    d, n = T.dprime_levels(c["qs"], c["qp"], np.arange(len(c["items"])))
    for j, row in enumerate(ref["per_s"]):
        assert abs(row["dprime"] - d[j]) < 1e-12 and row["n_pairs"] == n[j], (row["dprime"], d[j])


def test_extract_roundtrip():
    with tempfile.TemporaryDirectory() as tmp:
        h = w = 40
        yy, xx = np.mgrid[0:h, 0:w]
        out_dir = os.path.join(tmp, "out", "mdl"); os.makedirs(out_dir)
        lst = []; stats = []
        for it_i, it in enumerate(["ai_001_001_0000_r0", "ai_002_001_0000_r0"]):
            for s in [0.01, 0.04]:
                gt = 2.0 + 0.5 * np.sin(xx / 6.0) * np.cos(yy / 5.0) * (1 + it_i)           # 3D scene depth
                for cls in ["scene", "print"]:
                    sd = os.path.join(tmp, "stim", cls, f"s{s:.4f}", it); os.makedirs(sd, exist_ok=True)
                    json.dump({"s": s, "cls": cls}, open(os.path.join(sd, "meta.json"), "w"))
                    if cls == "scene":
                        np.savez(os.path.join(sd, "gt_depth.npz"), depth=gt[None].astype(np.float32))
                        pred = gt
                    else:
                        pred = 1.0 / (0.5 + 0.002 * xx + 0.001 * yy)                          # flat plane in inverse depth
                    key = sd.rstrip("/").replace("/", "__")[-180:]
                    np.savez(os.path.join(out_dir, key + ".npz"), depth_z=pred[None].astype(np.float32), conf=np.ones((1, h, w), np.float32))
                    lst.append(sd)
                    stats.append({"seq_dir": sd, "off_plane": None if (cls == "print" and it_i == 1) else (0.5 if cls == "scene" else 0.01)})
        lf = os.path.join(tmp, "list.txt"); open(lf, "w").write("\n".join(lst) + "\n")
        jf = os.path.join(tmp, "stats.jsonl"); open(jf, "w").write("\n".join(json.dumps(r) for r in stats) + "\n")
        c = T.extract_model(os.path.join(tmp, "out", "mdl"), [lf])
        assert c["items"].tolist() == ["ai_001_001_0000_r0", "ai_002_001_0000_r0"] and c["levels"].tolist() == [0.01, 0.04]
        assert np.all(c["qs"] > 0.9) and np.all(c["qs"] < 1.1) and np.all(c["qp"] < 0.2), (c["qs"], c["qp"])
        assert np.all(c["has_s"]) and np.all(c["has_p"])
        c_par = T.extract_model(os.path.join(tmp, "out", "mdl"), [lf], workers=3)                # chunked + merged = single pass
        assert c_par["items"].tolist() == c["items"].tolist()
        for k in ("levels", "qs", "qp", "rg", "has_s", "has_p"):
            assert np.array_equal(c_par[k], c[k], equal_nan=True), k
        cc = T.extract_classical([lf], jf)
        assert int(cc["n_seq"]) == 8 and int(cc["n_nan"]) == 2 and int(cc["n_missing_rows"]) == 0
        assert np.isnan(cc["qp"][1]).all() and np.all(cc["has_p"]) and np.all(cc["qs"] == 0.5)
        T.save_cache(os.path.join(tmp, "c.npz"), c)
        c2 = T.load_cache(os.path.join(tmp, "c.npz"))
        assert np.array_equal(c2["qs"], c["qs"]) and c2["items"].tolist() == c["items"].tolist()


if __name__ == "__main__":
    t, exact = test_recovery()
    print(f"recovery: true (interpolated) {exact:.4f}, estimated {t['value']:.4f} CI {t['ci'][0]:.4f}..{t['ci'][1]:.4f}")
    for f in (test_brackets, test_clusters_and_pairing, test_ratio_lower_bound, test_near_planar_and_nan, test_sparse_level_dropped, test_classical_extra_low_levels,
              test_matches_harness_report, test_extract_roundtrip):
        f(); print(f.__name__, "OK")
    print("ALL OK")
