"""Unit tests for the Test3R baseline: self-consistency metric, q, sample builder, evaluation helpers (python test_tta_test3r.py)."""
import json, os, sys, tempfile
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tta_test3r_infer import tri_consistency, q_of
from tta_test3r_sample import draw
from analyze_all import plane_resid, central_mask
from tta_test3r_eval import evaluate, CONDS


def pairs_complete(V):
    i1 = [i for i in range(V) for j in range(i)]; i2 = [j for i in range(V) for j in range(i)]
    return i1 + i2, i2 + i1                                            # make_pairs: complete graph + symmetrize


def test_tri_consistency():
    V, H, W = 4, 6, 5
    i1, i2 = pairs_complete(V)
    rng = np.random.default_rng(0)
    X = rng.normal(size=(V, H, W, 3)) + 3
    same = np.stack([X[a] for a in i1])                               # every pair predicts the same map for its first view
    l1, rel, n = tri_consistency(i1, i2, same)
    assert n == V * 3 and l1 == 0 and rel == 0, (l1, rel, n)          # 4 refs x C(3, 2) triplets
    off = same.copy()
    for p, (a, b) in enumerate(zip(i1, i2)):
        off[p] = X[a] + 0.1 * b                                       # pair (a, b): offset 0.1 * b on every coordinate
    l1, rel, n = tri_consistency(i1, i2, off)
    exp = np.mean([0.1 * abs(j - k) for i in range(V) for j in range(V) for k in range(j + 1, V) if i not in (j, k)])
    assert abs(l1 - exp) < 1e-12, (l1, exp)
    l1s, rels, _ = tri_consistency(i1, i2, 10 * off)                  # tri_rel is scale-free, tri_l1 scales
    assert abs(rels - rel) < 1e-12 and abs(l1s - 10 * l1) < 1e-9


def test_q():
    with tempfile.TemporaryDirectory() as d:
        sd = os.path.join(d, "scene", "s0.0800", "x_0001"); os.makedirs(sd)
        h = w = 64
        yy, xx = np.mgrid[0:h, 0:w]
        gt = 2.0 + 0.3 * np.sin(xx / 7.0) * np.cos(yy / 9.0)
        np.savez(os.path.join(sd, "gt_depth.npz"), depth=gt[None].astype(np.float32))
        q, rg = q_of(gt.astype(np.float32), sd)
        assert abs(q - 1) < 1e-6, q
        m = central_mask(h, w)
        assert abs(rg - plane_resid(1 / gt.astype(np.float32), m)) < 1e-9
        plane = 1 / (0.5 + 0.001 * xx + 0.002 * yy)                    # a plane in inverse depth: q = 0
        assert q_of(plane.astype(np.float32), sd)[0] < 1e-4
        q2, _ = q_of((2 * gt).astype(np.float32), sd)                  # scale-free
        assert abs(q2 - 1) < 1e-5


def test_draw():
    rng = np.random.default_rng(1)
    rows = []
    for st, pre in (("oodtum", "tum-fr1-desk"), ("oodeth", "eth-cables1")):
        for s in (0.0, 0.04, 0.08, 0.16, 0.32):
            for it in range(30):
                for c in ("print", "scene"):
                    if s == 0.08 and it == 0 and c == "scene":
                        continue                                       # unpaired item must never be drawn
                    rows.append((st, f"{pre}_{it:04d}", s, c, rng.uniform(0, 0.1)))
    T = {"set": np.array([r[0] for r in rows]), "item": np.array([r[1] for r in rows]), "s": np.array([r[2] for r in rows]),
         "cls": np.array([r[3] for r in rows]), "rel": np.array([r[4] for r in rows]), "n": len(rows)}
    T["seq_dir"] = np.array([f"/x/{r[3]}/s{r[2]:.4f}/{r[1]}" for r in rows]); T["scene"] = np.array([r[1].rsplit("_", 1)[0] for r in rows])
    T["rec"] = T["scene"]
    W = draw(T, 10, 5, 0)
    for st in ("oodtum", "oodeth"):
        for s in (0.04, 0.08, 0.16):
            sub = [w for w in W if w["set"] == st and w["s"] == s]
            assert len(sub) == 20 and {w["item"] for w in sub if w["cls"] == "print"} == {w["item"] for w in sub if w["cls"] == "scene"}
            assert not (s == 0.08 and any(w["item"].endswith("_0000") for w in sub))
        rot = [w for w in W if w["set"] == st and w["s"] == 0]
        assert len(rot) == 5 and all(w["cls"] == "scene" and w["rel"] >= 0.02 for w in rot)
    assert len({w["seq_dir"] for w in W}) == len(W)
    for k in range(len(W) - 1):                                        # print and scene of an item are adjacent
        if W[k]["cls"] == "print":
            assert W[k + 1]["item"] == W[k]["item"] and W[k + 1]["cls"] == "scene" and W[k + 1]["s"] == W[k]["s"]
    assert draw(T, 10, 5, 0) == W                                      # deterministic


def test_evaluate():
    """Synthetic windows: Test3R flattens half of the TUM prints at s = 0.08 and one TUM scene; nothing else changes."""
    rows = []
    for st in ("oodtum", "oodeth"):
        for s in (0.0, 0.04, 0.08, 0.16):
            for it in range(8):
                for c in (("scene",) if s == 0 else ("print", "scene")):
                    rows.append(dict(set=st, s=s, cls=c, rel=0.05, scene=f"{st}-sc{it % 4}", item=f"{st}_{it}"))
    n = len(rows)
    W = {k: np.array([r[k] for r in rows]) for k in rows[0]}
    for c in CONDS + ("saved", "rba"):
        W[c] = np.where(W["cls"] == "print", 0.9, 1.0)
    W["flat"] = np.zeros(n, bool)
    tgt = (W["set"] == "oodtum") & (W["s"] == 0.08) & (W["cls"] == "print") & (np.array([int(i.split("_")[1]) for i in W["item"]]) < 4)
    W["t3r_cos"] = np.where(tgt, 0.1, W["t3r_cos"])
    sc1 = (W["set"] == "oodtum") & (W["s"] == 0.04) & (W["cls"] == "scene") & (W["item"] == "oodtum_0")
    W["t3r_cos"] = np.where(sc1, 0.2, W["t3r_cos"])
    W["rba"] = np.where((W["cls"] == "print") & (W["s"] > 0), 0.0, W["rba"]); W["flat"] = (W["cls"] == "print") & (W["s"] > 0)
    for c in ("base_cos", "zp_cos", "t3r_cos"):
        for m in ("tri_rel", "tri_l1", "ga_loss"):
            W[f"{m}_{c}"] = np.full(n, 2.0 if c == "base_cos" else 1.0)
    for k in ("q_n1a100", "maxrel_n1a100", "q_h100", "prompt_abs_mean", "mem"):
        W[k] = np.full(n, np.nan)
    W["t_window"] = np.ones(n); W["t_adapt"] = np.ones(n)
    E = evaluate(W)
    P = E["TUM"]["prints"]
    assert P["s=0.08"]["t3r_cos"]["mean"] == 0.5 and P["s=0.08"]["base_cos"]["mean"] == 1.0
    assert abs(P["pooled"]["d_t3r_cos"]["diff"] + 4 / 24) < 1e-12 and P["s=0.04"]["d_t3r_cos"]["diff"] == 0
    assert P["s=0.08"]["flips_t3r"] == {"3D->flat": 4, "flat->3D": 0}
    assert E["ETH3D"]["prints"]["pooled"]["d_t3r_cos"]["diff"] == 0 and P["pooled"]["rba"]["mean"] == 0
    Q = E["TUM"]["scenes"]
    assert abs(Q["s=0.04"]["cost_t3r_cos"]["diff"] - 1 / 8) < 1e-12 and Q["worst_cost_t3r_cos"] == Q["s=0.04"]["cost_t3r_cos"]["diff"]
    assert Q["pooled"]["cost_rba"]["diff"] == 0 and abs(Q["pooled"]["cost_t3r_cos"]["diff"] - 1 / 24) < 1e-12
    R = E["TUM"]["rot"]
    assert R["base_cos"]["n"] == 8 and R["changed_t3r_cos"]["mean"] == 0 and R["rba_flat_share"]["mean"] == 0
    g = E["TUM"]["selfcons"]["prints s>=0.04"]["tri_rel"]
    assert g["share_t3r_lower"] == 1.0 and abs(g["mean_log_ratio_t3r"]["mean"] - np.log(0.5)) < 1e-12
    assert E["TUM"]["n"]["prints"]["s=0.08"] == 8 and E["TUM"]["n"]["rot"] == 8


if __name__ == "__main__":
    for f in (test_tri_consistency, test_q, test_draw, test_evaluate):
        f(); print("ok", f.__name__)
