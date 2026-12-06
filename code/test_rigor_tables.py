"""Unit tests of the metric code in rigor_tables.py (synthetic tables, no data): AUC with ties, ROC, cluster bootstrap, gate and region rules,
the dev criterion. Run: python test_rigor_tables.py"""
import numpy as np
import rigor_tables as R


def toy(n=8):
    return {"n": n, "q": np.ones(n), "rel": np.full(n, 0.1), "cls": np.array(["scene"] * n), "s": np.full(n, 0.08),
            "gate": np.ones(n, int), "lr0": np.full(n, 1e4), "lrm": np.zeros(n), "rot": np.full(n, 5.0),
            "regions": np.tile(np.array([[0.1, 200.0]] * 9)[None], (n, 1, 1)), "info": np.tile(np.array([[1, 3.0, 0.5, 1]] * 3, float)[None], (n, 1, 1)),
            "lam": np.zeros(n), "se": np.ones(n), "sift_opf": np.full(n, np.nan)}


def test_auc():
    assert R.auc_ties(np.array([2.0, 3.0]), np.array([0.0, 1.0])) == 1.0
    assert R.auc_ties(np.array([1.0, 1.0]), np.array([1.0, 1.0])) == 0.5
    assert abs(R.auc_ties(np.array([1.0, 2.0]), np.array([1.5, 0.0])) - 0.75) < 1e-12
    assert abs(R.auc_ties(np.array([-np.inf, 1.0]), np.array([-np.inf, -np.inf])) - 0.75) < 1e-12   # 2 ties (0.5 each) + 2 wins over 4 pairs


def test_roc():
    pos, neg = np.array([3.0, 2.0, 1.0]), np.array([2.5, 0.5])
    pts = R.roc_points(pos, neg)
    assert pts[0][1:] == (0.0, 1 / 3)               # threshold 3: one print, no scene
    assert R.tpr_at_fpr(pos, neg, 0.0) == 1 / 3 and R.tpr_at_fpr(pos, neg, 0.5) == 1.0 and R.tpr_at_fpr(pos, neg, 1.0) == 1.0   # thr 1: FPR 0.5, TPR 1


def test_boot():
    labels = np.array(list("aabbccdd")); b = R.Boot(labels, B=500)
    a, bb = np.zeros(8), np.ones(8)
    d = b.diff(np.ones(8, bool), a, bb)
    assert d["diff"] == -1 and d["lo"] == -1 and d["hi"] == -1 and d["n_clusters"] == 4
    a2 = np.array([1, 1, 0, 0, 0, 0, 0, 0.]); d = b.diff(np.ones(8, bool), a2, np.zeros(8))
    assert abs(d["diff"] - 0.25) < 1e-12 and 0 <= d["lo"] <= 0.25 <= d["hi"] <= 1.0      # one of four clusters carries the whole difference


def test_gate():
    T = toy(2)
    assert R.gate_of(T).all()                                        # rot 3 > 0.8 and > fit 0.5 + 0.3, median fit 0.5 <= 1.5
    T["info"][1, :, 2] = 2.0                                          # poor fit: median fit 2 > 1.5 -> no gate
    assert R.gate_of(T).tolist() == [True, False]
    T = toy(1); T["info"][0, :, 1] = 0.7; T["info"][0, :, 2] = 0.2
    assert not R.gate_of(T).any() and R.gate_of(T, A=0.5).all()       # absolute floor 0.8 px
    T = toy(1); T["info"][0, :, 1] = 0.7; T["info"][0, :, 2] = 0.6
    assert not R.gate_of(T, A=0.5).any() and R.gate_of(T, A=0.5, M=0.05).all()    # margin over the fit


def test_regions():
    T = toy(3)
    T["regions"][1, 4] = [0.9, 200.0]                                 # one region keeps the relief -> no flat
    T["regions"][2, 4] = [0.9, 50.0]                                  # the same region has too few points -> ignored
    f = R.flat_final(T)
    assert f.tolist() == [True, False, True]
    assert R.flat_final(T, min_pts=10).tolist() == [True, False, False]
    T["regions"][0, :, 1] = 10.0                                      # no populated region -> undecided (NaN) -> keep
    assert not R.flat_final(T)[0]
    assert np.isnan(R.rmax_of(T)[0])


def test_dev_summary_and_rules():
    n = 4
    T = toy(2 * n); T["cls"][:n] = "print"; T["q"][:n] = 1.0; T["s"][:] = [0.08] * 2 * n
    out = np.where(np.arange(2 * n) < n, 0.0, 1.0)                    # all prints flattened, scenes kept
    pooled, worst, pr = R.dev_summary(T, out)
    assert pooled == 0 and worst == 0 and pr == 0.0
    out2 = out.copy(); out2[n] = 0.0                                  # one scene flattened (n scenes < 30: only the pooled drop counts)
    pooled, worst, pr = R.dev_summary(T, out2)
    assert abs(pooled - 1 / n) < 1e-12 and worst == 0.0
    M = R.test_metrics(T, out2)
    assert abs(M["scene_drop"] - 1 / n) < 1e-12 and M["print_hi"] == 0.0 and M["print_hi_base"] == 1.0
    assert R.q_flat(T, np.arange(2 * n) < n).tolist() == out.tolist()
    assert (R.q_free_lam(T) == 0.0).all()                              # lam = 0 with the gate open


if __name__ == "__main__":
    for k, v in list(globals().items()):
        if k.startswith("test_"):
            v(); print("PASS", k)
