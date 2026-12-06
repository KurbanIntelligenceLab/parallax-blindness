"""Unit tests for n3_score.py metrics (run: python test_n3_score.py)."""
import numpy as np
from n3_score import auc, ap, reliability, balanced_share_y, bal_weights, sigmoid


def test_auc_ap():
    rng = np.random.default_rng(0)
    s = np.r_[rng.normal(1, 1, 300), rng.normal(0, 1, 500)]; y = np.r_[np.ones(300), np.zeros(500)]
    s[::7] = np.round(s[::7], 1)                                    # some ties
    pairs = (s[y == 1][:, None] > s[y == 0][None]).mean() + 0.5 * (s[y == 1][:, None] == s[y == 0][None]).mean()
    assert abs(auc(s[y == 1], s[y == 0]) - pairs) < 1e-12
    try:
        from sklearn.metrics import average_precision_score
        assert abs(ap(s, y) - average_precision_score(y, s)) < 1e-9
    except ImportError:                                              # reference by brute force: precision at each positive (no ties there)
        o = np.argsort(-s); yy = y[o]; prec = np.cumsum(yy) / np.arange(1, len(yy) + 1)
        assert abs(ap(np.round(s, 12) + 1e-9 * np.arange(len(s)), y) - (prec[yy == 1].mean())) < 0.02
    assert ap(np.r_[np.ones(3), np.zeros(3)], np.r_[np.ones(3), np.zeros(3)]) == 1.0
    assert abs(auc(np.ones(3), np.ones(4)) - 0.5) < 1e-12


def test_reliability():
    rng = np.random.default_rng(1)
    p = rng.uniform(size=200000); y = (rng.uniform(size=p.size) < p).astype(float)
    r = reliability(p, y)
    assert r["ece"] < 0.01 and abs(r["brier"] - 1 / 6) < 0.005     # E[p(1-p)] = 1/6 for a perfectly calibrated uniform p
    r2 = reliability(np.clip(p + 0.2, 0, 1), y)
    assert r2["ece"] > 0.1


def test_balanced():
    # 100 prints, 300 scenes overall; a subset with 50 prints and 30 scenes -> (0.5) / (0.5 + 0.1) = 0.8333
    yall = np.r_[np.ones(100), np.zeros(300)]; yk = np.r_[np.ones(50), np.zeros(30)]
    assert abs(balanced_share_y(yk, yall) - 0.5 / 0.6) < 1e-12
    w = bal_weights(yall)
    assert abs(w[yall == 1].sum() - w[yall == 0].sum()) < 1e-9
    assert abs(sigmoid(0.0) - 0.5) < 1e-12


if __name__ == "__main__":
    test_auc_ap(); test_reliability(); test_balanced()
    print("test_n3_score: 3 tests passed")
