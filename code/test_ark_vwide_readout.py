"""Unit test for ark_vwide_readout.decide: the frozen rule's gate, LR and region conditions, and the rotation override."""
import numpy as np
from ark_vwide_readout import decide

info = np.array([[1, 1.2, 0.5, 1], [2, 0.3, 0.4, 0], [3, 0.2, 0.6, 0]])     # k, rot, fit error, evid (saved)
hyp = np.array([0, 0, 0, 0, 0, 9000.0, 100.0])                              # LR0 = 9000, LR-1 = 100
reg = np.array([[0.1, 300], [0.2, 250], [0.9, 50]])                         # the 0.9 cell has too few points: ignored


def test_decide():
    assert decide(info, hyp, reg)                                           # gate open (1.2 > 0.8 and > 0.5 + 0.3), LR, regions
    assert not decide(info, hyp, reg, rot=[0.7, 0.3, 0.2])                  # wide grid explains the rotation: gate shut
    assert not decide(info, hyp, reg, rot=[np.nan, 0.3, 0.2])               # missing frame: no evidence
    assert not decide(info, np.r_[hyp[:5], 4000.0, 100.0], reg)             # LR0 below tau
    assert not decide(info, hyp, np.array([[0.1, 300], [0.4, 150]]))        # a populated region keeps relief
    bad_fit = info.copy(); bad_fit[:, 2] = [0.2, 1.9, 1.8]                   # median fit error 1.8 > 1.5: abstain
    assert not decide(bad_fit, hyp, reg)


if __name__ == "__main__":
    test_decide(); print("1 / 1 PASS")
