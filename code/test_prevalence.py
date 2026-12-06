"""Unit tests of the prevalence statistics (synthetic label images / boxes, no data). Run: python test_prevalence.py"""
import numpy as np
import prevalence_hypersim as H
import prevalence_arkit as A
import prevalence_tables as T


def test_view_stats():
    sem = np.full((10, 10), 1, np.int32); inst = np.zeros((10, 10), np.int32)
    sem[:2, :5] = 11; inst[:2, :5] = 7                      # picture, 10 px
    sem[5:7, :5] = 11; inst[5:7, :5] = 8                    # a second picture, 10 px
    sem[9, :] = -1                                            # unlabeled row (10 px)
    share, top, n_inst = H.view_stats(sem, inst)
    assert abs(share.sum() - 1) < 1e-6 and abs(share[11] - 0.2) < 1e-6 and abs(share[0] - 0.1) < 1e-6
    j = H.FLAT_IDS.index(11)
    assert abs(top[j] - 0.1) < 1e-6 and n_inst[j] == 2      # the largest single picture is 10 % of the image, two pictures
    assert top[H.FLAT_IDS.index(25)] == 0


def test_boot_mean():
    x = np.array([1.0, 1.0, 0.0, 0.0]); g = np.array(["a", "a", "b", "b"])
    m, lo, hi = A.boot_mean(x, g, B=500)
    assert m == 0.5 and 0 <= lo <= 0.5 <= hi <= 1
    m, lo, hi, bal = T.boot(x, g, B=500)
    assert m == 0.5 and bal == 0.5


def test_clip_and_area():
    sq = np.array([[-10.0, -10.0], [10.0, -10.0], [10.0, 10.0], [-10.0, 10.0]])      # 20 x 20 square centred on the frame corner
    c = A.clip_poly_to_rect(sq, 0, 0, 640, 480)
    assert abs(A.poly_area(c) - 100.0) < 1e-6                 # only the 10 x 10 quarter lies inside the frame


if __name__ == "__main__":
    for k, v in list(globals().items()):
        if k.startswith("test_"):
            v(); print("PASS", k)
