"""Unit tests for n3_gyro.py (run: python test_n3_gyro.py)."""
import numpy as np
import n3_gyro as G


def test_phone_error_terms():
    th = np.array([[0.0, 2.0, 0.0], [1.0, 4.0, 0.0], [0.0, 6.0, 3.0]]); dt = np.array([0.1, 0.2, 0.3])
    base = dict(G.PHONE)
    try:
        for k in G.PHONE:
            G.PHONE[k] = 0.0
        e = G.phone_error(th, dt, np.random.default_rng(0), np.random.default_rng(1))
        assert np.abs(e).max() == 0.0                                # every term off -> exact reading
        G.PHONE["scale"] = 0.01
        r = np.random.default_rng(1); r.normal(0, 0, 3); kap = r.normal(0, 0.01, 3)
        e = G.phone_error(th, dt, np.random.default_rng(0), np.random.default_rng(1))
        assert np.allclose(e, kap * th)                              # scale factor only
        G.PHONE["scale"] = 0.0; G.PHONE["nd_dps_rthz"] = 0.01
        E = np.concatenate([G.phone_error(np.zeros((1, 3)), np.array([4.0]), np.random.default_rng(i), np.random.default_rng(0)) for i in range(20000)])
        assert abs(E.std() - 0.01 * 2.0) < 0.001                     # angle random walk: sd = ND sqrt(dt)
    finally:
        G.PHONE.update(base)


def test_robust_sigma():
    rng = np.random.default_rng(0)
    E = np.radians(rng.normal(0, 0.05, (5000, 3, 3)))
    assert abs(G.robust_sigma_deg(E) - 0.05) < 0.002


def test_key():
    assert G.key_of("/a/b/c/") == "__a__b__c"


if __name__ == "__main__":
    test_phone_error_terms(); test_robust_sigma(); test_key()
    print("test_n3_gyro: 3 tests passed")
