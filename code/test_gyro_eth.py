"""Unit tests for gyro_eth.py (numpy/scipy; run: python test_gyro_eth.py).

Synthetic rig: a smooth camera orientation R_wc(t) (100 Hz GT), an IMU rotated by a known R_bc, a constant gyro bias, a
known IMU time offset and white gyro noise (210 Hz, timestamps on the camera clock minus the offset).
1. integ_rot of a constant rate w over T equals exp(w T); integ_lin matches it to first order.
2. calibrate recovers R_cb (< 0.1 deg), the bias (< 2e-3 rad/s) and the time offset (+-2 ms grid).
3. The relative rotation built as in main (R_cb D^T R_cb^T over camera timestamps) matches the GT relative rotation
   x_k = R x_0 to < 0.05 deg over 0.3 s, and over a backward 2.5 s interval (frame k before frame 0), when bias and offset
   are known (noise-free gyro).
"""
import numpy as np
from scipy.spatial.transform import Rotation as Rot
import gyro_eth as G


def rig(bias=np.array([0.004, -0.006, 0.002]), off=0.012, noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    gt_t = np.arange(0, 60, 0.01)
    rv = np.stack([0.3 * np.sin(0.7 * gt_t), 0.25 * np.sin(1.1 * gt_t + 1), 0.2 * np.sin(0.5 * gt_t + 2)], 1)
    gt_R = Rot.from_rotvec(rv)                                            # camera-to-world
    R_bc = Rot.from_euler("xyz", [20, -35, 80], degrees=True)
    imu_tt = np.arange(0.02, 59.98, 1 / 210.0)                           # true times
    h = 1e-4
    Ra, Rb = Rot.from_rotvec(np.stack([np.interp(imu_tt - h, gt_t, rv[:, j]) for j in range(3)], 1)), \
        Rot.from_rotvec(np.stack([np.interp(imu_tt + h, gt_t, rv[:, j]) for j in range(3)], 1))
    w_c = (Ra.inv() * Rb).as_rotvec() / (2 * h)                           # camera body rate
    w_b = R_bc.apply(w_c)                                                 # IMU frame: w_b = R_bc w_c
    w_b = w_b + bias + noise * rng.normal(size=w_b.shape)
    return gt_t, gt_R, imu_tt - off, w_b, R_bc, bias, off                 # IMU stamps = true time - off


def test_integration():
    t = np.arange(0, 1.0, 0.005); w = np.tile([0.2, -0.1, 0.3], (len(t), 1))
    D = G.integ_rot(t, w, 0.1, 0.4, np.zeros(3))
    assert np.allclose(D.as_rotvec(), np.array([0.2, -0.1, 0.3]) * 0.3, atol=1e-9)
    assert np.allclose(G.integ_lin(t, w, np.array([0.1]), np.array([0.4]))[0], np.array([0.2, -0.1, 0.3]) * 0.3, atol=1e-9)
    print("1 integration: ok")


def test_calibrate():
    gt_t, gt_R, imu_t, imu_w, R_bc, bias, off = rig(noise=0.003)
    o, R, b, res = G.calibrate(gt_t, gt_R, imu_t, imu_w)
    err = np.degrees(np.linalg.norm((Rot.from_matrix(R) * R_bc).as_rotvec()))   # R_cb * R_bc = I
    assert err < 0.1 and np.allclose(b, bias, atol=2e-3) and abs(o + off) <= 0.0021, (err, b, o)
    print(f"2 calibrate: R_cb err {err:.3f} deg, bias err {np.abs(b - bias).max():.1e}, offset shift {o * 1e3:.0f} ms (true {-off * 1e3:.0f}): ok")


def test_relative():
    gt_t, gt_R, imu_t, imu_w, R_bc, bias, off = rig(noise=0.0)
    Rcb = R_bc.inv(); t0, tk = 20.0, 20.3
    D = G.integ_rot(imu_t, imu_w, t0 - off, tk - off, bias)
    Rk = (Rcb * D.inv() * Rcb.inv()).as_matrix()
    i0, ik = int(round(t0 / 0.01)), int(round(tk / 0.01))
    Rgt = (gt_R[ik].inv() * gt_R[i0]).as_matrix()
    e = np.degrees(np.linalg.norm(Rot.from_matrix(Rk @ Rgt.T).as_rotvec()))
    assert e < 0.05, e
    t0, tk = 20.0, 17.5                                                   # frame k recorded 2.5 s before frame 0
    D = G.integ_rot(imu_t, imu_w, t0 - off, tk - off, bias)
    Rk = (Rcb * D.inv() * Rcb.inv()).as_matrix()
    Rgt = (gt_R[int(round(tk / 0.01))].inv() * gt_R[int(round(t0 / 0.01))]).as_matrix()
    e2 = np.degrees(np.linalg.norm(Rot.from_matrix(Rk @ Rgt.T).as_rotvec()))
    assert e2 < 0.05, e2
    print(f"3 relative rotation: {e:.4f} deg forward, {e2:.4f} deg backward: ok")


if __name__ == "__main__":
    test_integration(); test_calibrate(); test_relative()
    print("all tests passed")
