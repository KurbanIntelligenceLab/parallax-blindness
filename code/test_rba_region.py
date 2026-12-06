"""Unit test of rba_region.analyse on a synthetic sequence with exact geometry (no RAFT, no network).

Scene: a 3D frame (two slanted walls meeting in a ridge, a box in front, a sinusoidal bump) seen by 4 cameras with a lateral
baseline s * z_med (s = 0.08) and small rotations; dense flow is the exact projection plus N(0, 0.15 px) noise. A flat
poster (a plane at its own depth, 25% of the frame) covers part of frame 0. The "model" depth is the truth outside the poster
and the poster's plane plus a hallucinated relief inside it (its depicted scene).
Checks: (1) one segment covers >= 80% of the poster and <= 10% of it lies outside the poster; (2) that segment's deviance is
large (> 1000), its free gain and every voting sub-cell gain < 0.3, and the flat plane depth matches the poster's (< 5%:
the focal scale is free, and at small baselines focal and relief trade off (bas-relief), so the plane's absolute depth comes
out a few percent off while its flatness is exact);
(3) no other segment has a free gain < 0.5 with positive deviance; (4) the gate is open; (5) the control (same scene, no
poster, model = truth everywhere) gives no segment with gain < 0.5 and positive deviance; (6) at s = 0 (pure rotation) the
gate is closed; (7) flat_depth changes only the selected segment's pixels.
Run: python test_rba_region.py"""
import argparse
import numpy as np
import cv2
import rba_region as rr
from refine_ba import frame0_grid

H = W = 518
F = 600.0
C = np.array([(W - 1) / 2, (H - 1) / 2])


def scene(poster):
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    u, v = (xx - C[0]) / F, (yy - C[1]) / F
    z = 3.0 + 1.2 * np.abs(u) - 0.4 * v                               # two walls meeting in a ridge
    z = z - 0.25 * np.exp(-((u + 0.15) ** 2 + (v - 0.15) ** 2) / 0.01)  # a bump
    box = (np.abs(u - 0.2) < 0.08) & (np.abs(v - 0.2) < 0.08)
    z = np.where(box, 2.2, z)
    rho = 1 / z
    pm = np.zeros((H, W), bool)
    rho_model = rho.copy()
    if poster:
        pm[60:320, 40:290] = True                                     # ~24% of the frame
        n = np.array([0.1, -0.05, 1.0]); n /= np.linalg.norm(n); c = 2.4 * n[2]
        rho_p = (n[0] * u + n[1] * v + n[2]) / c                      # inverse depth of the plane n.X = c
        rho = np.where(pm, rho_p, rho)
        bumpy = 0.25 * rho_p * np.sin(9 * u) * np.cos(7 * v)          # the depicted scene's hallucinated relief
        rho_model = np.where(pm, rho_p + bumpy, rho)
    return rho, rho_model, pm, u, v


def cams(s, z_med=3.0, rot=True, rng=None):
    out = []
    for k in range(1, 4):
        rv = rng.normal(0, 0.01, 3) if rot else np.zeros(3)
        t = np.array([s * z_med * k / 3, 0.002 * k, 0.01 * s * z_med * k]) if s > 0 else np.zeros(3)
        out.append(np.r_[rv, t])
    return out


def flows_of(rho, u, v, cs, noise, rng):
    X = np.stack([u / rho, v / rho, 1 / rho], -1).reshape(-1, 3)
    yy, xx = np.mgrid[0:H, 0:W]
    fl, ok = [], []
    for cam in cs:
        R, _ = cv2.Rodrigues(cam[:3].reshape(3, 1))
        Xk = X @ R.T + cam[3:]
        px = F * Xk[:, 0] / Xk[:, 2] + C[0]; py = F * Xk[:, 1] / Xk[:, 2] + C[1]
        f = np.stack([px.reshape(H, W) - xx, py.reshape(H, W) - yy], -1) + rng.normal(0, noise, (H, W, 2))
        fl.append(f.astype(np.float32))
        ok.append((px.reshape(H, W) >= 0) & (px.reshape(H, W) <= W - 1) & (py.reshape(H, W) >= 0) & (py.reshape(H, W) <= H - 1))
    return np.stack(fl), np.stack(ok)


def run(poster, s, seed=0):
    rng = np.random.default_rng(seed)
    rho, rho_model, pm, u, v = scene(poster)
    cs = cams(s, rng=rng)
    fl, ok = flows_of(rho, u, v, cs, 0.15, rng)
    z = {"depth_z": np.repeat((1 / rho_model)[None].astype(np.float32), 4, 0), "focal_px": np.full(4, F), "res": W}
    D0, f0, c, U, V, rho0, pc = frame0_grid(z)
    a = argparse.Namespace(n_corr=2500, thr_px=1.0, max_seg=8, lam_sd=0.5, fs_sd=0.1, pl_sd=1.0, cell_px=0.5, rot_margin_px=0.3,
                           rot_abs_px=0.8, fit_max_px=1.5, nfev=150)
    cam0 = [cc + np.r_[rng.normal(0, 0.003, 3), rng.normal(0, 0.01, 3)] for cc in cs]     # a model's camera guess
    out = rr.analyse(None, fl, ok, D0, f0, c, U, V, rho0, pc, cam0, rng, a)
    return out, pm, rho, z


def main():
    ci = {k: i for i, k in enumerate(rr.SEG_COLS)}
    res = {}
    out, pm, rho, z = run(True, 0.08)
    lab, st = out["seg_labels"], out["seg_stats"]
    cover = [((lab == j + 1) & pm).sum() / pm.sum() for j in range(len(st))]
    j = int(np.argmax(cover))
    m = lab == j + 1
    res["1_cover"] = (cover[j], (m & ~pm).sum() / max(m.sum(), 1))
    s = st[j]
    res["2_poster_seg"] = dict(D=float(s[ci["D"]]), lam_free=float(s[ci["lam_free"]]), max_sub=float(s[ci["max_sub_lam"]]),
                               n_vote=int(s[ci["n_sub_vote"]]), delta=float(s[ci["delta_px"]]))
    D_flat = rr.flat_depth(z, st, float(out["seg_fs"]), lab, [j])
    rel = np.abs(D_flat[m & pm] * rho[m & pm] - 1)
    res["2_flat_depth_rel_err_med"] = float(np.median(rel))
    others = [(int(k), float(st[k, ci["lam_free"]]), float(st[k, ci["D"]])) for k in range(len(st)) if k != j]
    res["3_others"] = others
    res["4_gate"] = int(out["seg_gate"])
    changed = D_flat != z["depth_z"][0]
    res["7_only_segment_changed"] = bool(not (changed & ~m).any())
    out_c, _, _, _ = run(False, 0.08)
    stc = out_c["seg_stats"]
    res["5_control"] = [(int(k), float(stc[k, ci["lam_free"]]), float(stc[k, ci["D"]])) for k in range(len(stc))]
    out_0, _, _, _ = run(True, 0.0)
    res["6_gate_s0"] = int(out_0["seg_gate"])
    for k_, v_ in res.items():
        print(k_, v_)
    ok = (res["1_cover"][0] >= 0.8 and res["1_cover"][1] <= 0.1 and res["2_poster_seg"]["D"] > 1000
          and res["2_poster_seg"]["lam_free"] < 0.3 and (res["2_poster_seg"]["n_vote"] == 0 or res["2_poster_seg"]["max_sub"] < 0.3)
          and res["2_flat_depth_rel_err_med"] < 0.05 and not any(l < 0.5 and d > 0 for _, l, d in others)
          and res["4_gate"] == 1 and not any(l < 0.5 and d > 0 for _, l, d in res["5_control"]) and res["6_gate_s0"] == 0
          and res["7_only_segment_changed"])
    print("PASS" if ok else "FAIL")


if __name__ == "__main__":
    main()
