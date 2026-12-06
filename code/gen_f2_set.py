"""Generate the F2 pilot set and the ideal-observer sensitivities.

Set: FoV levels x {dome, bowl} x {dots, sprites} x seeds, plus a positive control
(FoV 60, rotation 30 deg, sprites). Writes sequences under <out>/<cell>/<seed>/ and a list file.

Ideal observers (correspondence level, dot-position noise sigma = jitter px):
  SKE  : knows the exact reversed alternative (reflected relief on the same reference rays,
         rotating the other way);  d' = ||uv_true - uv_alt|| / sigma
  GLRT : best rigid perspective interpretation constrained to the reversed basin, cameras free;
         d' ~ ||residual|| / sigma  (noise-free residual; slightly optimistic)
Both are upper bounds on what an image-based observer can do, since they are given the
dot correspondences that the networks must find themselves.
"""
import argparse, json, os
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Rot
from stim_f2_dots import generate, save, W


def ideal_observer(fov, rot, n_dots, n_frames, hfrac=0.5, obj_frac=0.5, seed=0):
    rng = np.random.default_rng(seed)
    f = (W / 2) / np.tan(np.radians(fov) / 2); Z0 = 10.0
    R = obj_frac * (W / 2) / f * Z0; h = hfrac * R
    rho = R * np.sqrt(rng.uniform(0, 1, n_dots)); phi = rng.uniform(0, 2 * np.pi, n_dots)
    x, y = rho * np.cos(phi), rho * np.sin(phi)
    zrel = -h * np.sqrt(np.clip(1 - (rho / R) ** 2, 0, 1))
    c = np.array([0, 0, Z0]); angs = np.radians(np.linspace(0, rot, n_frames))
    render = lambda P: f * P[:, :2] / P[:, 2:3]
    fr = lambda P0, s: [(P0 - c) @ Rot.from_rotvec([0, s * a, 0]).as_matrix().T + c for a in angs]
    P = np.c_[x, y, zrel + Z0]
    obs = np.concatenate([render(Q) for Q in fr(P, 1)])
    rays = np.c_[obs[:n_dots] / f, np.ones(n_dots)]
    zr = Z0 - zrel
    alt = np.concatenate([render(Q) for Q in fr(rays * zr[:, None], -1)])
    ske = float(np.linalg.norm(alt - obs))
    lo, hi = zr - 0.5 * h, zr + 0.5 * h
    def unpack(xv):
        P1 = rays * xv[:n_dots, None]; out = [P1]
        for k in range(n_frames - 1):
            rv = xv[n_dots + 6 * k:n_dots + 6 * k + 3]; t = xv[n_dots + 6 * k + 3:n_dots + 6 * k + 6]
            out.append(P1 @ Rot.from_rotvec(rv).as_matrix().T + t)
        return out
    resid = lambda xv: np.concatenate([render(Q) for Q in unpack(xv)]).ravel() - obs.ravel()
    x0 = [zr]
    for a in angs[1:]:
        Rm = Rot.from_rotvec([0, -a, 0]); x0 += [Rm.as_rotvec(), c - Rm.as_matrix() @ c]
    x0 = np.concatenate(x0)
    lb = np.r_[lo, -np.inf * np.ones(6 * (n_frames - 1))]; ub = np.r_[hi, np.inf * np.ones(6 * (n_frames - 1))]
    sol = least_squares(resid, x0, bounds=(lb, ub), method="trf", max_nfev=4000)
    return ske, float(np.linalg.norm(sol.fun))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--io_seeds", type=int, default=8)
    a = ap.parse_args()
    fovs = [1, 2, 4, 8, 15, 30, 60]
    rot, n_dots, n_frames, jitter = 6.0, 100, 4, 1.0
    lst = []
    cells = [(fov, rot, mode) for fov in fovs for mode in ["dots", "sprites"]] + [(60, 30.0, "sprites_posctrl")]
    for fov, r, mode in cells:
        m = "sprites" if mode.startswith("sprites") else mode
        for cls in ["dome", "bowl"]:
            for s in range(a.seeds):
                d = os.path.join(a.out, f"fov{fov:02d}_rot{int(r):02d}_{mode}_{cls}", f"s{s:03d}")
                if not os.path.exists(os.path.join(d, "meta.json")):
                    fr, meta = generate(fov, r, cls, n_dots, n_frames, jitter=jitter, mode=m, seed=1000 * s + 7)
                    save(fr, meta, d)
                lst.append(d)
    with open(os.path.join(a.out, "list_f2.txt"), "w") as fh:
        fh.write("\n".join(lst) + "\n")
    io = {}
    for fov, r in [(f, rot) for f in fovs] + [(60, 30.0)]:
        vals = [ideal_observer(fov, r, n_dots, n_frames, seed=s) for s in range(a.io_seeds)]
        ske, glrt = np.array(vals).T
        io[f"fov{fov:02d}_rot{int(r):02d}"] = {"fov": fov, "rot": r, "sigma_px": jitter,
                                              "dprime_ske": float(ske.mean() / jitter),
                                              "dprime_glrt": float(glrt.mean() / jitter)}
        print(fov, r, io[f"fov{fov:02d}_rot{int(r):02d}"], flush=True)
    json.dump(io, open(os.path.join(a.out, "ideal_observer_f2.json"), "w"), indent=1)
