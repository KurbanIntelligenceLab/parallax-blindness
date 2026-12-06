"""Apply an RBA-select decision rule with a frozen parameter to refine_ba.py --decision select outputs that were run
with --lr_thresh inf (so their frame-0 depth is still the model's). Frame 0 switches to the saved flat (lam 0) or
flipped (lam -1) fit when the evidence gate is open and the rule fires:
  lr: the better alternative's likelihood ratio over the model exceeds tau;
  se: the free-fit lam is confidently below 1/2, lam + z * SE(lam) < 0.5 (cluster-robust SE); flipped if lam < -0.5;
  region (the frozen RBA-select rule, 23 Oct): flat when LR0 > tau, LR0 >= LR-1, and every grid region with >= 100
  correspondences has a relief gain lam_k < lam_max.
The depth is recomputed with refine_ba.relief_depth from the saved fit parameters, so it equals a direct run.
Lets the parameter be chosen on the dev set before any test-set output carries a decision."""
import argparse, glob, os
import numpy as np
from refine_ba import frame0_grid, relief_depth


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_dir", required=True); ap.add_argument("--out_dir", required=True)
    ap.add_argument("--rule", choices=["lr", "se", "region"], default="lr")
    ap.add_argument("--lam_max", type=float, default=0.3); ap.add_argument("--min_pts", type=int, default=100)
    ap.add_argument("--tau", type=float, default=float("inf")); ap.add_argument("--z", type=float, default=None)
    ap.add_argument("--res", type=int, default=518)
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--n_shards", type=int, default=1)
    a = ap.parse_args()
    assert a.rule != "se" or a.z is not None, "--rule se needs --z"
    os.makedirs(a.out_dir, exist_ok=True)
    files = sorted(glob.glob(os.path.join(a.in_dir, "*.npz")))[a.shard::a.n_shards]
    n_sw = 0
    for f in files:
        z = dict(np.load(f, allow_pickle=True))
        if "rba_hyp" in z:
            assert float(z["rba_decision"]) == 1.0, f"{f}: input already carries a decision (run with --lr_thresh inf)"
            lr0, lrm = float(z["rba_hyp"][5]), float(z["rba_hyp"][6])
            if a.rule == "region":
                rg = z["rba_regions"]; ok = rg[:, 1] >= a.min_pts
                fire = lr0 > a.tau and lr0 >= lrm and ok.any() and bool(np.all(rg[ok, 0] < a.lam_max)); row = 1
            elif a.rule == "se":
                lam, se = (float(v) for v in z["rba_lam_se"])
                fire, row = lam + a.z * se < 0.5, (2 if lam < -0.5 else 1)
            else:
                fire, row = max(lr0, lrm) > a.tau, (1 if lr0 >= lrm else 2)   # rows of rba_hyp_params: lam 1, 0, -1
            if int(z["rba_gate"]) and fire:
                h, da, db, fs = (float(v) for v in z["rba_hyp_params"][row])
                _, _, _, U, V, rho0, pc = frame0_grid(z, a.res)
                z["depth_z"] = z["depth_z"].copy(); z["depth_z"][0] = relief_depth(rho0, U, V, pc, h, da, db, fs)
                z["ra_flag"] = np.int8(1); z["rba_decision"] = np.float32(h); n_sw += 1
        z["rba_rule"] = {"lr": f"lr:{a.tau:g}", "se": f"se:{a.z}", "region": f"region:{a.tau:g}:{a.lam_max:g}"}[a.rule]
        np.savez_compressed(os.path.join(a.out_dir, os.path.basename(f)), **z)
    print(f"[rba_apply] rule={a.rule} tau={a.tau:g} z={a.z} files={len(files)} switched={n_sw}", flush=True)


if __name__ == "__main__":
    main()
