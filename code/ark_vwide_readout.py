"""ARKit room windows under the wide focal search of the gate (V-wide, H14c), read once after ark_focal_check.py.

Inputs: the per-frame rotation residuals of h14b/h14c_rot_variant.py run on the A6b sq windows (VGGT; frozen grid rho_A
and wide grid rho_B on the same RAFT points) and the saved decision-free fields of A6b (rba_raw: rba_info, rba_hyp,
rba_regions). Everything except the rotation residual is the saved run. The decision is the frozen whole-frame rule as in
A6b (refine_ba.py gate: a frame carries translation evidence if rot > 0.8 px and rot > fit + 0.3 px; the median fit
error must be <= 1.5 px; then LR0 > 5000, LR0 >= LR-1 and every region with >= 100 points has gain < 0.3).
Rules compared: saved (A6b), frozen-re (rho_A of this run), V-wide (rho_B). All A6b windows are real rooms; a flattened
window is a real room flattened by mistake.
Usage: python ark_vwide_readout.py --root $S/a6b/ark --rho_dir DIR_WITH_part_*.csv --out OUT.json
"""
import argparse, csv, glob, json, os
import numpy as np

TAU, LAM_MAX, MIN_PTS = 5000.0, 0.3, 100
ROT_ABS, ROT_MARGIN, FIT_MAX = 0.8, 0.3, 1.5


def decide(info, hyp, regions, rot=None):
    """Frozen whole-frame rule on one window; rot (per frame, same order as info) replaces the saved rotation residual."""
    info = np.asarray(info, float); h = np.asarray(hyp, float); rg = np.asarray(regions, float)
    r = info[:, 1] if rot is None else np.asarray(rot, float)
    err = info[:, 2]
    with np.errstate(invalid="ignore"):
        evid = np.isfinite(r) & (r > ROT_ABS) & (r > err + ROT_MARGIN)
    gate = bool(evid.any() and np.median(err) <= FIT_MAX)
    lr0, lrm = float(h[5]), float(h[6])
    ok = rg[:, 1] >= MIN_PTS
    reg_ok = bool(ok.any() and np.max(rg[ok, 0]) < LAM_MAX)
    return bool(gate and lr0 > TAU and lr0 >= lrm and reg_ok)


def wilson(k, n, z=1.959964):
    if n == 0:
        return [float("nan")] * 2
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; hw = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [max(0.0, c - hw), min(1.0, c + hw)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True); ap.add_argument("--rho_dir", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    R = {}
    for f in sorted(glob.glob(os.path.join(a.rho_dir, "part_*.csv"))):
        for r in csv.DictReader(open(f)):
            if r["model"] == "vggt":
                R[(r["key"], int(r["k"]))] = (float(r["rho_A"]), float(r["rho_B"]))
    wins = [l.strip() for l in open(os.path.join(a.root, "lists/ark_sq.txt")) if l.strip()]
    flat31 = {os.path.basename(l.strip().rstrip("/")) for l in open(os.path.join(a.root, "lists/ark_sq_rule_flattened_room.txt")) if l.strip()}
    rows, miss = [], 0
    for wd in wins:
        key = wd.rstrip("/").replace("/", "__")[-180:]
        z = None
        for part in ("sq_00", "sq_01"):
            p = os.path.join(a.root, "outputs", part, "rba_raw/vggt", key + ".npz")
            if os.path.exists(p):
                z = np.load(p, allow_pickle=True); break
        if z is None or "rba_hyp" not in z.files:
            continue
        info = np.asarray(z["rba_info"], float)
        rA, rB = [], []
        for k in info[:, 0]:
            v = R.get((key, int(round(k))))
            if v is None:
                miss += 1; v = (np.nan, np.nan)
            rA.append(v[0]); rB.append(v[1])
        m = json.load(open(os.path.join(wd, "meta.json")))
        rows.append(dict(name=os.path.basename(wd.rstrip("/")), scene=str(m["scene"]), level=float(m["level"]),
                         flat31=os.path.basename(wd.rstrip("/")) in flat31,
                         saved=decide(info, z["rba_hyp"], z["rba_regions"]),
                         frozen_re=decide(info, z["rba_hyp"], z["rba_regions"], rA),
                         vwide=decide(info, z["rba_hyp"], z["rba_regions"], rB)))
    out = {"n_windows": len(rows), "missing_frames": miss, "saved_equals_A6b_list": int(sum(r["saved"] == r["flat31"] for r in rows))}
    for rule in ("saved", "frozen_re", "vwide"):
        k = sum(r[rule] for r in rows)
        out[rule] = {"flattened": k, "rate": k / len(rows), "wilson95": wilson(k, len(rows)),
                     "scans": len({r["scene"] for r in rows if r[rule]}),
                     "by_level": {str(l): [sum(r[rule] for r in rows if r["level"] == l), sum(1 for r in rows if r["level"] == l)]
                                  for l in sorted({r["level"] for r in rows})}}
    out["of_the_31_still_flat_under_vwide"] = sum(r["vwide"] for r in rows if r["flat31"])
    out["new_under_vwide"] = sum(r["vwide"] and not r["saved"] for r in rows)
    json.dump({"summary": out, "rows": rows}, open(a.out, "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
