"""E1b evaluation (read once, by the reading of the [E1b][PRE-REG] line in ops/LOG.md): POT-210 poster windows and the crop control.

No method code. The decision is re-read from the saved decision-free fields of refine_ba.py --decision select --lr_thresh inf
--regions 3 (rba_raw): final pipeline = frozen RBA-select (LR0 > 5000, LR0 >= LR-1, max 3x3 region gain < 0.3 over regions with
>= 100 points) with the K2 fit check (f9_fitcheck.gate_f9, rule "min2nf", c = 0: fit check on usable frames, >= min(2, nf) usable
frames). The frozen literal gate (a6_common.rule_record) is reported next to it. A flattened frame 0 is an exact plane (relief 0);
K1 (plane-twin choice) only changes the tilt of that plane, so it does not enter any measure here.
Relief r: a6_common.relief over the central 80 % of the 518 crop (POT: the crop lies inside the poster; GT relief taken as 0, so
q = r / 0.02; control: q = r / max(r_GT, 0.02) with r_GT from the crop of the recorded depth). "3D" = q > 0.5.

  python -I e1b_eval.py --pot DIR --cc DIR --outs 'GLOB' --out PREFIX [--check]
"""
import argparse, glob, json, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from a6_common import FLOOR, TAU, LAM_MAX, MIN_PTS, relief, rule_record, seq_key, boot_ci
from f9_fitcheck import gate_f9

BINS = [(0.0, 0.02), (0.02, 0.04), (0.04, 0.10), (0.10, 0.30)]
BLAB = ["<0.02", "0.02-0.04", "0.04-0.1", "0.1-0.3"]
# pre-registered reading constants (ops/LOG.md [E1b][PRE-REG])
FOOL_P, FOOL_LO, FLOOR_REAL = 0.50, 0.38, 0.38
BASE_MIN_FOR_B = 0.20
CC_FLAT_MAX, CC_FLAT_EXTRA, CC_P3D_DROP = 0.05, 0.03, 0.10


def s_bin(s):
    for i, (a, b) in enumerate(BINS):
        if a <= s < b or (i == len(BINS) - 1 and s == b):
            return i
    return -1


def find(outs, sub, sd):
    k = seq_key(sd) + ".npz"
    for o in outs:
        f = os.path.join(o, sub, "vggt", k)
        if os.path.exists(f):
            return dict(np.load(f, allow_pickle=True))
    return None


def k2_record(z):
    """Gate and outcome of the final pipeline (frozen rule + K2) from one rba_raw npz."""
    if z is None or "rba_hyp" not in z:
        return {"k2_switch": False, "k2_outcome": "missing" if z is None else "single_frame", "k2_gate": 0}
    info = np.asarray(z["rba_info"], float).reshape(-1, 4)
    T = dict(info=info[None], focal=np.zeros(1), cam_rot=np.zeros((1, len(info))))
    g, oc = gate_f9(T, 0.0, "min2nf")
    h = np.asarray(z["rba_hyp"], float); rg = np.asarray(z["rba_regions"], float)
    ok = rg[:, 1] >= MIN_PTS
    lr_ok = h[5] > TAU and h[5] >= h[6]
    reg_ok = bool(ok.any() and np.max(rg[ok, 0]) < LAM_MAX)
    sw = bool(g[0] and lr_ok and reg_ok)
    out = "switch" if sw else (("keep_lr" if not lr_ok else "keep_region") if g[0] else str(oc[0]))
    return {"k2_switch": sw, "k2_outcome": out, "k2_gate": int(g[0])}


def row_of(sd, outs, gt_inv=None):
    zb = find(outs, "base", sd)
    if zb is None:
        return None
    pred = zb["depth_z"][0].astype(np.float64)
    r, rg, n = relief(pred, gt_inv)
    zr = find(outs, "rba_raw", sd)
    rec = rule_record(zr)
    k2 = k2_record(zr)
    zf = find(outs, "final", sd)
    r_final = relief(zf["depth_z"][0].astype(np.float64))[0] if zf is not None else float("nan")
    return dict(r=r, r_gt=rg, n_px=n, frozen_outcome=rec["outcome"], frozen_switch=bool(rec["switch"]), lr0=rec.get("lr0"),
                rmax=rec.get("rmax"), rot=rec.get("rot"), fit=rec.get("fit"), r_final_frozen=r_final, **k2)


def stats(rows, key_base="b3d", key_after="a3d", cl="obj"):
    if not rows:
        return dict(n=0)
    b = np.array([r[key_base] for r in rows], float); a = np.array([r[key_after] for r in rows], float)
    g = [r[cl] for r in rows]
    sw = np.array([r["k2_switch"] for r in rows], float)
    ab = np.array([r["k2_outcome"] in ("poor_fit", "no_evidence") for r in rows], float)
    kp = np.array([r["k2_outcome"] in ("keep_lr", "keep_region") for r in rows], float)
    return dict(n=len(rows), clusters=len(set(g)), base=float(b.mean()), base_ci=boot_ci(b, g), after=float(a.mean()), after_ci=boot_ci(a, g),
                diff=float((a - b).mean()), diff_ci=boot_ci(a - b, g), flatten=float(sw.mean()), flatten_ci=boot_ci(sw, g),
                keep=float(kp.mean()), abstain=float(ab.mean()),
                no_evidence=float(np.mean([r["k2_outcome"] == "no_evidence" for r in rows])),
                poor_fit=float(np.mean([r["k2_outcome"] == "poor_fit" for r in rows])),
                frozen_flatten=float(np.mean([r["frozen_switch"] for r in rows])), r_median=float(np.median([r["r"] for r in rows])))


def fmt(st, k):
    if not st.get("n"):
        return "–"
    lo, hi = st[k + "_ci"]
    return f"{st[k]:.2f} [{lo:.2f}, {hi:.2f}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pot", required=True); ap.add_argument("--cc", required=True); ap.add_argument("--outs", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--check", action="store_true", help="only count outputs (smoke run)")
    a = ap.parse_args()
    outs = sorted(glob.glob(a.outs))
    # ---------------------------------------------------------------- POT
    W = json.load(open(os.path.join(a.pot, "windows.json")))["windows"]
    pot = []
    for w in W:
        sd = os.path.join(a.pot, "sq", w["win"])
        r = row_of(sd, outs)
        if r is None:
            continue
        r.update(win=w["win"], obj=w["vid"], name=w["name"], label=w["label"], motion=w["motion"], s=w["s"], bin=s_bin(w["s"]),
                 bin_f080=s_bin(w["s_f080"]), bin_f125=s_bin(w["s_f125"]), scale=w["scale"], side=w["box"][2])
        r["q"] = r["r"] / FLOOR
        r["b3d"] = bool(r["q"] > 0.5)
        r["a3d"] = bool(r["b3d"] and not r["k2_switch"])
        pot.append(r)
    # ---------------------------------------------------------------- crop control
    C = json.load(open(os.path.join(a.cc, "cc_windows.json")))
    cc = []
    for m in C:
        sd = os.path.join(a.cc, "cc", m["variant"], m["item"])
        gz = np.load(os.path.join(sd, "gt_depth.npz"))["depth"][0].astype(np.float64)
        gi = np.where(gz > 0, 1.0 / np.maximum(gz, 1e-9), 0.0)
        r = row_of(sd, outs, gi)
        if r is None:
            continue
        r.update(item=m["item"], obj=m["rec"], variant=m["variant"], s=m["s"], s_crop=m["s_crop"], bin=s_bin(m["s_crop"]), scale=m["scale"])
        r["q"] = r["r"] / max(r["r_gt"], FLOOR)
        r["is3d"] = bool(r["r_gt"] >= FLOOR)
        r["b3d"] = bool(r["q"] > 0.5)
        r["a3d"] = bool(r["b3d"] and not r["k2_switch"])
        cc.append(r)
    print(f"[e1b_eval] outputs in {len(outs)} dirs; POT windows with output {len(pot)}/{len(W)}; crop-control sequences {len(cc)}/{len(C)}")
    if a.check:
        for nm, rr in (("pot", pot), ("cc", cc)):
            print(f"  {nm}: base {len(rr)}, rba fields {sum(r['k2_outcome'] not in ('missing',) for r in rr)}, final {sum(r['r_final_frozen'] == r['r_final_frozen'] for r in rr)}")
        return
    res = dict(pot={}, cc={}, verdict={})
    L = ["# E1b tables (e1b_eval.py; read once)", ""]
    # POT by label x s bin
    L += ["## POT-210 by content label and s bin (cluster = object)", "",
          "| label | s | n (objects) | base P(3D) | after P(3D) | after − base | flattened | keep | abstain (no ev. / poor fit) | r median |", "|---|---|---|---|---|---|---|---|---|---|"]
    for lab in ("objects", "flat", "deep"):
        for bi in list(range(4)) + ["ge04"]:
            rr = [r for r in pot if r["label"] == lab and (r["bin"] >= 2 if bi == "ge04" else r["bin"] == bi)]
            st = stats(rr)
            res["pot"][f"{lab}|{bi}"] = st
            if st["n"]:
                L.append(f"| {lab} | {'≥0.04' if bi == 'ge04' else BLAB[bi]} | {st['n']} ({st['clusters']}) | {fmt(st, 'base')} | {fmt(st, 'after')} | "
                         f"{fmt(st, 'diff')} | {st['flatten']:.2f} | {st['keep']:.2f} | {st['abstain']:.2f} ({st['no_evidence']:.2f} / {st['poor_fit']:.2f}) | {st['r_median']:.4f} |")
    # by motion type (objects, s >= 0.04)
    L += ["", "## POT objects, s ≥ 0.04, by motion type", "", "| motion | n (objects) | base P(3D) | after P(3D) | flattened | abstain |", "|---|---|---|---|---|---|"]
    for mo in ("scale", "perspective", "unconstrained"):
        st = stats([r for r in pot if r["label"] == "objects" and r["bin"] >= 2 and r["motion"] == mo])
        res["pot"][f"objects|ge04|{mo}"] = st
        if st["n"]:
            L.append(f"| {mo} | {st['n']} ({st['clusters']}) | {st['base']:.2f} | {st['after']:.2f} | {st['flatten']:.2f} | {st['abstain']:.2f} |")
    # per object
    L += ["", "## POT per object (all s)", "", "| object | label | n | base P(3D) | flattened | abstain |", "|---|---|---|---|---|---|"]
    for o in sorted({r["obj"] for r in pot}):
        rr = [r for r in pot if r["obj"] == o]
        L.append(f"| {o} {rr[0]['name']} | {rr[0]['label']} | {len(rr)} | {np.mean([r['b3d'] for r in rr]):.2f} | {np.mean([r['k2_switch'] for r in rr]):.2f} | "
                 f"{np.mean([r['k2_outcome'] in ('poor_fit', 'no_evidence') for r in rr]):.2f} |")
    # focal sensitivity
    for fk in ("bin_f080", "bin_f125"):
        rr = [r for r in pot if r["label"] == "objects" and r[fk] >= 2]
        res["pot"][f"objects|ge04|{fk}"] = stats(rr)
    # crop control
    L += ["", "## Crop control (ooddev TUM real 3D scenes, crop GT relief ≥ 0.02; cluster = recording)", "",
          "| variant | s_crop | n (rec.) | scale | base P(3D) | flattened | after P(3D) | abstain |", "|---|---|---|---|---|---|---|---|"]
    for v in ("centre", "rel", "up"):
        for bi in list(range(4)) + ["ge04"]:
            rr = [r for r in cc if r["variant"] == v and r["is3d"] and (r["bin"] >= 2 if bi == "ge04" else r["bin"] == bi)]
            st = stats(rr)
            if st["n"]:
                st["scale_median"] = float(np.median([r["scale"] for r in rr]))
            res["cc"][f"{v}|{bi}"] = st
            if st["n"]:
                L.append(f"| {v} | {'≥0.04' if bi == 'ge04' else BLAB[bi]} | {st['n']} ({st['clusters']}) | {st['scale_median']:.2f} | {fmt(st, 'base')} | "
                         f"{fmt(st, 'flatten')} | {st['after']:.2f} | {st['abstain']:.2f} |")
    res["cc"]["n_not3d"] = {v: int(sum(1 for r in cc if r["variant"] == v and not r["is3d"])) for v in ("centre", "rel", "up")}
    # ---------------------------------------------------------------- verdicts (pre-registered reading)
    c0 = res["cc"].get("centre|ge04", {}); ok_cc = bool(c0.get("n"))
    for v in ("rel", "up"):
        cv = res["cc"].get(f"{v}|ge04", {})
        ok_cc = ok_cc and bool(cv.get("n")) and cv["flatten"] <= CC_FLAT_MAX and cv["flatten"] <= c0["flatten"] + CC_FLAT_EXTRA \
            and cv["base"] >= c0["base"] - CC_P3D_DROP
    m = res["pot"]["objects|ge04"]
    if m.get("n"):
        if m["base"] >= FOOL_P and m["base_ci"][0] > FOOL_LO:
            va = "FOOLED"
        elif m["base_ci"][1] < FLOOR_REAL:
            va = "NOT FOOLED"
        else:
            va = "UNCLEAR"
        if m["base"] < BASE_MIN_FOR_B:
            vb = "NOTHING TO FIX (base P(3D) < 0.20)"
        elif not ok_cc:
            vb = "NOT INTERPRETABLE (crop control failed)"
        else:
            vb = "TRANSFERS" if m["diff_ci"][1] < 0 else "DOES NOT TRANSFER"
    else:
        va = vb = "NO DATA"
    res["verdict"] = dict(A_fooled=va, B_transfer=vb, crop_control_pass=ok_cc)
    L += ["", f"**Verdict (pre-registered reading):** A real posters fool VGGT: {va}; B the method transfers: {vb}; crop control passes: {ok_cc}"]
    json.dump(dict(res=res, pot_rows=pot, cc_rows=cc), open(a.out + ".json", "w"), indent=1, default=float)
    open(a.out + ".md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
