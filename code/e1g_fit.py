"""E1g fits: the frozen RBA-select rule with and without the frozen gyroscope mode on the phone clips (e1g_phone.py ingest).

Same RAFT points for every variant (rba_oracle.py corr on the sq crops of the batch); rba_oracle / refine_ba / n3_gyro are
imported, not edited. Variants (as n3_gyro.fit_one, without GT cameras):
  ref         refine_ba as is (rba_oracle 'ref': 6-DoF cameras, focal in [0.8, 1.25]), tau 5000: the frozen rule without gyro on
              these points (paired check of the ingest pipeline's refine_ba + rba_apply decision, the reference decision);
  gyro        frozen gyro mode (N3b): rotation k = exp([w_k]x) R_gyro,k, every component of w_k within +-3 sigma, sigma = 0.0654 deg
              (the ETH3D real-gyro sigma of N3b, box +-0.196 deg); null 'no translation' = best pure rotation inside the box;
              translations and focal free; tau* = 5e4;
  gyro_exact  the gyro reading taken as exact (rba_oracle 'rot'), tau 5000 (N3b secondary).
Decision n3_gyro.sw: gate AND LR0 > tau AND LR0 >= LR-1 AND max region gain < 0.3 (regions >= 100 points); outcome labels as
a6_common.rule_record (switch / keep_lr / keep_region / poor_fit / no_evidence).
  e1g_fit.py fit   --batch_dir $S/captures/<batch> --corr_dir D --out_jsonl F [--workers 8]     (cluster CPU)
  e1g_fit.py table --batch_dir DIR --fit_jsonl F --out_md M                                     (local, after the fetch)
"""
import argparse, json, os, sys, time
import numpy as np
import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

SIGMA_DEG = 0.0654
TAU_REF, TAU_GYRO, TAU_EXACT, LAM_MAX = 5000.0, 5e4, 5000.0, 0.3
VARIANTS = {"ref": TAU_REF, "gyro": TAU_GYRO, "gyro_exact": TAU_EXACT}


def outcome(x, tau):
    """Frozen-rule outcome of one variant record at threshold tau (labels of a6_common.rule_record)."""
    if not x.get("ok"):
        return "fit_failed"
    if x["gate"]:
        lr_ok = x["lr0"] > tau and x["lr0"] >= x["lrm"]
        reg_ok = x["rmax"] == x["rmax"] and x["rmax"] < LAM_MAX
        return "switch" if (lr_ok and reg_ok) else ("keep_lr" if not lr_ok else "keep_region")
    return "poor_fit" if any(x["evid"]) else "no_evidence"


def fit_variants(f0, c, cam_model, data, rids, pts, Rs, sigma_deg=SIGMA_DEG):
    """ref, gyro (box) and gyro_exact on one sequence's points; Rs = gyro rotations frame 0 -> k (x_k = R x_0)."""
    from rba_oracle import run_variant, rot_null, Cams
    from refine_ra import rotation_free_focal
    nf = len(data)
    Rs = [np.asarray(R, float) for R in Rs]
    sd = np.radians(sigma_deg)
    var = {}
    e_rot = [rotation_free_focal(p0, q, f0, c)[0] if len(p0) >= 30 else 0.0 for p0, q in pts]
    var["ref"] = run_variant(Cams("ref", nf), data, rids, nf, e_rot, cam_model.ravel(), None)
    e_box = [rot_null(p0, q, f0, c, R, box=3 * sd) for (p0, q), R in zip(pts, Rs)]
    var["gyro"] = run_variant(Cams("rotb", nf, Rg=Rs, sd=sd), data, rids, nf, e_box, np.r_[np.zeros(3 * nf), cam_model[:, 3:].ravel()], None)
    rv = np.array([cv2.Rodrigues(R)[0].ravel() for R in Rs])
    e_known = [rot_null(p0, q, f0, c, R) for (p0, q), R in zip(pts, Rs)]
    var["gyro_exact"] = run_variant(Cams("rot", nf, rv=rv), data, rids, nf, e_known, cam_model[:, 3:].ravel(), None)
    dec = {v: outcome(var[v], tau) for v, tau in VARIANTS.items()}
    # diagnostic: the model's own rotation vs the gyro reading, per frame (deg)
    model_vs_gyro = [float(np.degrees(np.linalg.norm(cv2.Rodrigues(cv2.Rodrigues(cam_model[k, :3].reshape(3, 1))[0] @ Rs[k].T)[0])))
                     for k in range(nf)]
    return var, dec, model_vs_gyro


_CTX = None


def fit_one(item):
    from rba_oracle import load_corr
    clip, f = item
    t0 = time.time()
    try:
        sdir, key, f0, c, cam_model, data, rids, pts = load_corr(f)
        var, dec, mvg = fit_variants(f0, c, cam_model, data, rids, pts, _CTX[clip]["R"])
        return {"clip": clip, "key": key, "seq_dir": sdir, "f0": f0, "n_pts": [len(p) for p, _ in pts], "var": var, "decision": dec,
                "model_rot_vs_gyro_deg": mvg, "gyro_angle_deg": _CTX[clip]["angle_deg"], "sigma_deg": SIGMA_DEG,
                "taus": VARIANTS, "runtime_s": time.time() - t0}
    except Exception as e:
        return {"clip": clip, "file": f, "error": repr(e)[:300]}


def cmd_fit(a):
    global _CTX
    from multiprocessing import Pool
    from a6_common import seq_key
    clips = json.load(open(os.path.join(a.batch_dir, "clips.json")))
    _CTX = json.load(open(os.path.join(a.batch_dir, "gyro.json")))
    items = [(c["clip"], os.path.join(a.corr_dir, seq_key(os.path.join(a.batch_dir, "sq", c["clip"])) + ".npz")) for c in clips]
    missing = [f for _, f in items if not os.path.exists(f)]
    if missing:
        sys.exit(f"missing corr files: {missing}")
    print(f"[fit] {len(items)} clips, sigma {SIGMA_DEG} deg (box +-{3 * SIGMA_DEG:.3f}), taus {VARIANTS}", flush=True)
    with Pool(min(a.workers, len(items))) as pool, open(a.out_jsonl, "w") as fh:
        for r in pool.imap_unordered(fit_one, items):
            fh.write(json.dumps(r) + "\n"); fh.flush()
            print(f"  {r['clip']}: {r.get('decision', r.get('error'))}", flush=True)
    print("[fit] done", flush=True)


LAB = {"switch": "FLATTEN", "keep_lr": "keep (LR does not reject the model)", "keep_region": "keep (a region gain >= 0.3)",
       "poor_fit": "abstain: poor fit", "no_evidence": "abstain: no translation evidence", "fit_failed": "fit failed", "missing": "no output",
       "single_frame": "single frame"}


def _f(x, nd=3):
    return "" if x is None or (isinstance(x, float) and x != x) else f"{x:.{nd}f}"


def cmd_table(a):
    clips = {c["clip"]: c for c in json.load(open(os.path.join(a.batch_dir, "clips.json")))}
    ing = {r["clip"]: r for r in json.load(open(os.path.join(a.batch_dir, "out", "table.json")))}
    sest = json.load(open(os.path.join(a.batch_dir, "s_est.json")))
    fits = {}
    for l in open(a.fit_jsonl):
        r = json.loads(l); fits[r["clip"]] = r
    twin = a.twin_clip
    r_twin = ing[twin]["r_base"] if twin in ing else float("nan")
    rows = []
    order = sorted(clips, key=lambda k: (clips[k]["truth"] != "3d", clips[k]["kind"] != "rot", k))
    for k in order:
        c, g, ft = clips[k], ing.get(k, {}), fits.get(k, {})
        dec = ft.get("decision", {})
        r0 = g.get("r_base", float("nan"))
        flat = {"frozen": bool(g.get("switch")), **{v: dec.get(v) == "switch" for v in VARIANTS}}
        row = {"clip": k, "type": "real" if c["truth"] == "3d" else "monitor", "motion": "rot" if c["kind"] == "rot" else "slide",
               "s": sest[k]["s_sq"], "gyro_angle_deg": c["gyro_angle_deg"][-1], "r": r0, "called_3d": g.get("called_3d"),
               "frozen": g.get("outcome", "missing"), "frozen_gate": g.get("gate"), "frozen_lr0": g.get("lr0"), "frozen_rmax": g.get("rmax"),
               "frozen_rot_px": g.get("rot"), "r_after_frozen": g.get("r_after"),
               **{f"{v}": dec.get(v, "missing") for v in VARIANTS},
               **{f"{v}_gate": ft.get("var", {}).get(v, {}).get("gate") for v in VARIANTS},
               **{f"{v}_lr0": ft.get("var", {}).get(v, {}).get("lr0") for v in VARIANTS},
               **{f"{v}_lrm": ft.get("var", {}).get(v, {}).get("lrm") for v in VARIANTS},
               **{f"{v}_rmax": ft.get("var", {}).get(v, {}).get("rmax") for v in VARIANTS},
               **{f"{v}_enull_max": max(ft["var"][v]["e_null"]) if ft.get("var", {}).get(v, {}).get("ok") else None for v in VARIANTS},
               **{f"{v}_fit_med": float(np.median(ft["var"][v]["errs"])) if ft.get("var", {}).get(v, {}).get("ok") else None for v in VARIANTS},
               "model_rot_vs_gyro_deg": ft.get("model_rot_vs_gyro_deg"), "flat": flat}
        q0 = r0 / r_twin if row["type"] == "monitor" else float("nan")
        row["q_before"] = q0
        row["q_after"] = {nm: (0.0 if fl else q0) for nm, fl in flat.items()}
        rows.append(row)
    json.dump(rows, open(a.out_md.replace(".md", ".json"), "w"), indent=1, default=float)
    L = ["| clip | type | motion | s (5-95 %) | gyro angle 0->3 (deg) | base r | VGGT says | frozen rule | gyro mode (tau 5e4) | gyro exact (tau 5000) | "
         "q before | q after: frozen / gyro / exact |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        s = r["s"]
        qa = r["q_after"]
        qtxt = "" if r["type"] != "monitor" else f"{_f(r['q_before'], 2)}"
        qatxt = "" if r["type"] != "monitor" else f"{_f(qa['frozen'], 2)} / {_f(qa['gyro'], 2)} / {_f(qa['gyro_exact'], 2)}"
        L.append(f"| {r['clip']} | {r['type']} | {r['motion']} | {s[0]:.3f} ({s[1]:.3f}-{s[2]:.3f}) | {r['gyro_angle_deg']:.2f} | {_f(r['r'], 4)} | "
                 f"{'3D' if r['called_3d'] else 'flat'} | {LAB.get(r['frozen'], r['frozen'])} | {LAB.get(r['gyro'], r['gyro'])} | "
                 f"{LAB.get(r['gyro_exact'], r['gyro_exact'])} | {qtxt} | {qatxt} |")
    L += ["", "Evidence per variant (gate / LR0 / LR-1 / max region gain / null misfit max px / fit median px):", "",
          "| clip | frozen (ingest): gate, LR0, rmax, rot px | ref (same points) | gyro mode | gyro exact | VGGT rot vs gyro (deg, k=1..3) |", "|---|---|---|---|---|---|"]
    for r in rows:
        ev = lambda v: (f"{int(bool(r[v + '_gate']))}, {_f(r[v + '_lr0'], 0)}, {_f(r[v + '_lrm'], 0)}, {_f(r[v + '_rmax'], 2)}, "
                        f"{_f(r[v + '_enull_max'], 2)}, {_f(r[v + '_fit_med'], 2)}") if r[v + "_gate"] is not None else "missing"
        L.append(f"| {r['clip']} | {int(r['frozen_gate'] or 0)}, {_f(r['frozen_lr0'], 0)}, {_f(r['frozen_rmax'], 2)}, {_f(r['frozen_rot_px'], 2)} | "
                 f"{ev('ref')} ({LAB.get(r['ref'], r['ref']).split(' (')[0]}) | {ev('gyro')} | {ev('gyro_exact')} | "
                 f"{', '.join(_f(x, 2) for x in (r['model_rot_vs_gyro_deg'] or []))} |")
    open(a.out_md, "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("fit"); p.add_argument("--batch_dir", required=True); p.add_argument("--corr_dir", required=True)
    p.add_argument("--out_jsonl", required=True); p.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "8")))
    p = sp.add_parser("table"); p.add_argument("--batch_dir", required=True); p.add_argument("--fit_jsonl", required=True)
    p.add_argument("--out_md", required=True); p.add_argument("--twin_clip", default="koridorg_slide2", help="the real clip the monitor photo was taken from")
    a = ap.parse_args()
    {"fit": cmd_fit, "table": cmd_table}[a.cmd](a)
