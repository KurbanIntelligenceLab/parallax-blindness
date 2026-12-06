"""N3b: gyroscope mode of RBA-select. The rotation source is never taken as exact: the frozen rule runs with each frame's
rotation free inside a +-3 sigma box around the source reading, sigma measured on dev against GT (no decision used).

Pre-registered in ops/LOG.md (28 Oct 15:47, [N3b][PRE-REG]). Same RAFT points, hypotheses, gate thresholds and decision as S7
(rba_oracle.py, unchanged); the box variant is rba_oracle's rotb mode with the reading R_src instead of a simulated one.
Sources:
  ETH3D  the real gyro of S7b (gyro_eth.py: imu.txt, camera-IMU rotation and time offset leave-one-recording-out, bias from the
         twin's own recording outside +-2 s)
  TUM    mocap GT rotation times a phone-gyro error, per axis (deg), frame k (phone_error):
           e_k = b dt_k + n_k + (theta_k / dt_k) d + eps x theta_k + kappa * theta_k
           b ~ N(0, 0.03 deg/s) residual bias (per window); n_k ~ N(0, ND^2 dt_k), ND = 0.01 deg/s/sqrt(Hz) (angle random walk);
           d ~ N(0, 2 ms) camera-IMU sync error (per window); eps ~ N(0, 0.2 deg) misalignment and kappa ~ N(0, 0.5 %) scale
           factor (per recording); dt_k from the TUM timestamps of the source frames (s = 0: the next real frames, as gyro_eth)
Sigma = 1.4826 MAD over all axes of the reading's error rotvec log(R_src R_GT^T) (deg): TUM on ooddev pairs with s > 0, ETH3D on
'dev spans' (same frame offsets as each test twin, frames > 2 s from every test twin frame of the recording).
Subcommands:
  phone   --seq_list L --traj_roots A,B --out phone.json          TUM readings (dev and test lists)
  ethdev  --seq_list L --imu_root D --traj_root D --out ethdev.json   ETH3D dev-span gyro error (sigma_ETH)
  sigma   --phone phone.json --ethdev ethdev.json --out sigma.json
  fit     --corr_dir D --list L --phone phone.json --gyro gyro_eth.json --sigma sigma.json --base_jsonl fit_w0.jsonl --out_jsonl F
  freeze  --fit_jsonl F --out freeze.json                         dev only: tau* by the 23 Oct 01:15 criterion + s = 0 condition
  test    --fit_jsonl F --freeze freeze.json --out test.json      read once"""
import argparse, glob, json, os, sys, time, zlib
import numpy as np
from scipy.spatial.transform import Rotation as Rot, Slerp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# phone-gyro error model (deg, s)
PHONE = dict(bias_dps=0.03, nd_dps_rthz=0.01, sync_s=0.002, misalign_deg=0.2, scale=0.005)
TAUS = [5000, 1e4, 2e4, 5e4, 1e5, 2e5, 5e5, 1e6, 1e7]
LAM_MAX = 0.3


def key_of(sd):
    return sd.rstrip("/").replace("/", "__")[-180:]


def rec_cams(traj_roots, rec):
    for r in traj_roots:
        p = os.path.join(r, rec, "cams.json")
        if os.path.exists(p):
            cj = json.load(open(p))
            return {int(k): v for k, v in cj["frames"].items()}, cj
    raise FileNotFoundError(rec)


def real_frames(m, cams):
    """The real frames whose times the reading spans (gyro_eth convention: s = 0 twins use the next frames of frame 0)."""
    fr = m["src_frames"]
    if m["s"] == 0:
        f0 = fr[0]; nxt = [f0 + k for k in range(1, len(fr))]
        if not all(f in cams for f in nxt):
            nxt = [f0 - k for k in range(1, len(fr))]
        return [f0] + nxt
    return fr


def phone_error(theta_deg, dt, rng_win, rng_rec):
    """Per-frame error rotvec (deg) of the phone model; theta_deg [nf, 3] GT rotvec 0 -> k, dt [nf] seconds (> 0)."""
    eps = rng_rec.normal(0, PHONE["misalign_deg"], 3); kappa = rng_rec.normal(0, PHONE["scale"], 3)
    b = rng_win.normal(0, PHONE["bias_dps"], 3); d = rng_win.normal(0, PHONE["sync_s"])
    out = []
    for th, t in zip(theta_deg, dt):
        t = max(abs(t), 1e-3)
        n = rng_win.normal(0, PHONE["nd_dps_rthz"] * np.sqrt(t), 3)
        mis = np.cross(np.radians(eps), th)                         # eps x theta (small-angle), deg
        out.append(b * t + n + th / t * d + mis + kappa * th)
    return np.array(out)


def cmd_phone(a):
    roots = a.traj_roots.split(",")
    seqs = [l.strip() for l in open(a.seq_list) if l.strip() and "/tum-" in l]
    cache, out = {}, {"model": PHONE, "err_scale": a.err_scale, "twins": {}}
    for sd in seqs:
        m = json.load(open(os.path.join(sd, "meta.json")))
        rec = m["src_scene"]
        if rec not in cache:
            cache[rec] = rec_cams(roots, rec)[0]
        cams = cache[rec]
        real = real_frames(m, cams)
        ts = np.array([cams[f]["timestamp"] for f in real])
        dt = ts[1:] - ts[0]
        Rgt = [np.asarray(c["R_cw"]) for c in m["cams"][1:]]        # meta convention x_k = R x_0 (frame 0 = identity)
        theta = np.degrees([Rot.from_matrix(R).as_rotvec() for R in Rgt])
        pair = key_of(sd.replace("/print/", "/scene/"))
        e = a.err_scale * phone_error(theta, dt, np.random.default_rng(zlib.crc32(pair.encode()) ^ 0x9A0E), np.random.default_rng(zlib.crc32(rec.encode()) ^ 0x9A0E))
        R = [Rot.from_rotvec(np.radians(ek)).as_matrix() @ Rk for ek, Rk in zip(e, Rgt)]
        out["twins"][key_of(sd)] = {"src": rec, "s": m["s"], "cls": m["cls"], "dt": dt.tolist(),
                                    "phone": {"R": [x.tolist() for x in R], "err_meta_rotvec": np.radians(e).tolist()}}
    json.dump(out, open(a.out, "w"))
    print(f"[phone] {len(out['twins'])} TUM twins -> {a.out}", flush=True)


def cmd_ethdev(a):
    """Dev spans of the ETH3D recordings: same offsets as each test twin, every frame > 2 s from every test twin frame."""
    from gyro_eth import load_imu, load_gt, calibrate, calib_intervals, chordal_mean, integ_rot, WIN_S
    seqs = [l.strip() for l in open(a.seq_list) if l.strip() and "/eth-" in l and "/scene/" in l]
    metas = {sd: json.load(open(os.path.join(sd, "meta.json"))) for sd in seqs}
    recs = sorted({m["src_scene"] for m in metas.values()})
    cams, data, cal = {}, {}, {}
    for r in recs:
        cj = json.load(open(os.path.join(a.traj_root, r, "cams.json")))
        cams[r] = {int(k): v for k, v in cj["frames"].items()}
        src = os.path.basename(cj["source"].rstrip("/"))
        imu_t, imu_w = load_imu(os.path.join(a.imu_root, src, "imu.txt"))
        gt_t, gt_R = load_gt(os.path.join(cj["source"], "groundtruth.txt"))
        data[r] = (imu_t, imu_w, gt_t, gt_R)
        off, R, b, res = calibrate(gt_t, gt_R, imu_t, imu_w)
        cal[r] = {"offset_s": float(off), "R_cb": R, "res": res}
    test_ts = {r: [] for r in recs}
    for sd, m in metas.items():
        r = m["src_scene"]
        test_ts[r] += [cams[r][f]["timestamp"] for f in real_frames(m, cams[r])]
    out = {"spans": [], "n_twins": len(metas)}
    for r in recs:
        others = [o for o in recs if o != r and np.isfinite(cal[o]["res"])]
        Rl = chordal_mean(np.array([cal[o]["R_cb"] for o in others])); offl = float(np.median([cal[o]["offset_s"] for o in others]))
        imu_t, imu_w, gt_t, gt_R = data[r]
        cen, dt, vc, vb, ta, tb = calib_intervals(gt_t, gt_R, imu_t, imu_w, offl)
        rate = (vb - vc @ Rl) / dt[:, None]
        Rcb = Rot.from_matrix(Rl)
        T = np.array(sorted(test_ts[r]))
        fids = sorted(cams[r])
        for sd, m in metas.items():
            if m["src_scene"] != r:
                continue
            real = real_frames(m, cams[r]); offs = [f - real[0] for f in real]
            ok = []
            for f0 in fids:
                fr = [f0 + o for o in offs]
                if not all(f in cams[r] for f in fr):
                    continue
                ts = np.array([cams[r][f]["timestamp"] for f in fr])
                if np.min(np.abs(ts[:, None] - T[None]), axis=1).min() > WIN_S and ts.min() + offl > imu_t[0] and ts.max() + offl < imu_t[-1]:
                    ok.append(fr)
            if not ok:
                continue
            fr = ok[np.random.default_rng(zlib.crc32(key_of(sd).encode())).integers(len(ok))]
            ts = [cams[r][f]["timestamp"] for f in fr]
            keep = (tb < min(ts) - WIN_S) | (ta > max(ts) + WIN_S)
            b = np.median(rate[keep], 0) if keep.sum() > 50 else np.median(rate, 0)
            errs = []
            for k in range(1, len(fr)):
                D = integ_rot(imu_t, imu_w, ts[0] + offl, ts[k] + offl, b)
                Rk = (Rcb * D.inv() * Rcb.inv()).as_matrix()
                Rg = np.asarray(cams[r][fr[k]]["R_cw"]) @ np.asarray(cams[r][fr[0]]["R_cw"]).T
                errs.append(Rot.from_matrix(Rk @ Rg.T).as_rotvec().tolist())
            out["spans"].append({"twin": key_of(sd), "rec": r, "s": m["s"], "frames": fr, "n_admissible": len(ok), "err_rotvec": errs,
                                 "rot_gt_deg": [float(np.degrees(np.linalg.norm(Rot.from_matrix(np.asarray(cams[r][fr[k]]["R_cw"]) @ np.asarray(cams[r][fr[0]]["R_cw"]).T).as_rotvec()))) for k in range(1, len(fr))]})
    json.dump(out, open(a.out, "w"))
    print(f"[ethdev] {len(out['spans'])} dev spans of {len(metas)} test scene twins", flush=True)


def robust_sigma_deg(E):
    E = np.degrees(np.asarray(E, float)).ravel()
    return float(1.4826 * np.median(np.abs(E - np.median(E))))


def cmd_sigma(a):
    P = json.load(open(a.phone))["twins"]
    dev = [t["phone"]["err_meta_rotvec"] for k, t in P.items() if "f1_ooddev" in k and t["s"] > 0 and t["cls"] == "scene"]
    E = json.load(open(a.ethdev))["spans"]
    eth = [s["err_rotvec"] for s in E if s["s"] > 0]
    tum_test = [t["phone"]["err_meta_rotvec"] for k, t in P.items() if "f1_ooddev" not in k and t["s"] > 0 and t["cls"] == "scene"]
    out = {"sigma_tum_deg": robust_sigma_deg(dev), "n_tum_dev_pairs": len(dev),
           "sigma_eth_deg": robust_sigma_deg(eth), "n_eth_dev_spans": len(eth),
           "check_tum_test_phone_deg": robust_sigma_deg(tum_test),
           "check_angle_median_deg": {"tum_dev_phone": float(np.median(np.degrees(np.linalg.norm(np.array([e for d in dev for e in d]), axis=1)))),
                                      "eth_dev_spans": float(np.median(np.degrees(np.linalg.norm(np.array([e for d in eth for e in d]), axis=1))))}}
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps(out), flush=True)


# ----------------------------------------------------------------------------------------------------------------------
_CTX = None


def fit_one(f):
    import cv2
    from rba_oracle import load_corr, gt_cams, run_variant, rot_null, Cams
    src, sig, base = _CTX
    sdir, key, f0, c, cam_model, data, rids, pts = load_corr(f)
    nf = len(data)
    rec = {k: v for k, v in base[key].items() if k != "var"}
    rec["var"] = {v: base[key]["var"][v] for v in ("ref", "rot0") if v in base[key]["var"]}
    t0 = time.time()
    gt = gt_cams(json.load(open(os.path.join(sdir, "meta.json"))), nf)
    Rs, sd = src[key]
    rv = np.array([cv2.Rodrigues(np.asarray(Rk))[0].ravel() for Rk in Rs])
    e_box = [rot_null(p0, q, f0, c, np.asarray(Rk), box=3 * sd) for (p0, q), Rk in zip(pts, Rs)]
    rec["var"]["gyro"] = run_variant(Cams("rotb", nf, Rg=[np.asarray(R) for R in Rs], sd=sd), data, rids, nf, e_box,
                                     np.r_[np.zeros(3 * nf), cam_model[:, 3:].ravel()], gt)
    e_known = [rot_null(p0, q, f0, c, np.asarray(Rk)) for (p0, q), Rk in zip(pts, Rs)]
    rec["var"]["gyro_exact"] = run_variant(Cams("rot", nf, rv=rv), data, rids, nf, e_known, cam_model[:, 3:].ravel(), gt)
    rec["sigma_deg"] = float(np.degrees(sd)); rec["runtime_n3_s"] = time.time() - t0
    return rec


def _fit_safe(f):
    try:
        return fit_one(f)
    except Exception as e:
        return {"file": f, "error": repr(e)[:300]}


def cmd_fit(a):
    global _CTX
    from multiprocessing import Pool
    sig = json.load(open(a.sigma))
    src = {}
    for k, t in json.load(open(a.phone))["twins"].items():
        src[k] = (t["phone"]["R"], np.radians(sig["sigma_tum_deg"]))
    for k, t in json.load(open(a.gyro))["twins"].items():
        src[k] = (t["lwo"]["R"], np.radians(sig["sigma_eth_deg"]))
    keys = {key_of(l.strip()) for l in open(a.list) if l.strip()}
    base = {}
    for l in open(a.base_jsonl):
        r = json.loads(l)
        if "key" in r and r["key"] in keys and r["key"] in src:
            base[r["key"]] = r
    _CTX = (src, sig, base)
    done = set()
    if os.path.exists(a.out_jsonl):                                  # resume: keep finished sequences
        for l in open(a.out_jsonl):
            try:
                r = json.loads(l)
                if "key" in r:
                    done.add(r["key"])
            except Exception:
                pass
    files = [os.path.join(a.corr_dir, k + ".npz") for k in sorted(base) if k not in done]
    print(f"[fit] {len(files)} sequences to fit ({len(done)} done; list {len(keys)}), sigma TUM {sig['sigma_tum_deg']:.4f} ETH {sig['sigma_eth_deg']:.4f} deg, {a.workers} workers", flush=True)
    with Pool(a.workers) as pool, open(a.out_jsonl, "a") as fh:
        for i, r in enumerate(pool.imap_unordered(_fit_safe, files, chunksize=1)):
            fh.write(json.dumps(r) + "\n"); fh.flush()
            if i % 200 == 0:
                print(f"  {i}/{len(files)}", flush=True)
    print("[fit] done", flush=True)


# ----------------------------------------------------------------------------------------------------------------------
def load_recs(fit_jsonl, reports):
    from ood_scenes import ood_scene
    rows, rel = {}, {}
    for p in reports.split(","):
        rep = json.load(open(p))
        for k in rep:
            if k.startswith("f1_ood") and k.endswith("_rows") and "_raw" not in k:
                rows[k[3:-5]] = rep[k]; rel[k[3:-5]] = rep[k[:-5] + "_relief"]
    recs, n_err = [], 0
    for path in fit_jsonl.split(","):
        for l in open(path):
            r = json.loads(l)
            if "error" in r:
                n_err += 1; continue
            st = "ooddev" if "/f1_ooddev" in r["seq_dir"] else "ood" + ("tum" if r["item"].startswith("tum-") else "eth")
            key = next((k for k in rows.get(st, {}).get(r["item"], {}) if abs(float(k) - r["s"]) < 1e-9), None)
            if key is None or r["cls"] not in rows[st][r["item"]][key]:
                continue
            r.update(set=st, rec=r["item"].rsplit("_", 1)[0], q=float(rows[st][r["item"]][key][r["cls"]]), rel=float(rel[st][r["item"]][key]))
            r["scene"] = ood_scene(r["rec"])
            recs.append(r)
    return recs, n_err


def sw(r, v, tau):
    x = r["var"].get(v, {})
    return bool(x.get("ok") and x["gate"] and x["lr0"] > tau and x["lr0"] >= x["lrm"] and x["rmax"] == x["rmax"] and x["rmax"] < LAM_MAX)


def scene_drops(R, v, tau):
    drops, n0 = [], 0
    for x in sorted({r["s"] for r in R if r["s"] > 0}):
        m = [r for r in R if r["s"] == x and r["cls"] == "scene" and r["rel"] >= 0.02]
        if m:
            drops.append((np.mean([r["q"] > 0.5 for r in m]) - np.mean([r["q"] > 0.5 and not sw(r, v, tau) for r in m]), len(m), x))
    pooled = sum(d * n for d, n, _ in drops) / max(sum(n for _, n, _ in drops), 1)
    worst = max([d for d, n, _ in drops if n >= 30] or [0.0])
    s0 = sum(sw(r, v, tau) for r in R if r["s"] == 0 and r["cls"] == "scene" and r["rel"] >= 0.02)
    return float(pooled), float(worst), int(s0), {str(x): [float(d), n] for d, n, x in drops}


def cmd_freeze(a):
    recs, n_err = load_recs(a.fit_jsonl, a.reports)
    dev = [r for r in recs if r["set"] == "ooddev"]
    assert not any(r["set"] != "ooddev" for r in recs), "freeze reads dev records only"
    s0_ref = scene_drops(dev, "ref", 5000)[2]
    grid, pick = [], None
    for tau in TAUS:
        pooled, worst, s0, per = scene_drops(dev, "gyro", tau)
        pr = [r for r in dev if r["cls"] == "print" and r["s"] >= 0.04]
        ok = pooled <= 0.02 and worst <= 0.05 and s0 <= s0_ref
        grid.append(dict(tau=tau, pooled=pooled, worst=worst, s0_scene_flat=s0, per_s=per, passes=ok,
                         print_p3d_hi=float(np.mean([r["q"] > 0.5 and not sw(r, "gyro", tau) for r in pr]))))
        if ok and pick is None:
            pick = tau
    out = dict(n_dev=len(dev), n_fit_errors=n_err, s0_scene_flat_ref=s0_ref, grid=grid, tau=pick,
               ref=dict(zip(("pooled", "worst", "s0"), scene_drops(dev, "ref", 5000)[:3])),
               rot0=dict(zip(("pooled", "worst", "s0"), scene_drops(dev, "rot0", 5000)[:3])))
    json.dump(out, open(a.out, "w"), indent=1)
    for g in grid:
        print(f"  tau {g['tau']:>9g}: drop pooled {g['pooled']:.4f} worst {g['worst']:.4f} s0 flat {g['s0_scene_flat']} (ref {s0_ref})  prints s>=0.04 {g['print_p3d_hi']:.3f}  {'PASS' if g['passes'] else ''}")
    print(f"[freeze] tau* = {pick}  (dev n {len(dev)}, fit errors {n_err})", flush=True)


def cmd_test(a):
    from rba_oracle import cluster_mean, cluster_diff
    fz = json.load(open(a.freeze))
    tau = fz["tau"]
    assert tau is not None, "gyro mode rejected on dev: no test read"
    recs, n_err = load_recs(a.fit_jsonl, a.reports)
    out = dict(tau=tau, n_fit_errors=n_err, sets={})
    rules = {"frozen (ref)": ("ref", 5000), "gyro mode": ("gyro", tau), "GT-rotation oracle (rot0)": ("rot0", 5000),
             "gyro reading taken as exact": ("gyro_exact", 5000)}
    for st in ("oodtum", "oodeth"):
        R = [r for r in recs if r["set"] == st]
        if not R:
            continue
        s = np.array([r["s"] for r in R]); pr = np.array([r["cls"] == "print" for r in R])
        sc = np.array([r["cls"] == "scene" and r["rel"] >= 0.02 for r in R])
        b3 = np.array([r["q"] > 0.5 for r in R], float)
        q3 = {nm: np.where(np.array([sw(r, v, t) for r in R]), 0.0, b3) for nm, (v, t) in rules.items()}
        fl = {nm: np.array([sw(r, v, t) for r in R], float) for nm, (v, t) in rules.items()}
        per = {}
        for x in sorted(set(s)):
            mp, ms = (s == x) & pr, (s == x) & sc
            e = {"n_print": int(mp.sum()), "n_scene": int(ms.sum()), "base": {"print": cluster_mean(R, b3, mp), "scene": cluster_mean(R, b3, ms)}}
            for nm in rules:
                e[nm] = {"print_p3d": cluster_mean(R, q3[nm], mp), "scene_p3d": cluster_mean(R, q3[nm], ms),
                         "print_flat": cluster_mean(R, fl[nm], mp), "scene_flat": cluster_mean(R, fl[nm], ms)}
            g = "gyro mode"
            e["gyro - ref"] = {"print": cluster_diff(R, q3[g], q3["frozen (ref)"], mp), "scene": cluster_diff(R, q3[g], q3["frozen (ref)"], ms)}
            e["gyro - rot0"] = {"print": cluster_diff(R, q3[g], q3["GT-rotation oracle (rot0)"], mp), "scene": cluster_diff(R, q3[g], q3["GT-rotation oracle (rot0)"], ms)}
            e["gyro - base"] = {"scene": cluster_diff(R, q3[g], b3, ms)}
            per[str(x)] = e
        allsc = (s == 0) & np.array([r["cls"] == "scene" for r in R])
        per["s=0 all scenes flat (any relief)"] = {nm: cluster_mean(R, fl[nm], allsc) for nm in rules}
        out["sets"][st] = per
        print(f"== {st}")
        for x, e in per.items():
            if not x[0].isdigit():
                print("  ", x, {k: round(v[0], 3) if v[0] is not None else None for k, v in e.items()}); continue
            line = f"  s={x:5s} n {e['n_print']}/{e['n_scene']} base {e['base']['print'][0]:.2f}/{e['base']['scene'][0] if e['base']['scene'][0] is not None else float('nan'):.2f}"
            for nm in rules:
                sp = e[nm]["scene_p3d"][0]
                line += f" | {nm.split(' ')[0]} {e[nm]['print_p3d'][0]:.2f}/{sp if sp is not None else float('nan'):.2f}"
            d = e["gyro - ref"]["print"]
            line += f" | gyro-ref print {d[0]:+.3f} [{d[1]:+.3f},{d[2]:+.3f}]"
            print(line, flush=True)
    json.dump(out, open(a.out, "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("phone"); p.add_argument("--seq_list", required=True); p.add_argument("--traj_roots", required=True); p.add_argument("--out", required=True)
    p.add_argument("--err_scale", type=float, default=1.0, help="multiplies every term (secondary 'phone x2.9', LOG 28 Oct 15:53)")
    p = sp.add_parser("ethdev"); p.add_argument("--seq_list", required=True); p.add_argument("--imu_root", required=True)
    p.add_argument("--traj_root", required=True); p.add_argument("--out", required=True)
    p = sp.add_parser("sigma"); p.add_argument("--phone", required=True); p.add_argument("--ethdev", required=True); p.add_argument("--out", required=True)
    p = sp.add_parser("fit"); p.add_argument("--corr_dir", required=True); p.add_argument("--list", required=True); p.add_argument("--phone", required=True)
    p.add_argument("--gyro", required=True); p.add_argument("--sigma", required=True); p.add_argument("--base_jsonl", required=True)
    p.add_argument("--out_jsonl", required=True); p.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "8")))
    S = "<scratch_root>"
    rep = f"{S}/outputs/harness/base_dev/report_v3_vggt.json,{S}/outputs/harness/base/report_v3_vggt.json"
    p = sp.add_parser("freeze"); p.add_argument("--fit_jsonl", required=True); p.add_argument("--out", required=True); p.add_argument("--reports", default=rep)
    p = sp.add_parser("test"); p.add_argument("--fit_jsonl", required=True); p.add_argument("--freeze", required=True); p.add_argument("--out", required=True)
    p.add_argument("--reports", default=rep)
    a = ap.parse_args()
    {"phone": cmd_phone, "ethdev": cmd_ethdev, "sigma": cmd_sigma, "fit": cmd_fit, "freeze": cmd_freeze, "test": cmd_test}[a.cmd](a)


if __name__ == "__main__":
    main()
