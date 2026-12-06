"""Second pixel-noise level (T5b): regenerate pilot stimulus sets with the pilot generators where
only the pixel noise sigma changes (clean renders, cameras, seeds, levels and noise seeds unchanged).

  f1: gen_f1_set.py loop (same frame pick rng(0), levels, seed + 17), make_sequence(noise=sigma).
      The noise field is N(0, 1) * sigma from the same seed, so the 8/255 field is the 2/255 field x 4.
  f2: gen_f2_set.py loop, dots mode only, rot 6 deg, seed 1000 s + 7 (dot jitter 1 px as the pilot).
      The pilot F2 has NO pixel noise (only dot-position jitter); here i.i.d. per-channel pixel noise
      N(0, sigma) is added to the [0, 1] image before 8-bit rounding, noise seed shared by the two
      classes (seed + 4242). sigma = 0 reproduces the pilot PNGs.
  f3: stim_f3_face.py __main__ loop (pilot face, rng(0) lights, seed + 31) with make_face_sequence(noise=sigma).

--test: (1) sigma_ref reproduces the existing reference set byte for byte on a subset; (2) at the new
sigma the clean renders are identical to the reference sigma's and the noise residual has the
requested sigma and correlation 1 with the reference residual (same draws, scaled).
"""
import argparse, glob, json, os
import numpy as np
import cv2


def read_png(p):
    return cv2.cvtColor(cv2.imread(p, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def write_frames(d, frames):
    os.makedirs(d, exist_ok=True)
    for k, im in enumerate(frames):
        cv2.imwrite(os.path.join(d, f"{k:02d}.png"), cv2.cvtColor(im, cv2.COLOR_RGB2BGR))


def noise_stats(frames, clean, sigma):
    """Residual (uint8 / 255 - clean) on pixels not clipped at 0 or 255."""
    r, keep = [], []
    for fr, c in zip(frames, clean):
        x = fr.astype(np.float64) / 255 - c
        ok = (fr > 0) & (fr < 255)
        r.append(x[ok])
    r = np.concatenate(r)
    return {"resid_std": float(r.std()), "target": sigma, "ratio": float(r.std() / sigma) if sigma > 0 else None}


# ----------------------------------------------------------------------------- F1

def f1_items(frames_dir, n_scenes, seeds, levels):
    frames = sorted(glob.glob(os.path.join(frames_dir, "*.npz")))
    rng = np.random.default_rng(0)
    pick = [frames[i] for i in rng.choice(len(frames), min(n_scenes, len(frames)), replace=False)]
    return [(fp, s, seed) for fp in pick for s in levels for seed in range(seeds)]


def f1_one(r, fp, s, seed, noise):
    from gen_f1_set import load_frame
    from stim_f1_print import make_sequence
    rgb, z, K0 = load_frame(fp)
    out, meta = make_sequence(r, rgb, z, K0, s=s, seed=seed + 17, noise=noise)
    ok = np.all(np.isfinite(np.array([c["t_cw"] for c in meta["cams"]])))
    for c_ in ["scene", "print"]:
        sd0 = float(np.std(out[c_][2][0]))
        ok = ok and sd0 > 1e-3 and min(float(np.std(f_)) for f_ in out[c_][2]) > 0.5 * sd0
    return out, meta, bool(ok)


def f1_generate(r, a, levels):
    from stim_f1_print import save_sequence
    lst, io = [], {}
    for fp, s, seed in f1_items(a.frames, a.n_scenes, a.seeds, levels):
        tag = f"s{s:.4f}/{os.path.basename(fp)[:-4]}_r{seed}"
        out, meta, ok = f1_one(r, fp, s, seed, a.noise)
        if not ok:
            print("SKIP", tag, flush=True); continue
        save_sequence(out, meta, a.out, tag)
        lst += [os.path.join(a.out, c, tag) for c in ["scene", "print"]]
        io.setdefault(f"{s:.4f}", []).append(meta["dprime_ske"])
    open(os.path.join(a.out, "list_f1.txt"), "w").write("\n".join(lst) + "\n")
    json.dump({k: {"dprime_ske_mean": float(np.mean(v)), "dprime_ske_median": float(np.median(v)), "n": len(v)}
               for k, v in io.items()}, open(os.path.join(a.out, "ideal_observer_f1.json"), "w"), indent=1)


def f1_test(r, a, levels):
    items = f1_items(a.frames, a.n_scenes, a.seeds, levels)
    sub = [it for it in items if it[1] in (0.0, 0.08, 0.64)][:9]
    res = []
    for fp, s, seed in sub:
        tag = f"s{s:.4f}/{os.path.basename(fp)[:-4]}_r{seed}"
        o_ref, m_ref, _ = f1_one(r, fp, s, seed, a.noise_ref)
        o_new, m_new, _ = f1_one(r, fp, s, seed, a.noise)
        row = {"tag": tag}
        for c in ["scene", "print"]:
            ref_png = [read_png(p) for p in sorted(glob.glob(os.path.join(a.ref, c, tag, "[0-9][0-9].png")))]
            row[f"{c}_ref_png_max_absdiff"] = int(max(np.abs(x.astype(int) - y.astype(int)).max() for x, y in zip(ref_png, o_ref[c][0]))) if ref_png else None
            row[f"{c}_clean_identical"] = bool(all(np.array_equal(x, y) for x, y in zip(o_ref[c][2], o_new[c][2])))
            row[f"{c}_depth_identical"] = bool(all(np.array_equal(x, y) for x, y in zip(o_ref[c][1], o_new[c][1])))
            row[f"{c}_noise_new"] = noise_stats(o_new[c][0], o_new[c][2], a.noise)
            row[f"{c}_noise_ref"] = noise_stats(o_ref[c][0], o_ref[c][2], a.noise_ref)
            rn = np.concatenate([(f.astype(float) / 255 - cl).ravel() for f, cl in zip(o_new[c][0], o_new[c][2])])
            rr = np.concatenate([(f.astype(float) / 255 - cl).ravel() for f, cl in zip(o_ref[c][0], o_ref[c][2])])
            row[f"{c}_resid_corr_new_vs_ref"] = float(np.corrcoef(rn, rr)[0, 1])
        diff_meta = sorted(k for k in m_ref if m_ref[k] != m_new[k])
        row["meta_keys_that_differ"] = diff_meta
        res.append(row)
        print(json.dumps(row, default=float)[:400], flush=True)
    sheet = np.concatenate([np.concatenate([o_ref["print"][0][1], o_new["print"][0][1]], 1)], 0)
    cv2.imwrite(os.path.join(a.out, "f1_noise_ref_vs_new.png"), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))
    return res


# ----------------------------------------------------------------------------- F2

FOVS = [1, 2, 4, 8, 15, 30, 60]


def f2_one(fov, cls, s, noise):
    from stim_f2_dots import generate
    fr, meta = generate(fov, 6.0, cls, 100, 4, jitter=1.0, mode="dots", seed=1000 * s + 7)
    nrng = np.random.default_rng(1000 * s + 7 + 4242)
    clean = [np.repeat(f_[..., None], 3, 2) for f_ in fr]                 # float32, as the pilot's save()
    out = [np.clip(((c + nrng.normal(0, noise, c.shape).astype(np.float32)) * 255).round(), 0, 255).astype(np.uint8) for c in clean]
    meta["pixel_noise"] = noise
    return out, clean, meta


def f2_generate(a):
    lst = []
    for fov in FOVS:
        for cls in ["dome", "bowl"]:
            for s in range(a.seeds):
                d = os.path.join(a.out, f"fov{fov:02d}_rot06_dots_{cls}", f"s{s:03d}")
                fr, _, meta = f2_one(fov, cls, s, a.noise)
                write_frames(d, fr)
                json.dump(meta, open(os.path.join(d, "meta.json"), "w"))
                lst.append(d)
    open(os.path.join(a.out, "list_f2.txt"), "w").write("\n".join(lst) + "\n")


def f2_test(a):
    res = []
    for fov in [1, 15, 60]:
        for cls in ["dome", "bowl"]:
            for s in [0, 7]:
                cell = f"fov{fov:02d}_rot06_dots_{cls}"
                ref = [read_png(p) for p in sorted(glob.glob(os.path.join(a.ref, cell, f"s{s:03d}", "[0-9][0-9].png")))]
                o0, c0, m0 = f2_one(fov, cls, s, 0.0)
                o2, c2, m2 = f2_one(fov, cls, s, a.noise_ref)
                o8, c8, m8 = f2_one(fov, cls, s, a.noise)
                m_ref = json.load(open(os.path.join(a.ref, cell, f"s{s:03d}", "meta.json")))
                row = {"cell": cell, "seed": s,
                       "sigma0_vs_pilot_png_max_absdiff": int(max(np.abs(x.astype(int) - y.astype(int)).max() for x, y in zip(ref, o0))),
                       "meta_equal_pilot_except_pixel_noise": {k: v for k, v in m8.items() if k != "pixel_noise"} == m_ref,
                       "clean_identical": bool(all(np.array_equal(x, y) for x, y in zip(c0, c8))),
                       "noise_ref": noise_stats(o2, c2, a.noise_ref), "noise_new": noise_stats(o8, c8, a.noise)}
                res.append(row)
                print(json.dumps(row, default=float), flush=True)
    sheet = np.concatenate([o0[0], o2[0], o8[0]], 1)
    cv2.imwrite(os.path.join(a.out, "f2_noise_0_2_8.png"), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))
    return res


# ----------------------------------------------------------------------------- F3

def f3_loop(levels, seeds):
    rng = np.random.default_rng(0)
    for s in levels:
        for seed in range(seeds):
            el = rng.uniform(np.radians(20), np.radians(60)); az = rng.uniform(-np.pi / 3, np.pi / 3)
            yield s, seed, [np.sin(az) * np.cos(el), np.sin(el), np.cos(az) * np.cos(el)]


def f3_generate(r, a, levels):
    from stim_f3_face import load_mesh, prepare_face, make_face_sequence
    v0, f0 = load_mesh(a.mesh); v, f, _ = prepare_face(v0, f0)
    lst, io = [], {}
    for s, seed, L in f3_loop(levels, a.seeds):
        clean = {}
        for cls in ["convex", "hollow"]:
            fr, dp, cl, meta = make_face_sequence(r, v, f, s, cls, L, seed=seed + 31, texture_only=a.texture_only, noise=a.noise)
            d = os.path.join(a.out, f"s{s:.4f}", cls, f"r{seed:03d}")
            write_frames(d, fr)
            np.savez_compressed(os.path.join(d, "gt_depth.npz"), depth=np.stack(dp))
            json.dump(meta, open(os.path.join(d, "meta.json"), "w"))
            lst.append(d); clean[cls] = cl
        io.setdefault(f"{s:.4f}", []).append(float(np.sqrt(sum(((x - y) ** 2).sum() for x, y in zip(clean["convex"], clean["hollow"]))) / a.noise))
    open(os.path.join(a.out, "list_f3.txt"), "w").write("\n".join(lst) + "\n")
    json.dump({k: {"dprime_ske_mean": float(np.mean(x)), "n": len(x)} for k, x in io.items()},
              open(os.path.join(a.out, "ideal_observer_f3.json"), "w"), indent=1)


def f3_test(r, a, levels):
    from stim_f3_face import load_mesh, prepare_face, make_face_sequence
    v0, f0 = load_mesh(a.mesh); v, f, _ = prepare_face(v0, f0)
    res = []
    for s, seed, L in f3_loop(levels, a.seeds):
        if seed not in (0, 13) or s not in (0.0, 0.01, 0.16):
            continue
        for cls in ["convex", "hollow"]:
            o_ref = make_face_sequence(r, v, f, s, cls, L, seed=seed + 31, texture_only=a.texture_only, noise=a.noise_ref)
            o_new = make_face_sequence(r, v, f, s, cls, L, seed=seed + 31, texture_only=a.texture_only, noise=a.noise)
            ref = [read_png(p) for p in sorted(glob.glob(os.path.join(a.ref, f"s{s:.4f}", cls, f"r{seed:03d}", "[0-9][0-9].png")))]
            row = {"s": s, "seed": seed, "cls": cls,
                   "ref_png_max_absdiff": int(max(np.abs(x.astype(int) - y.astype(int)).max() for x, y in zip(ref, o_ref[0]))),
                   "clean_identical": bool(all(np.array_equal(x, y) for x, y in zip(o_ref[2], o_new[2]))),
                   "depth_identical": bool(all(np.array_equal(x, y) for x, y in zip(o_ref[1], o_new[1]))),
                   "meta_keys_that_differ": sorted(k for k in o_ref[3] if o_ref[3][k] != o_new[3][k]),
                   "noise_ref": noise_stats(o_ref[0], o_ref[2], a.noise_ref), "noise_new": noise_stats(o_new[0], o_new[2], a.noise)}
            res.append(row)
            print(json.dumps(row, default=float), flush=True)
    sheet = np.concatenate([np.concatenate(o_ref[0], 1), np.concatenate(o_new[0], 1)], 0)
    cv2.imwrite(os.path.join(a.out, "f3_noise_ref_vs_new.png"), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", required=True, choices=["f1", "f2", "f3"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--noise", type=float, default=8 / 255)
    ap.add_argument("--noise_ref", type=float, default=2 / 255, help="reference sigma of --ref (unit test)")
    ap.add_argument("--ref", default=None, help="existing pilot set to compare against (unit test)")
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--frames", help="F1 source frames (npz)")
    ap.add_argument("--n_scenes", type=int, default=1000)
    ap.add_argument("--mesh", help="F3 face mesh")
    ap.add_argument("--texture_only", action="store_true")
    ap.add_argument("--seeds", type=int, default=None, help="default: f1 1, f2 30, f3 25 (the pilot values)")
    ap.add_argument("--levels", default=None)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    a.seeds = a.seeds or {"f1": 1, "f2": 30, "f3": 25}[a.family]
    levels = [float(x) for x in (a.levels or {"f1": "0,0.01,0.02,0.04,0.08,0.16,0.32,0.64", "f2": "0", "f3": "0,0.005,0.01,0.02,0.04,0.08,0.16"}[a.family]).split(",")]
    r = None
    if a.family in ("f1", "f3"):
        from stim_f1_print import Renderer
        r = Renderer()
    if a.test:
        res = {"f1": lambda: f1_test(r, a, levels), "f2": lambda: f2_test(a), "f3": lambda: f3_test(r, a, levels)}[a.family]()
        json.dump(res, open(os.path.join(a.out, f"unit_tests_{a.family}.json"), "w"), indent=1, default=float)
    else:
        {"f1": lambda: f1_generate(r, a, levels), "f2": lambda: f2_generate(a), "f3": lambda: f3_generate(r, a, levels)}[a.family]()
        json.dump({"family": a.family, "noise": a.noise, "seeds": a.seeds, "levels": levels, "frames": a.frames, "mesh": a.mesh,
                   "texture_only": a.texture_only}, open(os.path.join(a.out, "noise_set.json"), "w"), indent=1)
