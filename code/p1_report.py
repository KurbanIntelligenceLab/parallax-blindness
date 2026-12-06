"""P1: tables from p1_solve.py JSON outputs. Per model and variant: depth AbsRel / delta (per-frame median, all frames),
window AbsRel (one scale), grid AbsRel, camera rotation / translation-direction error; by camera-shift level s; and
the paired change vs 'base' with a cluster bootstrap over source recordings (95% CI).
Usage: p1_report.py J1 [J2 ...] [--by_s] [--variants a,b]   (each J: rows of one model; model name from the file name)
"""
import argparse, json, os, re
import numpy as np


def stats(rows, v):
    fr = np.array([np.mean([f[0] for f in r["res"][v]["frame"]]) if r["res"][v].get("frame") else np.nan for r in rows])
    f0 = np.array([r["res"][v]["frame"][0][0] if r["res"][v].get("frame") else np.nan for r in rows])
    dl = np.array([np.mean([f[1] for f in r["res"][v]["frame"]]) if r["res"][v].get("frame") else np.nan for r in rows])
    gr = np.array([np.mean([f[0] for f in r["res"][v]["grid"]]) for r in rows])
    sq = np.array([r["res"][v].get("seq_absrel", np.nan) for r in rows])
    ce = [np.array(r["res"][v]["cam"], dtype=float) for r in rows]
    rot = np.array([np.nanmean(c[:, 0]) for c in ce]); td = np.array([np.nanmean(c[:, 1]) for c in ce])
    return {"absrel": fr, "absrel_f0": f0, "delta": dl, "grid": gr, "seq": sq, "rot": rot, "tdir": td}


def boot_diff(x, y, cl, B=1000, seed=0):
    d = x - y; ok = np.isfinite(d); d, cl = d[ok], cl[ok]
    u = np.unique(cl)
    if len(u) < 2:
        return np.nan, np.nan, np.nan
    idx = {c: np.flatnonzero(cl == c) for c in u}
    rng = np.random.default_rng(seed); bs = []
    for _ in range(B):
        pick = rng.choice(u, len(u)); ii = np.concatenate([idx[c] for c in pick]); bs.append(d[ii].mean())
    return float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def env_of(src):
    # recordings of one environment share a cluster (OOD_real_v2 warning): strip trailing digits
    return re.sub(r"\d+$", "", src)


def table(rows, variants, title):
    cl = np.array([env_of(r["src"]) for r in rows])
    S = {v: stats(rows, v) for v in variants}
    print(f"\n### {title} (n={len(rows)}, clusters={len(set(cl))})")
    print("| variant | AbsRel | AbsRel f0 | d<1.25 | win AbsRel | grid AbsRel | rot deg | tdir deg | dAbsRel vs base [CI] | dtdir vs base [CI] |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for v in variants:
        s = S[v]
        da = boot_diff(s["absrel"], S["base"]["absrel"], cl) if v != "base" else (0, 0, 0)
        dt = boot_diff(s["tdir"], S["base"]["tdir"], cl) if v != "base" else (0, 0, 0)
        print(f"| {v} | {np.nanmean(s['absrel']):.4f} | {np.nanmean(s['absrel_f0']):.4f} | {np.nanmean(s['delta']):.3f} | "
              f"{np.nanmean(s['seq']):.4f} | {np.nanmean(s['grid']):.4f} | {np.nanmean(s['rot']):.3f} | {np.nanmean(s['tdir']):.2f} | "
              f"{da[0]:+.4f} [{da[1]:+.4f}, {da[2]:+.4f}] | {dt[0]:+.2f} [{dt[1]:+.2f}, {dt[2]:+.2f}] |")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+"); ap.add_argument("--by_s", action="store_true")
    ap.add_argument("--variants", default=None); ap.add_argument("--smin", type=float, default=0)
    a = ap.parse_args()
    for f in a.files:
        rows = [r for r in json.load(open(f)) if r["s"] >= a.smin]
        if not rows:
            continue
        vs = a.variants.split(",") if a.variants else list(rows[0]["res"].keys())
        vs = [v for v in vs if v in rows[0]["res"]]
        table(rows, vs, os.path.basename(f))
        if a.by_s:
            for s in sorted(set(r["s"] for r in rows)):
                table([r for r in rows if r["s"] == s], vs, f"{os.path.basename(f)} s={s}")


if __name__ == "__main__":
    main()
