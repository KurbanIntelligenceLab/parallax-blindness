"""E4 tables: A7 trained-VGGT probe vs the controls (random-init VGGT seeds, non-learned baseline probes), by s and by
layer. Reads the fit JSONs (A7 probe_fit.py, E4 e4_fit.py) and writes one Markdown file with the tables + a JSON.

  python e4_tables.py --a7 fit_vggt.json --rand e4/fit_vggt_rand0.json e4/fit_vggt_rand1.json \
      --base e4/fit_baselines.json [--pi3 fit_pi3.json] --out_md e4/E4_tables.md
"""
import argparse, json, os

LEVELS = ["0.0", "0.01", "0.02", "0.04", "0.08", "0.16", "0.32"]


def fmt(v, ci=True):
    if v is None:
        return "–"
    return f"{v['auroc']:.2f} [{v['ci'][0]:.2f}, {v['ci'][1]:.2f}]" if ci else f"{v['auroc']:.2f}"


def get(fit, lv, feat, blk):
    try:
        return fit["levels"][lv]["probe"][feat][blk]
    except KeyError:
        return None


def peak(fit, lv, feat):
    try:
        d = fit["levels"][lv]["probe"][feat]
    except KeyError:
        return None
    b = max(d, key=lambda k: d[k]["auroc"])
    return {**d[b], "block": b}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a7", required=True); ap.add_argument("--rand", nargs="*", default=[]); ap.add_argument("--base", default=None)
    ap.add_argument("--pi3", default=None); ap.add_argument("--out_md", required=True)
    ap.add_argument("--layer_levels", default="0.0,0.01,0.04,0.32")
    ap.add_argument("--label", default="VGGT", help="model name in the headers (VGGT or π³)")
    a = ap.parse_args()
    A = json.load(open(a.a7)); Rs = [(os.path.basename(p).replace("fit_vggt_", "").replace("fit_pi3_", "").replace(".json", ""), json.load(open(p))) for p in a.rand]
    LB = A["blocks"][-1]                                                       # last block: global23 (VGGT), global17 (pi3)
    B = json.load(open(a.base)) if a.base else None
    P3 = json.load(open(a.pi3)) if a.pi3 else None
    L = []
    L.append(f"## Table 1. AUROC by s (print vs scene), f0_patch at the last block ({LB}) and at the best block\n")
    hdr = ["s", f"{a.label} trained, last", "trained, best"] + sum([[f"{n}, last", f"{n}, best"] for n, _ in Rs], [])
    if B:
        hdr += ["cls_sift probe", "pix_diff probe", "pix_rf probe", "off_plane alone"]
    hdr += [f"{a.label} conf", f"{a.label} flatness"]
    L.append("| " + " | ".join(hdr) + " |"); L.append("|" + "---|" * len(hdr))
    summ = {}
    for lv in LEVELS:
        if lv not in A["levels"]:
            continue
        pk = peak(A, lv, "f0_patch")
        row = [lv, fmt(get(A, lv, "f0_patch", LB)), f"{pk['auroc']:.2f} ({pk['block']})"]
        summ[lv] = {"trained_last": get(A, lv, "f0_patch", LB), "trained_best": pk}
        for n, R in Rs:
            rp = peak(R, lv, "f0_patch")
            row += [fmt(get(R, lv, "f0_patch", LB)), f"{rp['auroc']:.2f} ({rp['block']})" if rp else "–"]
            summ[lv][f"{n}_last"], summ[lv][f"{n}_best"] = get(R, lv, "f0_patch", LB), rp
        if B:
            bl = B["levels"].get(lv, {})
            for k in ("cls_sift", "pix_diff", "pix_rf"):
                row.append(fmt(bl.get("probe", {}).get(k)))
            row.append(fmt(bl.get("ref", {}).get("off_plane_k3")))
            summ[lv]["base"] = bl
        ref = A["levels"][lv]["ref"]
        row += [f"{ref['conf_auroc']:.2f}", f"{ref['flat_auroc']:.2f}"]
        L.append("| " + " | ".join(row) + " |")
    for lv in a.layer_levels.split(","):
        if lv not in A["levels"]:
            continue
        L.append(f"\n## Table 2 (s = {lv}). AUROC by layer: f0_patch (frame 0, shared by the twins) and oth_patch (frames 1-3)\n")
        hdr = ["block", "trained f0", "trained oth"] + sum([[f"{n} f0", f"{n} oth"] for n, _ in Rs], [])
        if P3:
            hdr += ["π³ trained f0"]
        L.append("| " + " | ".join(hdr) + " |"); L.append("|" + "---|" * len(hdr))
        for blk in A["blocks"]:
            row = [blk, fmt(get(A, lv, "f0_patch", blk), False), fmt(get(A, lv, "oth_patch", blk), False)]
            for n, R in Rs:
                row += [fmt(get(R, lv, "f0_patch", blk), False), fmt(get(R, lv, "oth_patch", blk), False)]
            if P3:
                row.append(fmt(get(P3, lv, "f0_patch", blk), False))
            L.append("| " + " | ".join(row) + " |")
    open(a.out_md, "w").write("\n".join(L) + "\n")
    json.dump(summ, open(a.out_md.replace(".md", ".json"), "w"), indent=1)
    print("\n".join(L))


if __name__ == "__main__":
    main()
