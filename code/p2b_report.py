"""P2b: markdown tables from p2b_eval.py outputs (detect_<model>.json, pose.json, recon_<model>.json in --dir)."""
import argparse, json, os

PIX = ["random", "conf", "var", "dpdis", "mvcons", "raft_px", "raft_ld", "raft_perp"]
GRID = ["conf", "var", "raft_px", "raft_ld", "trk_px", "trk_ld", "trk_perp", "att_px", "att_ld"]
PAIR = ["conf", "var", "pix_var", "pix_mv", "pix_dp", "pix_raft", "raft_samp", "trk_samp", "att_samp"]
SRC = [("base", "none"), ("vgs", "l2"), ("vgs", "cauchy"), ("raft", "l2"), ("raft", "cauchy"), ("trk", "l2"),
       ("trk", "cauchy"), ("att", "l2"), ("att", "cauchy")]


def f(x, nd=3):
    return "–" if x is None or x != x else f"{x:.{nd}f}"


def detect_tables(d, model):
    out = []
    for lvl, sigs in (("pixel", PIX), ("grid", GRID)):
        rows = d.get(lvl, {})
        if not rows:
            continue
        sigs = [s for s in sigs if any(f"{s}:auroc10" in o for o in rows.values())]
        out.append(f"\n**{model}, {lvl} level: AUROC (bad = AbsRel > 0.1) / AUSE**\n")
        out.append("| set | frames | AbsRel | " + " | ".join(sigs) + " |")
        out.append("|---|---|---|" + "---|" * len(sigs))
        for k, o in sorted(rows.items()):
            cells = [f"{f(o.get(s + ':auroc10'))} / {f(o.get(s + ':ause'), 4)}" for s in sigs]
            out.append(f"| {k} | {o['n_frames']} | {f(o['absrel'], 4)} | " + " | ".join(cells) + " |")
    rows = d.get("pair", {})
    if rows:
        sigs = [s for s in PAIR if any(f"{s}:auroc15" in o for o in rows.values())]
        out.append(f"\n**{model}, pair level: AUROC for pose failure (max(rot, tdir) > 15° / > 5°)**\n")
        out.append("| set | pairs | fail>15 | fail>5 | " + " | ".join(sigs) + " |")
        out.append("|---|---|---|---|" + "---|" * len(sigs))
        for k, o in sorted(rows.items()):
            cells = [f"{f(o.get(s + ':auroc15'))} / {f(o.get(s + ':auroc5'))}" for s in sigs]
            out.append(f"| {k} | {o['n_pairs']} | {f(o['fail15'])} | {f(o['fail5'])} | " + " | ".join(cells) + " |")
    return out


def pose_tables(p):
    out = ["\n**Pose after BA from each track source: AUC@30 / AUC@5 (failed BA builds keep the model cameras)**\n"]
    sets = sorted({k.split("|")[0] for k in p}); models = sorted({k.split("|")[1] for k in p})
    out.append("| set | model | " + " | ".join(f"{s}:{l}" if s != "base" else "base" for s, l in SRC) + " |")
    out.append("|---|---|" + "---|" * len(SRC))
    for st in sets:
        for m in models:
            cells = []
            for s, l in SRC:
                o = p.get(f"{st}|{m}|{s}|{l}")
                cells.append("–" if o is None else f"{o['auc30']:.1f} / {o['auc5']:.1f}" + (f" ({o['n_fail']}f)" if o["n_fail"] else ""))
            out.append(f"| {st} | {m} | " + " | ".join(cells) + " |")
    bins = sorted({b for o in p.values() for b in o if b.startswith("par")}, key=lambda b: float(b[3:].split("-")[0]))
    if bins:
        out.append("\n**By GT pair parallax (deg): AUC@30 / AUC@5, (pairs)**\n")
        out.append("| set | model | source | " + " | ".join(bins) + " |")
        out.append("|---|---|---|" + "---|" * len(bins))
        for k, o in sorted(p.items()):
            st, m, s, l = k.split("|")
            if (s, l) not in (("base", "none"), ("vgs", "l2"), ("raft", "l2"), ("trk", "l2"), ("att", "l2")) or bins[0] not in o:
                continue
            out.append(f"| {st} | {m} | {s} | " + " | ".join(
                f"{o[b]['auc30']:.1f} / {o[b]['auc5']:.1f} ({o[b]['n']})" if b in o else "–" for b in bins) + " |")
    return out


def recon_tables(r, model):
    out = [f"\n**{model}, recon: Acc / Comp (m, mean; Umeyama on kept pixels)**\n",
           "| set | src | signal | keep | Acc | Comp |", "|---|---|---|---|---|---|"]
    for k, o in sorted(r.items()):
        st, src, sig, keep = k.split("|")
        if "acc" in o:
            out.append(f"| {st} | {src} | {sig} | {keep} | {f(o['acc'][0], 4)} | {f(o['comp'][0], 4)} |")
        elif "absrel" in o:
            out.append(f"| {st} | depth | {sig} | 1.0 | AbsRel {f(o['absrel'][0], 4)} | |")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    lines = []
    for m in ("vggt", "pi3"):
        p = os.path.join(a.dir, f"detect_{m}.json")
        if os.path.exists(p):
            lines += detect_tables(json.load(open(p)), m)
    p = os.path.join(a.dir, "pose.json")
    if os.path.exists(p):
        lines += pose_tables(json.load(open(p)))
    for m in ("vggt", "pi3"):
        p = os.path.join(a.dir, f"recon_{m}.json")
        if os.path.exists(p):
            lines += recon_tables(json.load(open(p)), m)
    open(a.out, "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
