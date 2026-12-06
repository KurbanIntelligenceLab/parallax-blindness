"""E1c: PlanarTrack (Liu et al., ICCV 2023) real phone videos of planar targets -> 4-frame windows for the frozen RBA-select rule.

Same protocol as E1b (pilot/src/e1b_pot210.py, imported, not edited): one fixed square crop per window = the largest axis-aligned
square inside the intersection of the 4 GT quads eroded by 16 px (side >= 360 px), resized to 518 with INTER_AREA; frames f0, f0+k,
f0+2k, f0+3k (k even <= 40); s = |t| / median plane depth over the crop from the GT homography frame 0 -> 3 decomposed with an
assumed K; <= 3 windows per (sequence, s bin), disjoint in time, seeded order. The planned "quad >= 70 % of the frame" filter kept
0 of 1,000 sequences (30 Oct), so the crop makes the input frame-filling by construction, as in E1b.
Data: 1,000 sequences (1280x720 or 720x1280, every frame annotated: Seq_XXXXX.txt 4 corners per line, line i = frame i+1;
_flag.txt 0 visible / 1 not), annotation.zip from the README; frames fetched by e1c_fetch.py. No class labels exist in the release:
classes and content are labelled by eye (labels file, made before any model run). Untrusted data: `python -I`, paths as arguments.

  python -I e1c_planartrack.py scan    --ann DIR --frames DIR --out scan.json        per sequence: size, longest run of frames with a 360 px square
  python -I e1c_planartrack.py focal   --ann DIR --scan scan.json --out focal.json   focal per sequence from the GT rectangles (vanishing points)
  python -I e1c_planartrack.py select  --ann DIR --scan scan.json --focal focal.json --out DIR [--min_run 30]   windows.json
  python -I e1c_planartrack.py names   --sel DIR --out names.txt                     zip member names of the window frames (for e1c_fetch.py get)
  python -I e1c_planartrack.py extract --frames DIR --sel DIR --remote_root DIR      crops -> sq/<win>/00..03.png, meta.json, lists/sq.txt, qc/
  python -I e1c_planartrack.py sheet   --frames DIR --sel DIR --out DIR              contact sheets for the labelling (window frames 0 and 3)
"""
import argparse, json, os, sys, zlib
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e1b_pot210 as B                         # K_of, target_mask, target_box, s_estimate, focal_from_quad read B.W / B.H

BINS, KMAX, CAP_CLIP_BIN, SEED, MIN_SIDE = B.BINS, B.KMAX, B.CAP_CLIP_BIN, B.SEED, 360.0
ATTR = ["OCC", "MB", "ROT", "SV", "PD", "OV", "LR", "BC"]   # challenging_factor order (RunEvaluation.m att_fig_name)
ZIPROOT = "PlanarTrack-Data/sequences"


def set_size(W, H):
    """e1b_pot210 works on module-level W, H (POT-210 is 1280x720); PlanarTrack has both orientations."""
    B.W, B.H = int(W), int(H)


def load_seq(ann, s):
    P = np.loadtxt(os.path.join(ann, f"{s}.txt")).reshape(-1, 4, 2)
    fl = np.loadtxt(os.path.join(ann, f"{s}_flag.txt")).astype(int).reshape(-1)
    att = np.loadtxt(os.path.join(ann, "challenging_factor", f"{s}_challenging_factor.txt"), delimiter=",").astype(int).reshape(-1)
    assert len(P) == len(fl), s
    return P, fl, att


def frame_size(frames, s):
    import cv2
    im = cv2.imread(os.path.join(frames, ZIPROOT, s, "00001.jpg"))
    return im.shape[1], im.shape[0]


def runs(ok):
    """[(start, end_inclusive)] of consecutive True."""
    out, st = [], None
    for i, g in enumerate(list(ok) + [False]):
        if g and st is None:
            st = i
        elif not g and st is not None:
            out.append((st, i - 1)); st = None
    return out


def cmd_scan(a):
    seqs = sorted(f[:-4] for f in os.listdir(a.ann) if f.startswith("Seq_") and f.endswith(".txt") and "_" not in f[4:-4])
    out = {}
    for s in seqs:
        W, H = frame_size(a.frames, s); set_size(W, H)
        P, fl, att = load_seq(a.ann, s)
        side = np.array([B.target_box([B.target_mask(P[i])])[2] if fl[i] == 0 else 0.0 for i in range(len(P))])
        rr = runs(side >= MIN_SIDE)
        best = max([e - b + 1 for b, e in rr], default=0)
        out[s] = dict(W=W, H=H, n=len(P), run=best, runs=[[b, e] for b, e in rr if e - b + 1 >= 10],
                      max_side=float(side.max()), attr=dict(zip(ATTR, att.tolist())))
    json.dump(out, open(a.out, "w"))
    b = np.array([v["run"] for v in out.values()])
    print(f"[scan] {len(out)} sequences; longest run with a {MIN_SIDE:.0f} px target square >= 30 frames: {(b >= 30).sum()}, >= 60: {(b >= 60).sum()}")


def cmd_focal(a):
    """Per sequence: median focal of the vanishing-point estimates over visible frames (E1b method); sequences with < 30 estimates
    get the median of the other sequences' medians, in units of the long side (landscape and portrait pooled)."""
    scan = json.load(open(a.scan))
    per, rel = {}, []
    for s, v in scan.items():
        if v["run"] < a.min_run:
            continue
        set_size(v["W"], v["H"])
        P, fl, _ = load_seq(a.ann, s)
        fs = [B.focal_from_quad(P[i]) for i in range(len(P)) if fl[i] == 0]
        fs = [f for f in fs if np.isfinite(f)]
        per[s] = dict(n=len(fs), median=float(np.median(fs)) if fs else None, long=max(v["W"], v["H"]))
        if len(fs) >= 30:
            rel.append(per[s]["median"] / per[s]["long"])
    fb = float(np.median(rel))
    for s, r in per.items():
        r["f"] = r["median"] if r["n"] >= 30 else fb * r["long"]
        r["source"] = "own" if r["n"] >= 30 else "fallback"
    print(f"[focal] {len(per)} sequences; own estimate for {sum(r['source'] == 'own' for r in per.values())}; "
          f"f / long side median {fb:.3f} (x1280 = {fb * 1280:.0f} px), IQR [{np.percentile(rel, 25):.3f}, {np.percentile(rel, 75):.3f}]")
    json.dump(dict(fallback_rel=fb, per_seq=per), open(a.out, "w"), indent=1)


def cmd_select(a):
    scan = json.load(open(a.scan)); foc = json.load(open(a.focal))["per_seq"]
    fmul = [1.0, 0.8, 1.25]
    sel, n_cand = [], 0
    for s in sorted(scan):
        v = scan[s]
        if v["run"] < a.min_run:
            continue
        set_size(v["W"], v["H"]); B._CACHE.clear()
        P, fl, att = load_seq(a.ann, s)
        f = foc[s]["f"]
        cands = []
        for b0, e0 in v["runs"]:
            if e0 - b0 + 1 < a.min_run:
                continue
            tm = {i: B.target_mask(P[i]) for i in range(b0, e0 + 1)}
            for f0 in range(b0, e0 + 1, 2):
                for k in range(2, KMAX + 1, 2):
                    fr = [f0 + j * k for j in range(4)]
                    if fr[-1] > e0:
                        break
                    box = B.target_box([tm[i] for i in fr])
                    if box[2] < MIN_SIDE:
                        continue
                    aux = [i for i in range(f0 + 2, fr[-1], 2) if i not in fr]
                    aux = aux[:: max(1, len(aux) // 8)]
                    est = {m: B.s_estimate(P, fr, f * m, aux, box=box) for m in fmul}
                    cands.append(dict(seq=s, f0=f0, k=k, frames=fr, s=est[1.0]["s"], s_alt=est[1.0]["s_alt"], s_f080=est[0.8]["s"],
                                      s_f125=est[1.25]["s"], n_sol=est[1.0]["n_sol"], rot_deg=est[1.0]["rot_deg"], f=f,
                                      box=[float(x) for x in box], W=v["W"], H=v["H"],
                                      pp_offset=float(np.hypot(box[0] + box[2] / 2 - v["W"] / 2, box[1] + box[2] / 2 - v["H"] / 2))))
        n_cand += len(cands)
        cc = [c for c in cands if np.isfinite(c["s"])]
        rng = np.random.default_rng(zlib.crc32(f"{s}_{SEED}".encode()))
        for bi in range(len(BINS)):
            pool = [c for c in cc if B.s_bin(c["s"]) == bi]
            rng.shuffle(pool)
            taken = []
            for c in pool:
                if len(taken) >= CAP_CLIP_BIN:
                    break
                if all(c["frames"][-1] < t["frames"][0] or c["frames"][0] > t["frames"][-1] for t in taken):
                    taken.append(c)
            for c in taken:
                c["bin"] = bi
                c["win"] = f"{s}_f{c['f0']:04d}_k{c['k']:02d}"
                c["bin_f080"], c["bin_f125"] = B.s_bin(c["s_f080"]), B.s_bin(c["s_f125"])
                c["scale"] = 518.0 / c["box"][2]
                c["attr"] = v["attr"]
            sel += taken
    os.makedirs(a.out, exist_ok=True)
    json.dump(dict(min_side=MIN_SIDE, margin=B.MARGIN, kmax=KMAX, bins=BINS, cap_clip_bin=CAP_CLIP_BIN, min_run=a.min_run,
                   n_candidates=n_cand, windows=sel), open(os.path.join(a.out, "windows.json"), "w"), indent=1, default=float)
    seqs = sorted({c["seq"] for c in sel})
    print(f"[select] {n_cand} candidates; {len(sel)} windows from {len(seqs)} sequences")
    print("per s bin: " + ", ".join(f"{a_:.2f}-{b_:.2f} {sum(c['bin'] == i for c in sel)}" for i, (a_, b_) in enumerate(BINS)))
    sd = np.array([c["box"][2] for c in sel])
    print(f"crop side median {np.median(sd):.0f} px [{sd.min():.0f}, {sd.max():.0f}], scale to 518 x{518 / np.median(sd):.2f}")


def cmd_names(a):
    sel = json.load(open(os.path.join(a.sel, "windows.json")))["windows"]
    names = sorted({f"{ZIPROOT}/{c['seq']}/{i + 1:05d}.jpg" for c in sel for i in c["frames"]})
    open(a.out, "w").write("\n".join(names) + "\n")
    print(f"[names] {len(names)} frames")


def cmd_extract(a):
    import cv2
    sel = json.load(open(os.path.join(a.sel, "windows.json")))["windows"]
    if a.only:
        keep = set(open(a.only).read().split()); sel = [c for c in sel if c["win"] in keep]
    os.makedirs(os.path.join(a.sel, "lists"), exist_ok=True); os.makedirs(os.path.join(a.sel, "qc"), exist_ok=True)
    lst = []
    for c in sel:
        x0, y0, s = (int(round(v)) for v in c["box"])
        d = os.path.join(a.sel, "sq", c["win"]); os.makedirs(d, exist_ok=True)
        ims = []
        for kk, j in enumerate(c["frames"]):
            fr = cv2.imread(os.path.join(a.frames, ZIPROOT, c["seq"], f"{j + 1:05d}.jpg"))
            assert fr is not None and fr.shape[:2] == (c["H"], c["W"]), (c["win"], j)
            im = cv2.resize(fr[y0:y0 + s, x0:x0 + s], (518, 518), interpolation=cv2.INTER_AREA)
            cv2.imwrite(os.path.join(d, f"{kk:02d}.png"), im); ims.append(im)
        json.dump({**c, "crop_box": [x0, y0, s]}, open(os.path.join(d, "meta.json"), "w"), default=float)
        cv2.imwrite(os.path.join(a.sel, "qc", c["win"] + ".jpg"), np.concatenate([cv2.resize(im, (200, 200)) for im in ims], 1))
        lst.append(f"{a.remote_root}/sq/{c['win']}")
    open(os.path.join(a.sel, "lists", a.list_name), "w").write("\n".join(lst) + "\n")
    print(f"[extract] {len(lst)} windows -> {a.sel}/sq, list lists/{a.list_name}")


def cmd_sheet(a):
    """Per sequence one row: full frame 0 of its first window (crop box drawn) + crops of frames 0 and 3 of every window."""
    import cv2
    sel = json.load(open(os.path.join(a.sel, "windows.json")))["windows"]
    by = {}
    for c in sel:
        by.setdefault(c["seq"], []).append(c)
    os.makedirs(a.out, exist_ok=True)
    rows, page = [], 0
    def flush():
        nonlocal rows, page
        if rows:
            w = max(r.shape[1] for r in rows)
            cv2.imwrite(os.path.join(a.out, f"sheet_{page:02d}.jpg"),
                        np.concatenate([np.pad(r, ((0, 0), (0, w - r.shape[1]), (0, 0))) for r in rows], 0), [cv2.IMWRITE_JPEG_QUALITY, 80])
            page += 1; rows = []
    for s in sorted(by):
        cs = sorted(by[s], key=lambda c: c["f0"])
        c0 = cs[0]
        fr = cv2.imread(os.path.join(a.frames, ZIPROOT, s, f"{c0['frames'][0] + 1:05d}.jpg"))
        x0, y0, sd = (int(round(v)) for v in c0["box"])
        cv2.rectangle(fr, (x0, y0), (x0 + sd, y0 + sd), (0, 0, 255), 8)
        h = 220
        tiles = [cv2.resize(fr, (int(fr.shape[1] * h / fr.shape[0]), h))]
        for c in cs[:6]:
            x0, y0, sd = (int(round(v)) for v in c["box"])
            for j in (c["frames"][0], c["frames"][-1]):
                im = cv2.imread(os.path.join(a.frames, ZIPROOT, s, f"{j + 1:05d}.jpg"))[y0:y0 + sd, x0:x0 + sd]
                tiles.append(cv2.resize(im, (h, h)))
        row = np.concatenate(tiles, 1)
        cv2.putText(row, f"{s} ({len(cs)} win)", (8, 30), 0, 0.9, (0, 255, 255), 2)
        rows.append(row)
        if len(rows) == 8:
            flush()
    flush()
    print(f"[sheet] {len(by)} sequences, {page} sheets -> {a.out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("scan"); p.add_argument("--ann", required=True); p.add_argument("--frames", required=True); p.add_argument("--out", required=True)
    p = sub.add_parser("focal"); p.add_argument("--ann", required=True); p.add_argument("--scan", required=True); p.add_argument("--out", required=True)
    p.add_argument("--min_run", type=int, default=30)
    p = sub.add_parser("select"); p.add_argument("--ann", required=True); p.add_argument("--scan", required=True); p.add_argument("--focal", required=True)
    p.add_argument("--out", required=True); p.add_argument("--min_run", type=int, default=30)
    p = sub.add_parser("names"); p.add_argument("--sel", required=True); p.add_argument("--out", required=True)
    p = sub.add_parser("extract"); p.add_argument("--frames", required=True); p.add_argument("--sel", required=True); p.add_argument("--remote_root", required=True)
    p.add_argument("--only", default=None); p.add_argument("--list_name", default="sq.txt")
    p = sub.add_parser("sheet"); p.add_argument("--frames", required=True); p.add_argument("--sel", required=True); p.add_argument("--out", required=True)
    a = ap.parse_args()
    {"scan": cmd_scan, "focal": cmd_focal, "select": cmd_select, "names": cmd_names, "extract": cmd_extract, "sheet": cmd_sheet}[a.cmd](a)
