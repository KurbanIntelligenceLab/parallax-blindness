"""Phone clips of a flat target: image motion from the first->last homography, and the frozen clip-selection rule (E1h).

Per clip: SIFT (4000 features, ratio 0.75) between the first and the last decoded frame, both resized to 1920 x 1080, RANSAC
homography H (2 px); Hn = K^-1 H K with f = 1397.5 px at 1920 wide (iPhone 15 Pro 1x main camera: 2795 px at 4K).
  total = -Hn[0, 2]   horizontal image motion / f. For a sideways slide past a fronto-parallel plane this is s = b / d
                      ("measured s"; |total| is used, so the slide direction does not matter)
  yaw   =  Hn[2, 0]   keystone term ~ tan(yaw); its angle identifies the rotation clip
  slide = total - yaw (translation part; diagnostic only)
This is the estimate that chose the 6 Nov print clips (captures/prints_1106/SELECTION.md and clip_motion.txt, made with the same code).

Selection rule (fixed before any model run; prints_1106/SELECTION.md, E1h plan section 2). Per item:
  rotation = the item's clip with the largest |yaw|;
  slides   = for the twin room's small / medium / large s (parsed from the room's file names, b / d), in that order, the not-yet-used
             remaining clip whose measured s is nearest.
Clips of real 3D scenes (no plane) get s from the author's tape-measure notes instead (field "s_note" in items.json).

  python clip_motion.py measure DIR [DIR ...] --out motion.json            # one line per clip, as clip_motion.txt
  python clip_motion.py select --motion motion.json --items items.json --rooms captures/ --out selection.json
items.json: {"<item>": {"twin_of": "<room>", "clips": ["IMG_1.MOV", ...], "d_cm": 27, "s_note": {"IMG_1.MOV": 0.033, ...}}, ...}
"""
import argparse, glob, json, os, sys

import numpy as np
import cv2

F1920 = 1397.5
VIDEO_EXT = (".mov", ".mp4", ".m4v")


def first_last(path):
    """First and last decodable frame of a video (BGR)."""
    cap = cv2.VideoCapture(path)
    first = last = None
    n = 0
    while True:
        ok, im = cap.read()
        if not ok:
            break
        if first is None:
            first = im
        last = im
        n += 1
    cap.release()
    if n < 2:
        raise RuntimeError(f"{path}: {n} frames decoded")
    return first, last, n


def motion(img0, img1, f=F1920):
    """total, yaw, slide (normalised) and inlier counts from the img0 -> img1 homography at 1920 x 1080."""
    g = [cv2.cvtColor(cv2.resize(x, (1920, 1080)), cv2.COLOR_BGR2GRAY) for x in (img0, img1)]
    sift = cv2.SIFT_create(4000)
    k0, d0 = sift.detectAndCompute(g[0], None)
    k1, d1 = sift.detectAndCompute(g[1], None)
    good = [a for a, b in cv2.BFMatcher().knnMatch(d0, d1, k=2) if a.distance < 0.75 * b.distance]
    if len(good) < 8:
        return {"total": float("nan"), "yaw": float("nan"), "slide": float("nan"), "inliers": 0, "matches": len(good)}
    P0 = np.float32([k0[a.queryIdx].pt for a in good]); P1 = np.float32([k1[a.trainIdx].pt for a in good])
    H, inl = cv2.findHomography(P0, P1, cv2.RANSAC, 2.0)
    K = np.array([[f, 0, 960], [0, f, 540], [0, 0, 1.0]])
    Hn = np.linalg.inv(K) @ H @ K
    Hn /= Hn[2, 2]
    total, yaw = float(-Hn[0, 2]), float(Hn[2, 0])
    return {"total": total, "yaw": yaw, "slide": total - yaw, "inliers": int(inl.sum()), "matches": len(good)}


def cmd_measure(a):
    vids = sorted(p for d in a.dirs for p in glob.glob(os.path.join(d, "*")) if p.lower().endswith(VIDEO_EXT) and not os.path.basename(p).startswith("."))
    out = {}
    for p in vids:
        f0, f1, n = first_last(p)
        m = motion(f0, f1)
        m.update(n_frames=n, path=p, yaw_deg=float(np.degrees(np.arctan(m["yaw"]))))
        out[os.path.basename(p)] = m
        print(f"{os.path.basename(os.path.dirname(p))}/{os.path.basename(p)}: {n:3d} fr {n / 30:4.1f}s | total {m['total']:+.3f} | "
              f"yaw {m['yaw_deg']:+5.1f} deg | slide s~{m['slide']:+.3f} | inl {m['inliers']}/{m['matches']}", flush=True)
    json.dump(out, open(a.out, "w"), indent=1)


def room_targets(rooms_dir, room):
    """Small / medium / large s of a room's slide clips, from its file names (<room>_d<cm>_b<cm>.mov)."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from ingest_captures import parse_name
    s = sorted(m["s"] for m in (parse_name(f) for f in os.listdir(rooms_dir) if f.lower().endswith(VIDEO_EXT))
               if m["scene"] == room and m["kind"] == "sweep")
    if len(s) != 3:
        raise ValueError(f"room {room}: expected 3 slide clips in {rooms_dir}, found {len(s)}")
    return s


def select_item(clips, targets):
    """clips: {name: {"s": measured s, "yaw_deg": angle}}. Returns rotation clip and [(role, target, clip)] by the frozen rule."""
    rot = max(clips, key=lambda c: abs(clips[c]["yaw_deg"]))
    used, picks = {rot}, []
    for role, t in zip(("small", "medium", "large"), targets):
        left = [c for c in sorted(clips) if c not in used]
        if not left:
            break
        c = min(left, key=lambda c: abs(clips[c]["s"] - t))
        used.add(c)
        picks.append((role, t, c))
    return rot, picks, sorted(set(clips) - used)


def cmd_select(a):
    mot = json.load(open(a.motion))
    items = json.load(open(a.items))
    res = {}
    for item, spec in items.items():
        targets = room_targets(a.rooms, spec["twin_of"]) if spec.get("twin_of") else spec["targets"]
        note = spec.get("s_note") or {}
        clips = {c: {"s": float(note[c]) if c in note else abs(mot[c]["total"]), "yaw_deg": mot[c]["yaw_deg"]} for c in spec["clips"]}
        rot, picks, unused = select_item(clips, targets)
        d = float(spec.get("d_cm", 27))
        rows = [{"role": r, "target_s": t, "clip": c, "s": clips[c]["s"], "yaw_deg": clips[c]["yaw_deg"],
                 "new_name": f"{item}_d{d:g}_b{round(clips[c]['s'] * d, 2):g}.mov"} for r, t, c in picks]
        rows.append({"role": "rotation", "target_s": 0.0, "clip": rot, "s": clips[rot]["s"], "yaw_deg": clips[rot]["yaw_deg"],
                     "new_name": f"{item}_d{d:g}_rot.mov"})
        res[item] = {"twin_of": spec.get("twin_of", ""), "targets": targets, "rows": rows, "unused": unused}
    json.dump(res, open(a.out, "w"), indent=1)
    for item, r in res.items():
        for x in r["rows"]:
            print(f"{item:24s} {x['role']:8s} target {x['target_s']:.3f}  {x['clip']:14s} s {x['s']:.3f}  yaw {x['yaw_deg']:+5.1f}  -> {x['new_name']}")
        print(f"{item:24s} not used: {', '.join(r['unused']) or '-'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("measure"); m.add_argument("dirs", nargs="+"); m.add_argument("--out", required=True)
    s = sub.add_parser("select"); s.add_argument("--motion", required=True); s.add_argument("--items", required=True)
    s.add_argument("--rooms", required=True, help="folder with the room clips <room>_d<cm>_b<cm>.mov (targets)"); s.add_argument("--out", required=True)
    a = ap.parse_args()
    {"measure": cmd_measure, "select": cmd_select}[a.cmd](a)
