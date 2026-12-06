"""ingest_captures.py extract, with the 4 frames already decoded (for a cluster without ffprobe, e.g. Big Red).

The frames come from the same ffmpeg select as ingest_captures.extract_frames (t = 0, T/3, 2T/3, T), run on the author's Mac:
<captures>/<video>.frames/f00..f03.png + info.json {n, fps, w, h, idx}; <captures>/<video> may be an empty placeholder (only the name
is read). Everything after decoding (crops, meta, lists, qc) is ingest_captures.cmd_extract unchanged.

  python ingest_from_frames.py --captures DIR --batch NAME --out $S/captures/NAME --remote_root $S/captures
"""
import argparse, glob, json, os, sys

import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ingest_captures as I


def frames_from_disk(video):
    d = video + ".frames"
    files = sorted(glob.glob(os.path.join(d, "f*.png")))
    info = json.load(open(os.path.join(d, "info.json")))
    if len(files) != 4 or info["idx"] != I.pick_indices(info["n"]):
        raise RuntimeError(f"{d}: {len(files)} frames, idx {info['idx']} vs {I.pick_indices(info['n'])}")
    return [cv2.imread(f, cv2.IMREAD_COLOR) for f in files], info["idx"], info


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--captures", required=True); ap.add_argument("--batch", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--remote_root", required=True)
    I.extract_frames = frames_from_disk
    I.cmd_extract(ap.parse_args())
