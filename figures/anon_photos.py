"""Anonymised copies of our own phone photos and frames for the figures (H18 / V10, 9 Nov 2026).

What is hidden, everywhere it appears in a figure:
  - the person seen through the glass door of the corridor (and a hand/arm at the frame edge of the real-corridor clip);
  - the "VAIL" sticker on the corridor cubicle board (it carries a small university logo);
  - the brochures, bottle and mug on the corridor desk (legible titles at source resolution);
  - the cubicle name cards (room numbers and names) and the whiteboard writing in the open-office frames;
  - the footer line of the printed page ("<room> (<file name>) - print 100%, ..."): painted paper-white.
Method: inside each listed rectangle (source pixels) the image is replaced by a strong Gaussian blur; the rectangle mask is
feathered so the edge does not show. The sources are never changed: the copies go to ../data/anon/ under new names and the
figure scripts read them (fig6_qualitative.py = Fig. 5, figS_phone_setup.py = Fig. 9, figS_phone_twins.py = Fig. 10).
Display only: the model outputs in the figures were computed on the original frames.
Run: python anon_photos.py [--preview DIR]   (--preview also writes each copy next to its source with the blurred boxes drawn)
"""
import argparse
import os
import subprocess
import tempfile

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
DATA = os.path.join(HERE, "..", "data")
OUT = os.path.join(DATA, "anon")
SQ_P = os.path.join(ROOT, "captures/prints_1106/run_final/_ingest/prints4_1106/sq")
SQ_M = os.path.join(DATA, "phone_twins/twin4_1029/sq")
os.environ["PATH"] = "/usr/local/texlive/2025basic/bin/universal-darwin:/opt/homebrew/bin:" + os.environ["PATH"]

# (x0, y0, x1, y1, blur sigma in px), source pixels
CORRIDOR_ROOM = [(12, 292, 46, 388, 6),      # person behind the glass door
                 (0, 308, 14, 352, 5),       # hand/arm at the left edge
                 (450, 308, 484, 358, 4)]    # VAIL sticker
PHOTO_4720 = [(1670, 1695, 1820, 2085, 30),  # person behind the glass door
              (3880, 1810, 4045, 2040, 22),  # VAIL sticker with logo
              (5045, 2335, 5712, 2795, 30)]  # brochures, bottle, mug
JOBS = {  # output name: (source, regions)
    # Fig. 5 (fig6_qualitative.py)
    "fig5_corridor_room_00.png": (os.path.join(DATA, "phone_corridor/koridor1_d300_b25/00.png"), CORRIDOR_ROOM),
    "fig5_corridor_monitor_00.png": (os.path.join(DATA, "fig6/screen_b6.3/00.png"), [(448, 354, 492, 412, 4)]),
    # Fig. 9 (figS_phone_setup.py)
    "fig9a_corridor_photo.jpg": (os.path.join(ROOT, "photos/4680/IMG_4720.jpg"), PHOTO_4720),
    "fig9b_corridor_on_monitor.jpg": (os.path.join(ROOT, "photos/monitor_fill75_koridor1/IMG_4752.jpeg"),
                                      [(2005, 1735, 2130, 2085, 25), (3845, 1850, 3965, 2040, 18),
                                       (4755, 2265, 5290, 2665, 28)]),
    # Fig. 10 (figS_phone_twins.py): the corridor and open-office slides it shows
    "twins/koridor1_d300_b25.png": (os.path.join(SQ_P, "koridor1_d300_b25/00.png"), CORRIDOR_ROOM),
    "twins/koridor1monitor_d30_b2.1.png": (os.path.join(SQ_M, "koridor1monitor_d30_b2.1/00.png"), [(448, 350, 494, 412, 4)]),
    "twins/koridor1print_d27_b2.08.png": (os.path.join(SQ_P, "koridor1print_d27_b2.08/00.png"), [(124, 324, 164, 414, 6)]),
    "twins/kubikul1_d300_b15.png": (os.path.join(SQ_P, "kubikul1_d300_b15/00.png"),
                                    [(88, 271, 124, 302, 4), (130, 267, 160, 292, 4), (335, 267, 363, 292, 4),
                                     (382, 270, 416, 299, 4), (64, 296, 118, 350, 4)]),
    "twins/kubikul1monitor_d30_b2.5.png": (os.path.join(SQ_M, "kubikul1monitor_d30_b2.5/00.png"),
                                           [(0, 243, 45, 284, 4), (63, 238, 103, 269, 4), (356, 242, 392, 272, 4),
                                            (418, 246, 464, 284, 4), (0, 283, 40, 342, 4)]),
    "twins/kubikul1print_d27_b2.13.png": (os.path.join(SQ_P, "kubikul1print_d27_b2.13/00.png"),
                                          [(105, 293, 147, 329, 4), (158, 288, 193, 317, 4), (400, 290, 433, 318, 4),
                                           (453, 293, 497, 329, 4), (74, 318, 144, 392, 4)]),
}


def blur_regions(img, regions):
    out = img.astype(np.float32)
    for x0, y0, x1, y1, sig in regions:
        m = np.zeros(img.shape[:2], np.float32)
        m[y0:y1, x0:x1] = 1
        m = np.clip(2 * cv2.GaussianBlur(m, (0, 0), max(1.0, sig / 3)), 0, 1)[..., None]
        b = cv2.GaussianBlur(img, (0, 0), sig).astype(np.float32)
        out = out * (1 - m) + b * m
    return np.clip(out + 0.5, 0, 255).astype(np.uint8)


def boxes(img, regions, scale=1.0):
    v = img.copy()
    for x0, y0, x1, y1, _ in regions:
        cv2.rectangle(v, (int(x0 * scale), int(y0 * scale)), (int(x1 * scale), int(y1 * scale)), (0, 0, 255),
                      max(1, int(round(img.shape[1] / 500))))
    return v


def print_page(regions_4720):
    """Fig. 9(c): page 1 of the print file at 90 dpi (as figS_phone_setup.py drew it), footer painted white, the photo's
    regions blurred at the page's scale. Asserts that the photo on the page is IMG_4720."""
    tmp = tempfile.mkdtemp()
    subprocess.run(["pdftoppm", "-r", "90", "-png", "-f", "1", "-l", "1",
                    os.path.join(ROOT, "captures/prints_1106/print_twins_11x17.pdf"), os.path.join(tmp, "pg")], check=True)
    pg = cv2.imread(os.path.join(tmp, "pg-1.png"))
    dark = pg.min(2) < 245
    rows = np.where(dark.sum(1) > 0.5 * pg.shape[1])[0]          # the photo spans most of the width; the footer does not
    cols = np.where(dark[rows[0]:rows[-1] + 1].sum(0) > 0.5 * len(rows))[0]
    y0, y1, x0, x1 = rows[0], rows[-1] + 1, cols[0], cols[-1] + 1
    src = cv2.imread(os.path.join(ROOT, "photos/4680/IMG_4720.jpg"))
    s = (x1 - x0) / src.shape[1]
    ref = cv2.resize(src, (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA)
    corr = np.corrcoef(ref.astype(float).ravel(), pg[y0:y1, x0:x1].astype(float).ravel())[0, 1]
    assert corr > 0.95, corr
    footer = pg[y1 + 2:].min(2) < 245
    regs = [(int(x0 + a * s), int(y0 + b * s), int(x0 + c * s) + 1, int(y0 + d * s) + 1, max(2.0, g * s))
            for a, b, c, d, g in regions_4720]
    out = blur_regions(pg, regs)
    out[y1 + 2:] = 255                                           # footer line: "<room> (<file>) - print 100%, ..."
    info = dict(photo_bbox=(int(x0), int(y0), int(x1), int(y1)), scale=round(s, 4), corr_with_IMG_4720=round(corr, 4),
                footer_pixels_removed=int(footer.sum()))
    return pg, out, regs, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preview", default=None)
    A = ap.parse_args()
    os.makedirs(os.path.join(OUT, "twins"), exist_ok=True)
    for name, (src, regs) in JOBS.items():
        img = cv2.imread(src)
        assert img is not None, src
        out = blur_regions(img, regs)
        cv2.imwrite(os.path.join(OUT, name), out, [cv2.IMWRITE_JPEG_QUALITY, 95] if name.endswith(".jpg") else [])
        print(f"{name:40s} <- {os.path.relpath(src, ROOT)}  {len(regs)} region(s)")
        if A.preview:
            k = 1600 / img.shape[1] if img.shape[1] > 1600 else 1.0
            pv = np.hstack([boxes(img, regs), out])
            if k != 1.0:
                pv = cv2.resize(pv, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
            cv2.imwrite(os.path.join(A.preview, name.replace("/", "_").rsplit(".", 1)[0] + "_preview.jpg"), pv)
    pg, out, regs, info = print_page(PHOTO_4720)
    cv2.imwrite(os.path.join(OUT, "fig9c_print_page.png"), out)
    print(f"{'fig9c_print_page.png':40s} <- captures/prints_1106/print_twins_11x17.pdf p. 1  {info}")
    if A.preview:
        cv2.imwrite(os.path.join(A.preview, "fig9c_print_page_preview.jpg"), np.hstack([boxes(pg, regs), out]))


if __name__ == "__main__":
    main()
