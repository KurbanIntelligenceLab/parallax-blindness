"""Supplementary figure: how the physical twins were made, for one room (the corridor).
(a) the photo of the room, taken with the phone; (b) the same photo shown full screen on a monitor, filmed at 30 cm;
(c) the same photo printed in colour on an 11x17 in sheet (page 1 of captures/prints_1106/print_twins_11x17.pdf).
Run: python figS_phone_setup.py -> ../figS_phone_setup.pdf/.png
"""
import os
import subprocess
import sys
import tempfile

import matplotlib
import matplotlib.pyplot as plt

matplotlib.use("Agg")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import figstyle  # noqa: E402

figstyle.setup()
plt.rcParams["savefig.bbox"] = "standard"
C = figstyle.C
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
OUT = os.path.join(HERE, "..")
os.environ["PATH"] = "/usr/local/texlive/2025basic/bin/universal-darwin:/opt/homebrew/bin:" + os.environ["PATH"]

# 9 Nov (H18): anonymised copies made by anon_photos.py from photos/4680/IMG_4720.jpg,
# photos/monitor_fill75_koridor1/IMG_4752.jpeg and page 1 of the print file rendered at 90 dpi (person, sticker and
# brochures blurred; the page's footer line removed).
AN = os.path.join(HERE, "..", "data", "anon")
imgs = [plt.imread(os.path.join(AN, "fig9a_corridor_photo.jpg")),
        plt.imread(os.path.join(AN, "fig9b_corridor_on_monitor.jpg")),
        plt.imread(os.path.join(AN, "fig9c_print_page.png"))]
labels = ["(a) The room, photographed with the phone", "(b) The photo on a monitor, filmed from about 30 cm",
          "(c) The photo printed on 11×17 in paper"]
W = figstyle.TEXT_W
H0 = 1.45
fig = plt.figure(figsize=(W, H0 + 0.2))
gap = 0.08
ws = [im.shape[1] / im.shape[0] * H0 for im in imgs]
k = (W - 2 * gap) / sum(ws)
x = 0
for im, w, lab in zip(imgs, ws, labels):
    w *= k; h = H0 * k
    ax = fig.add_axes([x / W, (0.2 + (H0 - h) / 2) / (H0 + 0.2), w / W, h / (H0 + 0.2)])
    ax.imshow(im, interpolation="lanczos"); ax.set_xticks([]); ax.set_yticks([])
    for s_ in ax.spines.values():
        s_.set_visible(True); s_.set_linewidth(0.4); s_.set_color(C["ink"])
    fig.text((x + w / 2) / W, 0.03, lab, ha="center", va="bottom", fontsize=6.3, color=C["ink"])
    x += w + gap
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(OUT, f"figS_phone_setup.{ext}"), dpi=300)
print("wrote figS_phone_setup", W, H0 + 0.2)
