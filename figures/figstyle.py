"""Shared style for every figure of the paper (import it first in each plotting script).

One colour per method in every figure (Okabe-Ito, colour-blind safe, distinct in greyscale by marker/line style).
Sizes are the final printed sizes: CVPR column width 3.25 in, text width 6.875 in.
"""
import matplotlib as mpl

COL_W = 3.25      # one column, inches
TEXT_W = 6.875    # full text width, inches

# Fixed roles. Never reuse a role colour for something else.
C = {
    "base":      "#D1603D",  # the feed-forward model's own output (soft orange)
    "ours":      "#45A350",  # RBA-select / the plane hypothesis (green, theme colour #6EC075 darkened for text)
    "flipped":   "#9A9A9A",  # flipped relief hypothesis, neutral references (grey)
    "classical": "#A5731C",  # measured flow, classical geometric tests on it (ochre, original)
    "ba":        "#178F7A",  # bundle-adjustment baselines (teal)
    "oracle":    "#333333",  # ground truth / oracle information (dark grey, always dashed)
    "aux":       "#9ED4A3",  # secondary variant of ours, e.g. gyroscope mode (light green)
    "scene":     "#4D4D4D",  # scene twins / real 3D scenes (dark grey)
    "ink":       "#222222",  # text, arrows, axes
}
# Theme 7 Nov 2026 (author): green, orange, black, white and grey only.
# Palette changed again 7 Nov 2026 (author: red/purple looked unrelated; orange model, blue ours, approved on a Fig. 1 preview).
# Palette changed 2 Nov 2026 (author: the orange/blue pair looked machine-made). The five categorical roles
# (base, ours, classical, ba, aux) pass the dataviz validator (lightness band, chroma, CVD separation >= 11, normal
# vision >= 16, contrast >= 3:1); oracle is a neutral dashed line, scene/flipped are greys.

# Inverse depth everywhere: bright = near, dark = far; invalid pixels grey. Theme colour map (author, 7 Nov 2026):
# dark grey (far) -> grey -> green -> pale green (near); viridis before.
from matplotlib.colors import LinearSegmentedColormap as _LSC  # noqa: E402
_theme_depth = _LSC.from_list("theme_depth", ["#1F1F1F", "#5A5A5A", "#45A350", "#B5DFB9", "#F2F9F2"])
try:
    mpl.colormaps.register(_theme_depth)
except ValueError:
    pass
DEPTH_CMAP = "viridis"   # author, 7 Nov: back to viridis (the theme colours are for text, marks and lines only)

# Seven models, same order everywhere (Table 1 order).
MODELS = ["VGGT", "π³", "Pi3X", "MapAnything", "DA3", "CUT3R", "DUSt3R"]
MODEL_MARKERS = dict(zip(MODELS, ["o", "s", "D", "^", "v", "P", "X"]))


def setup():
    mpl.rcParams.update({
        "font.family": "Arial",
        "font.size": 7,
        "axes.titlesize": 7,
        "axes.labelsize": 7,
        "xtick.labelsize": 6,
        "ytick.labelsize": 6,
        "legend.fontsize": 6,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "lines.linewidth": 1.2,
        "lines.markersize": 3.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": C["ink"],
        "axes.labelcolor": C["ink"],
        "xtick.color": C["ink"],
        "ytick.color": C["ink"],
        "legend.frameon": False,
        "pdf.fonttype": 42,   # embed TrueType, editable text
        "ps.fonttype": 42,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.01,
        "figure.dpi": 300,
    })
