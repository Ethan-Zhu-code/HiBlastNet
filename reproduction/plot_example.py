"""Render the README example from the supplied RGB crop and seed-100 labels."""

from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from matplotlib.font_manager import fontManager
from matplotlib.patches import Circle, Rectangle
from PIL import Image

from hiblastnet.leaf_grading import measure_leaf
from hiblastnet.visualization.rendering import DEFAULT_PALETTE

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
PX_PER_MM = 60
# The same native-pixel window in all three detail panels, after rotating the leaf.
X, Y, W, H = 5970, 32, 540, 270
INK, MUTED = "#092F25", "#49635B"
PAPER, FOREST = "#FBFCF8", "#08362B"
FONTS = {font.name for font in fontManager.ttflist}
DISPLAY = "Georgia" if "Georgia" in FONTS else "DejaVu Serif"
SANS = "Segoe UI" if "Segoe UI" in FONTS else "DejaVu Sans"


def main():
    with Image.open(EXAMPLES / "leaf.png") as source:
        rgb = np.rot90(np.array(source.convert("RGB")))
    with Image.open(EXAMPLES / "mask.png") as source:
        labels = np.array(source)
    if labels.shape != (7200, 327) or labels.shape != rgb.shape[:2][::-1]:
        raise ValueError("The detail window is specific to the supplied BlastLeaf example.")
    stats, _ = measure_leaf(labels, PX_PER_MM)
    mask = np.rot90(labels)
    colors = DEFAULT_PALETTE[mask]

    width, height = 1200, 628
    fig = Figure(figsize=(width / 72, height / 72), dpi=144, facecolor=PAPER)
    page = fig.add_axes([0, 0, 1, 1], xlim=(0, width), ylim=(height, 0))
    page.set_axis_off()

    def text(x, y, value, size=19, color=INK, family=SANS, weight="normal", align="left"):
        page.text(x, y, value, fontsize=size, color=color, va="center", ha=align,
                  family=family, weight=weight)

    def panel(x, y, w, data, interpolation="nearest"):
        h = w * data.shape[0] / data.shape[1]
        page.imshow(data, extent=(x, x + w, y + h, y), interpolation=interpolation, zorder=0)
        return h

    text(36, 46, "Whole-leaf prediction", 40, family=DISPLAY)
    page.plot([39, 75], [87, 87], color="#18815B", lw=2)
    text(89, 88, f"BlastLeaf    ·    Seed 100    ·    {PX_PER_MM} px/mm", 19, MUTED)

    for i, (x, y, name) in enumerate(((765, 43, "Background"), (765, 82, "Healthy tissue"),
                                      (970, 43, "Susceptible (S)"), (970, 82, "Resistant (R)"))):
        page.add_patch(Circle((x, y), 8, fc=DEFAULT_PALETTE[i] / 255))
        text(x + 19, y, name, 19)

    # Both overview frames point to the exact same native-pixel crop.
    left, right = 120, width - 36
    scale = (right - left) / mask.shape[1]
    for y, name, data, method in ((126, "RGB", rgb, "lanczos"), (186, "Mask", colors, "nearest")):
        h = panel(left, y, right - left, data, method)
        text(38, y + h / 2, name, 20, weight="semibold")
        for edge, line in (("white", 5), (FOREST, 2)):
            page.add_patch(Rectangle((left + X * scale, y + Y * scale), W * scale, H * scale,
                                     fill=False, ec=edge, lw=line))

    crop = np.s_[Y:Y + H, X:X + W]
    photo, prediction = rgb[crop], colors[crop]
    overlay = photo.copy()
    lesions = mask[crop] >= 2
    overlay[lesions] = np.rint(0.25 * photo[lesions] + 0.75 * prediction[lesions])
    detail_width = 364
    for x, name, data in ((36, "Original detail", photo), (418, "Lesion overlay", overlay),
                          (800, "Predicted mask", prediction)):
        panel(x, 267, detail_width, data, "lanczos" if data is photo else "nearest")
        text(x + detail_width / 2, 477, name, 21, weight="semibold", align="center")

    bar = PX_PER_MM * detail_width / W
    page.plot([52, 52 + bar], [430, 430], color=FOREST, lw=3, solid_capstyle="butt")
    text(62 + bar, 429, "1 mm", 16, FOREST, weight="semibold")

    page.add_patch(Rectangle((0, 516), width, height - 516, fc=FOREST, ec="none"))
    page.plot([267, 267], [541, 603], color="#497065", lw=1)
    text(37, 555, "Measurements", 28, PAPER, DISPLAY)
    text(38, 595, f"Count cutoff  ≥ {stats['min_component_area_px']} px", 18, "#BFDBCF")
    for x, label, value in (
        (390, "Susceptible (S)", stats["susceptible_count"]),
        (615, "Resistant (R)", stats["resistant_count"]),
        (840, "Lesion area", f"{stats['raw_lesion_area_fraction']:.2%}"),
        (1065, "Severity grade", stats["grade"]),
    ):
        text(x, 553, str(value), 36, PAPER, weight="semibold", align="center")
        text(x, 595, label, 19, "#D5E8DD", align="center")
    fig.savefig(EXAMPLES / "prediction.png", pil_kwargs={"optimize": True})


if __name__ == "__main__":
    main()
