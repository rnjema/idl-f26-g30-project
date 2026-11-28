"""Draw the implemented CLIP ViT-B/16 classifier as a vector research figure."""

from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import typer
from loguru import logger
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle

from iwild.config import REPORTS_DIR

matplotlib.use("Agg")
app = typer.Typer()


@app.command()
def main(output_dir: Path = REPORTS_DIR / "midterm" / "figures") -> None:
    """Export the architecture as PDF, SVG and a 300-dpi PNG."""
    output_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.3,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
        }
    )
    fig, ax = plt.subplots(figsize=(6.5, 2.5))
    fig.subplots_adjust(left=0.015, right=0.985, bottom=0.02, top=0.98)
    ax.set(xlim=(0, 7.5), ylim=(0, 2.7))
    ax.axis("off")
    ink, line = "#202833", "#626c77"
    blue, pale_blue = "#2b5b83", "#edf3f8"
    green, pale_green = "#42634e", "#eef4ef"

    def label(x, y, text, size=8.3, weight="normal", ha="center", color=ink):
        ax.text(x, y, text, ha=ha, va="center", fontsize=size, weight=weight, color=color)

    def box(x, y, w, h, text, fill=pale_blue, edge=blue, size=8.3):
        ax.add_patch(Rectangle((x, y), w, h, linewidth=0.8, edgecolor=edge, facecolor=fill))
        label(x + w / 2, y + h / 2, text, size=size)

    def arrow(start, end, path=None):
        if path:
            ax.plot(*zip(*path), color=line, lw=0.8)
        ax.add_patch(
            FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=7, lw=0.8, color=line)
        )

    label(0.03, 2.56, "(a) Implemented image classifier: CLIP ViT-B/16", weight="bold", ha="left")
    y, h = 1.88, 0.49
    # Schematic patch grid; no attention values or example-image data are fabricated.
    for row in range(14):
        for col in range(14):
            ax.add_patch(
                Rectangle(
                    (0.04 + col * 0.036, 1.86 + row * 0.036),
                    0.034,
                    0.034,
                    lw=0,
                    facecolor=blue if (row, col) == (7, 8) else pale_blue,
                )
            )
    label(0.29, 1.62, "RGB image\n224 × 224", size=8)
    box(0.80, y, 1.02, h, "Patch\nprojection")
    label(1.31, 1.62, "196 patches\n16 × 16 each", size=8)
    box(2.04, y, 1.16, h, "CLS + positions\n+ LayerNorm", size=8)
    label(2.62, 1.62, "197 tokens\n768 features each", size=8)
    box(3.44, y, 1.10, h, "Transformer\nencoder × 12")
    label(3.99, 1.62, "Sequence shape\n197 × 768", size=8)
    box(4.78, y, 1.10, h, "CLS → norm\n→ projection", size=8)
    label(5.33, 1.62, "Image vector\n512 features", size=8)
    box(6.12, y, 1.29, h, "L2 normalize\n+ linear head", fill=pale_green, edge=green, size=8)
    label(6.765, 1.62, "182 class scores\n→ prediction", size=8)
    for start, end in [(0.56, 0.79), (1.83, 2.03), (3.21, 3.43), (4.55, 4.77), (5.89, 6.11)]:
        arrow((start, y + h / 2), (end, y + h / 2))

    label(0.03, 1.27, "(b) Inside each transformer encoder block", weight="bold", ha="left")
    lower_y, lower_h, cy = 0.39, 0.43, 0.605
    box(0.45, lower_y, 0.89, lower_h, "LayerNorm")
    box(1.58, lower_y, 1.28, lower_h, "Self-attention\n12 heads × 64", size=8)
    ax.add_patch(Circle((3.19, cy), 0.115, facecolor="white", edgecolor=line, lw=0.8))
    label(3.19, cy, "+", size=11)
    box(3.56, lower_y, 0.89, lower_h, "LayerNorm")
    box(4.69, lower_y, 1.43, lower_h, "MLP + activation\n768 → 3,072 → 768", size=7.8)
    ax.add_patch(Circle((6.45, cy), 0.115, facecolor="white", edgecolor=line, lw=0.8))
    label(6.45, cy, "+", size=11)
    arrow((0.07, cy), (0.44, cy))
    for start, end in [(1.35, 1.57), (2.87, 3.07), (3.31, 3.55), (4.46, 4.68), (6.13, 6.33)]:
        arrow((start, cy), (end, cy))
    arrow((6.57, cy), (7.30, cy))
    arrow((3.19, 1.00), (3.19, 0.72), path=[(0.22, cy), (0.22, 1.00), (3.19, 1.00)])
    arrow((6.45, 1.00), (6.45, 0.72), path=[(3.43, cy), (3.43, 1.00), (6.45, 1.00)])
    label(1.67, 1.07, "Residual connection", size=7.8, color=line)
    label(4.95, 1.07, "Residual connection", size=7.8, color=line)
    label(
        3.75, 0.12, "Token sequence remains 197 × 768 throughout the encoder.", size=8, color=line
    )
    for suffix in ("pdf", "svg", "png"):
        fig.savefig(output_dir / f"vit_architecture.{suffix}", dpi=300, facecolor="white")
    plt.close(fig)
    logger.success(f"Architecture figure written to {output_dir}")


if __name__ == "__main__":
    app()
