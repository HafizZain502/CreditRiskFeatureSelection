"""Shared chart style for the portfolio (same palette in every repository).

Each chart is drawn by a function ``draw(ax, c)`` where ``c`` is the colour
dictionary for the current theme. ``render`` writes:

* ``<name>-light.svg`` and ``<name>-dark.svg`` (text converted to paths, so no
  web fonts are needed),
* ``<name>.png`` (light theme, 2x resolution) as a fallback,
* optionally ``social-preview.png`` (1280 x 640, light theme).
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PALETTE = {
    "light": {
        "surface": "#FBFAF7",
        "ink": "#1B1F24",
        "muted": "#5B636D",
        "grid": "#E4E1DA",
        "accent": "#0F766E",
        "exception": "#B4532A",
        "neutral": "#8A939C",
    },
    "dark": {
        "surface": "#1C2025",
        "ink": "#E9ECEF",
        "muted": "#A3ACB6",
        "grid": "#30363D",
        "accent": "#2DD4BF",
        "exception": "#F08A5D",
        "neutral": "#7D8792",
    },
}


def _style(c: dict) -> None:
    plt.rcParams.update(
        {
            "svg.fonttype": "path",
            "svg.hashsalt": "portfolio-charts",  # stable element ids, so re-renders do not churn diffs
            "font.family": "DejaVu Sans",
            "font.size": 13,
            "axes.titlesize": 14,
            "axes.titleweight": "bold",
            "axes.labelsize": 13,
            "axes.edgecolor": c["grid"],
            "axes.labelcolor": c["muted"],
            "axes.titlecolor": c["ink"],
            "axes.facecolor": c["surface"],
            "figure.facecolor": c["surface"],
            "savefig.facecolor": c["surface"],
            "xtick.color": c["muted"],
            "ytick.color": c["muted"],
            "grid.color": c["grid"],
            "grid.linewidth": 0.8,
            "axes.grid": True,
            "axes.axisbelow": True,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
            "legend.labelcolor": c["ink"],
            "text.color": c["ink"],
        }
    )


def _figure(draw, mode: str, title: str, subtitle: str | None, size):
    c = PALETTE[mode]
    _style(c)
    fig, ax = plt.subplots(figsize=size)
    draw(ax, c)
    w, h = fig.get_size_inches()
    top_in = 0.45 + (0.3 if subtitle else 0.0)  # inches reserved for the heading
    fig.tight_layout(rect=(0, 0, 1, 1 - top_in / h))
    fig.text(0.02, 1 - 0.12 / h, title, ha="left", va="top", fontsize=15,
             fontweight="bold", color=c["ink"])
    if subtitle:
        fig.text(0.02, 1 - 0.45 / h, subtitle, ha="left", va="top", fontsize=11.5,
                 color=c["muted"])
    return fig


def render(draw, name: str, outdir: Path, title: str, subtitle: str | None = None,
           size=(6.4, 4.4), social: bool = True) -> list[Path]:
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    written = []
    for mode in ("light", "dark"):
        fig = _figure(draw, mode, title, subtitle, size)
        p = outdir / f"{name}-{mode}.svg"
        fig.savefig(p, format="svg", metadata={"Date": None})
        written.append(p)
        if mode == "light":
            p = outdir / f"{name}.png"
            fig.savefig(p, dpi=200, metadata={"Software": None})
            written.append(p)
        plt.close(fig)
    if social:
        fig = _figure(draw, "light", title, subtitle, (8.0, 4.0))
        p = outdir / "social-preview.png"
        fig.savefig(p, dpi=160, metadata={"Software": None})
        plt.close(fig)
        written.append(p)
    return written
