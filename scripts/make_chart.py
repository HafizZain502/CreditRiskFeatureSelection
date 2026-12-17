"""Draw the README chart from results/metrics.json (run evaluate.py first)."""
import json
from pathlib import Path

from chart_style import render

ROOT = Path(__file__).resolve().parents[1]
m = json.loads((ROOT / "results" / "metrics.json").read_text())
h = m["held_out"]
curve = h["pr_curve_selected_model"]
ap = next(r for r in h["results"] if r["model"].startswith("Logistic, forward selection inside"))["average_precision"]
base = h["test_default_rate"]


def draw(ax, c):
    ax.plot([r * 100 for r in curve["recall"]], [p * 100 for p in curve["precision"]],
            color=c["accent"], lw=2)
    ax.axhline(base * 100, color=c["neutral"], lw=2, ls="--")
    ax.text(2, base * 100 - 2, f"base rate {base:.0%} (no model)", ha="left", va="top",
            fontsize=11, color=c["muted"])
    ax.text(45, 70, f"logistic regression,\nforward selection inside\ntraining folds (AP {ap:.2f})",
            ha="left", va="bottom", fontsize=11, color=c["ink"])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.set_xlabel("Recall: share of defaulters flagged (%)")
    ax.set_ylabel("Precision: flagged who default (%)")


render(draw, "precision-recall", ROOT / "assets",
       title="Precision near 70% holds for a third of defaulters",
       subtitle=f"Untouched test set: {h['results'][0]['n_test']:,} card clients, {base:.1%} defaulted")
