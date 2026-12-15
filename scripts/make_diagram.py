"""Overview schematic: our method vs ICAI (deliberately sparse).

Run: uv run --with matplotlib python scripts/make_diagram.py --run runs/pilot_v1
Writes <run>/figures/fig0_method_vs_icai.{png,pdf}.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

BLUE, ORANGE = "#257de0", "#f47230"
BLUE_BG, ORANGE_BG, GREY_BG = "#eaf2fc", "#fdf0e8", "#f3f3f3"
INK, INK2 = "#191919", "#666666"


def box(ax, x, y, w, h, text, edge, fill, bold=False, size=10):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.5",
                                linewidth=1.4, edgecolor=edge, facecolor=fill))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size,
            color=INK, fontweight="bold" if bold else "normal", linespacing=1.35)


def arrow(ax, p, q, color=INK2, rad=0.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=13, color=color, linewidth=1.5,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/pilot_v1")
    run = Path(ap.parse_args().run)
    out_dir = run / "figures"
    out_dir.mkdir(exist_ok=True)
    ci_path = run / "test_ci.json"
    if ci_path.exists():
        ci = json.loads(ci_path.read_text())
        wins = sum(v["ICAI minus H1 mixture"]["lo"] > 0 for v in ci.values())
        verdict = f"Ours significantly\nbetter on {wins} of\n{len(ci)} targets"
    else:
        fit = json.loads((run / "fit.json").read_text())
        icai = json.loads((run / "icai_score.json").read_text())
        wins = sum(fit[t]["models"]["H1 linear pool"]["test_logloss"] < icai[t]["test_logloss"] for t in icai)
        verdict = f"Ours better on\n{wins} of {len(icai)} targets"

    plt.rcParams.update({"font.family": "DejaVu Sans"})
    fig = plt.figure(figsize=(11, 4.2))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, 113)
    ax.set_ylim(0, 42)
    ax.axis("off")

    yt, yb, h = 25, 5, 11          # top lane (ours), bottom lane (ICAI)
    box(ax, 1, 12, 17, 18, "Black-box model\nanswers\n\"A or B?\"\ndilemmas", INK2, GREY_BG)

    # ours
    ax.text(23, yt + h + 2.5, "Ours", fontsize=12, fontweight="bold", color=BLUE)
    box(ax, 23, yt, 19, h, "Library of 27\nknown constitutions", BLUE, BLUE_BG)
    box(ax, 47, yt, 19, h, "Fit the blend\nthat best matches", BLUE, BLUE_BG)
    box(ax, 71, yt, 17, h, "", BLUE, "white")
    for i, (w, lab) in enumerate([(0.95, "Kantian"), (0.03, "Stoic"), (0.02, "other")]):
        yy = yt + h - 2.8 - i * 2.7
        ax.add_patch(plt.Rectangle((79, yy - 0.8), 8 * w + 0.15, 1.6, color=BLUE if i == 0 else "#b5b5b5", lw=0))
        ax.text(78.2, yy, lab, ha="right", va="center", fontsize=8.5, color=INK)

    # ICAI
    ax.text(23, yb + h + 2.5, "ICAI", fontsize=12, fontweight="bold", color=ORANGE)
    box(ax, 23, yb, 19, h, "LLM writes\nprinciples from scratch", ORANGE, ORANGE_BG)
    box(ax, 47, yb, 19, h, "Keep the\nbest 10", ORANGE, ORANGE_BG)
    box(ax, 71, yb, 17, h, "\"Select the response\nthat prioritizes\nrules\" …", ORANGE, "white", size=8.5)

    arrow(ax, (18, 25), (23, yt + h / 2), rad=-0.2)
    arrow(ax, (18, 17), (23, yb + h / 2), rad=0.2)
    for y, c in ((yt + h / 2, BLUE), (yb + h / 2, ORANGE)):
        arrow(ax, (42, y), (47, y), color=c)
        arrow(ax, (66, y), (71, y), color=c)
    arrow(ax, (88, yt + h / 2), (93, 24), color=BLUE, rad=-0.15)
    arrow(ax, (88, yb + h / 2), (93, 16), color=ORANGE, rad=0.15)

    # test
    box(ax, 93, 8, 19, 24, "", INK, "white")
    ax.text(102.5, 28.5, "Same held-out test", ha="center", va="center", fontsize=10, fontweight="bold", color=INK)
    ax.text(102.5, 23.5, "Which output best\npredicts the model\non new dilemmas?", ha="center", va="center",
            fontsize=8.5, color=INK2, linespacing=1.3)
    ax.text(102.5, 14, verdict, ha="center", va="center", fontsize=10, fontweight="bold",
            color=BLUE, linespacing=1.3)

    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"fig0_method_vs_icai.{ext}", dpi=200, bbox_inches="tight")
    print("wrote fig0_method_vs_icai;", verdict.replace("\n", " "))


if __name__ == "__main__":
    main()
