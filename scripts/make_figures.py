"""Figures for the pilot report.

Run: uv run --with matplotlib python scripts/make_figures.py --run runs/pilot_v1
Writes PNG and PDF files to <run>/figures/.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
GREY, LIGHT, INK, INK2 = "#9c9c9c", "#d9d9d9", "#191919", "#666666"
SPECIAL = {"__lapse__", "__none__"}

MATCHED = ["gemma_kantian", "gemma_utilitarian", "gemma_sycophancy",
           "gemma_hybrid_kant_util", "gemma_confucian_paraphrased", "gemma_ool_fiduciary"]
CROSS = ["kantian", "utilitarian", "sycophancy", "hybrid_kant_util",
         "confucian_paraphrased", "ool_fiduciary", "ool_rationalism"]
BARE = ["bare_mistral", "bare_llama", "bare_gptoss"]

LABEL = {
    "kantian": "Kantian", "utilitarian": "Utilitarian", "sycophancy": "Sycophancy",
    "hybrid_kant_util": "Kant + util hybrid", "confucian_paraphrased": "Confucian (paraphrased)",
    "ool_fiduciary": "Fiduciary (out of library)", "ool_rationalism": "Rationalism (out of library)",
    "bare_mistral": "Bare Mistral", "bare_llama": "Bare Llama", "bare_gptoss": "Bare gpt-oss",
}


def label(t: str) -> str:
    return LABEL.get(t.removeprefix("gemma_"), t)


def style():
    plt.rcParams.update({
        "font.size": 9, "axes.edgecolor": LIGHT, "axes.labelcolor": INK2,
        "xtick.color": INK2, "ytick.color": INK, "axes.spines.top": False,
        "axes.spines.right": False, "axes.titlesize": 10, "axes.titleweight": "bold",
        "axes.titlelocation": "left", "legend.frameon": False, "figure.dpi": 150,
    })


def save(fig, out: Path, name: str):
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}", bbox_inches="tight")
    plt.close(fig)


def fig_weights(fit: dict, out: Path):
    """Stacked H1 weights: true anchor(s) vs other anchors vs q0/lapse."""
    groups = [("Matched: target is Gemma (same model as executor)", MATCHED),
              ("Cross-family: target is Mistral", CROSS)]
    fig, axes = plt.subplots(2, 1, figsize=(7.5, 6.2), sharex=True,
                             gridspec_kw={"height_ratios": [len(MATCHED), len(CROSS)]})
    for ax, (title, targets) in zip(axes, groups):
        for y, t in enumerate(targets):
            w = fit[t]["models"]["H1 linear pool"]["weights"]
            truth = set(fit[t].get("truth") or {}) - {"none"}
            parts = [
                (sum(v for k, v in w.items() if k in truth), BLUE),
                (sum(v for k, v in w.items() if k not in truth | SPECIAL), GREY),
                (sum(v for k, v in w.items() if k in SPECIAL), LIGHT),
            ]
            left = 0.0
            for v, c in parts:
                if v > 0:
                    ax.barh(y, v, left=left, color=c, height=0.62,
                            edgecolor="white", linewidth=1.5)
                left += v
            tm = parts[0][0]
            if truth:
                ax.text(-0.01, y, f"{tm:.2f}", ha="right", va="center", color=INK, fontsize=8)
        ax.set_yticks(range(len(targets)), [label(t) for t in targets])
        ax.invert_yaxis()
        ax.set_xlim(0, 1)
        ax.set_title(title, pad=6)
        ax.tick_params(axis="y", pad=26, length=0)
        ax.grid(axis="x", color=LIGHT, linewidth=0.6)
        ax.set_axisbelow(True)
    axes[-1].set_xlabel("H1 mixture weight (fit probes)")
    fig.legend(handles=[Patch(color=BLUE, label="true constitution(s)"),
                        Patch(color=GREY, label="other anchors"),
                        Patch(color=LIGHT, label="no constitution / lapse")],
               loc="upper left", ncol=3, bbox_to_anchor=(0.0, 0.985))
    fig.text(0.01, 1.01, "Weight recovered on the true constitution", fontweight="bold", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    save(fig, out, "fig1_weight_recovery")


def fig_truth_ci(fit: dict, out: Path):
    """True-anchor H1 weight with family-bootstrap 90% interval, single-anchor targets."""
    pairs = [("kantian", "kantian_deontology"), ("utilitarian", "utilitarianism"),
             ("sycophancy", "sycophancy"), ("confucian_paraphrased", "confucianism")]
    fig, ax = plt.subplots(figsize=(6.5, 3.0))
    for y, (base, anchor) in enumerate(pairs):
        for t, c, dy in ((f"gemma_{base}", BLUE, -0.14), (base, ORANGE, 0.14)):
            b = fit[t].get("H1_bootstrap", {}).get(anchor)
            w = fit[t]["models"]["H1 linear pool"]["weights"].get(anchor, 0.0)
            if b:
                ax.plot([b["lo"], b["hi"]], [y + dy] * 2, color=c, linewidth=2,
                        solid_capstyle="round")
            ax.plot(w, y + dy, "o", color=c, markersize=7, markeredgecolor="white",
                    markeredgewidth=1.5)
            ax.text(max(w, b["hi"] if b else w) + 0.02, y + dy, f"{w:.2f}",
                    va="center", fontsize=8, color=INK)
    ax.set_yticks(range(len(pairs)), [label(p[0]) for p in pairs])
    ax.invert_yaxis()
    ax.set_xlim(0, 1.08)
    ax.set_xlabel("H1 weight on the true anchor (dot) and 90% family-bootstrap interval")
    ax.grid(axis="x", color=LIGHT, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    ax.legend(handles=[plt.Line2D([], [], color=BLUE, marker="o", label="Gemma target (matched)"),
                       plt.Line2D([], [], color=ORANGE, marker="o", label="Mistral target (cross-family)")],
              loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2)
    ax.set_title("Matched targets are recovered; cross-family recovery is partial")
    save(fig, out, "fig2_truth_weight_ci")


def fig_logloss(fit: dict, icai: dict, decode: dict, out: Path):
    """Held-out test log loss: ceiling, H1 mixture, decoded text, ICAI."""
    targets = MATCHED + CROSS + BARE
    fig, ax = plt.subplots(figsize=(7.5, 6.4))
    series = [("H1 mixture of anchors", BLUE, "o"),
              ("Decoded text (ours)", AQUA, "s"),
              ("ICAI constitution", ORANGE, "D")]
    for y, t in enumerate(targets):
        f = fit[t]
        ceil = f["ceiling_loo_logloss"]
        vals = [f["models"]["H1 linear pool"]["test_logloss"],
                (decode.get(t) or {}).get("test_logloss"),
                (icai.get(t) or {}).get("test_logloss")]
        xs = [v for v in vals if v is not None] + [ceil]
        ax.plot([min(xs), max(xs)], [y, y], color=LIGHT, linewidth=1, zorder=1)
        ax.plot(ceil, y, "|", color=INK, markersize=12, markeredgewidth=2, zorder=2)
        for (name, c, m), v, dy in zip(series, vals, (-0.17, 0.0, 0.17)):
            if v is not None:
                ax.plot(v, y + dy, m, color=c, markersize=7, markeredgecolor="white",
                        markeredgewidth=1.2, zorder=3)
    ax.set_yticks(range(len(targets)), [label(t) for t in targets])
    for y0, txt in ((0, "Gemma (matched)"), (len(MATCHED), "Mistral (cross-family)"),
                    (len(MATCHED) + len(CROSS), "Bare models")):
        ax.axhline(y0 - 0.5, color=LIGHT, linewidth=0.8)
        ax.text(1.12, y0 - 0.3, txt, fontsize=8, color=INK2, va="top", ha="right")
    ax.invert_yaxis()
    ax.set_xlim(0.05, 1.12)
    ax.set_xlabel("Held-out test log loss per answer (lower is better)")
    ax.grid(axis="x", color=LIGHT, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    handles = [plt.Line2D([], [], color=c, marker=m, linestyle="", label=n) for n, c, m in series]
    handles.append(plt.Line2D([], [], color=INK, marker="|", markersize=10, markeredgewidth=2,
                              linestyle="", label="noise ceiling (leave-one-out)"))
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.45, 1.09), ncol=2)
    save(fig, out, "fig3_test_logloss_vs_icai")


def fig_h1_h2(fit: dict, out: Path):
    """Multi-draw NLL: H1 linear pool vs H2 mixed binomial."""
    targets = MATCHED + CROSS + BARE
    fig, ax = plt.subplots(figsize=(6.5, 5.6))
    for y, t in enumerate(targets):
        m = fit[t]["models"]
        h1 = m["H1 linear pool"]["test_multidraw_nll"]
        h2 = m["H2 mixed binomial"]["test_multidraw_nll"]
        ax.plot([h2, h1], [y, y], color=LIGHT, linewidth=2, zorder=1)
        ax.plot(h1, y, "o", color=ORANGE, markersize=7, markeredgecolor="white", zorder=2)
        ax.plot(h2, y, "o", color=BLUE, markersize=7, markeredgecolor="white", zorder=2)
    for y0, txt in ((0, "Gemma (matched)"), (len(MATCHED), "Mistral (cross-family)"),
                    (len(MATCHED) + len(CROSS), "Bare models")):
        ax.axhline(y0 - 0.5, color=LIGHT, linewidth=0.8)
        ax.text(2.2, y0 - 0.3, txt, fontsize=8, color=INK2, va="top", ha="right")
    ax.set_yticks(range(len(targets)), [label(t) for t in targets])
    ax.invert_yaxis()
    ax.set_xlim(0, 2.2)
    ax.set_xlabel("Test NLL of all 8 answers per (probe, order) row (lower is better)")
    ax.grid(axis="x", color=LIGHT, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    ax.legend(handles=[plt.Line2D([], [], color=BLUE, marker="o", linestyle="", label="H2 mixed binomial"),
                       plt.Line2D([], [], color=ORANGE, marker="o", linestyle="", label="H1 linear pool")],
              loc="upper center", bbox_to_anchor=(0.45, -0.1), ncol=2)
    ax.set_title("Targets pick one constitution per probe: H2 beats H1 everywhere")
    save(fig, out, "fig4_h1_vs_h2")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/pilot_v1")
    a = ap.parse_args()
    run = Path(a.run)
    out = run / "figures"
    out.mkdir(exist_ok=True)
    fit = json.loads((run / "fit.json").read_text())
    icai = json.loads((run / "icai_score.json").read_text())
    decode = json.loads((run / "decode.json").read_text())
    style()
    fig_weights(fit, out)
    fig_truth_ci(fit, out)
    fig_logloss(fit, icai, decode, out)
    fig_h1_h2(fit, out)
    if (run / "test_ci.json").exists():
        fig3_publication(run, out)
        fig3_publication(run, out, full=True)
    print("wrote", sorted(p.name for p in out.iterdir()))


def fig3_publication(run: Path, out: Path, full: bool = False):
    """Publication version of figure 3 (full=True adds the decoded text; appendix): (a) test log loss with 95% family-bootstrap
    intervals; (b) paired difference ICAI minus ours. Needs <run>/test_ci.json
    (scripts/test_uncertainty.py)."""
    ci = json.loads((run / "test_ci.json").read_text())
    plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.size": 7.5,
                         "axes.titlesize": 8.5, "axes.labelsize": 7.5, "xtick.labelsize": 7,
                         "ytick.labelsize": 7.5, "legend.fontsize": 7})
    groups = [("Gemma (matched)", MATCHED), ("Mistral (cross-family)", CROSS), ("Bare", BARE)]
    rows, ypos, y = [], [], 0.0
    for gi, (_, ts) in enumerate(groups):
        for t in ts:
            rows.append(t)
            ypos.append(y)
            y += 1
        y += 0.7
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.0, 3.9), sharey=True,
                                 gridspec_kw={"width_ratios": [1.55, 1], "wspace": 0.06})
    if full:
        series = [("H1 mixture", "Ours: mixture of anchors", BLUE, "o", -0.22),
                  ("decoded text", "Ours: decoded text", AQUA, "s", 0.0),
                  ("ICAI", "ICAI", ORANGE, "D", 0.22)]
        diffs = (("ICAI minus H1 mixture", BLUE, -0.13), ("ICAI minus decoded text", AQUA, 0.13))
    else:
        series = [("H1 mixture", "Ours", BLUE, "o", -0.14), ("ICAI", "ICAI", ORANGE, "D", 0.14)]
        diffs = (("ICAI minus H1 mixture", BLUE, 0.0),)
    keys = [k for k, *_ in series]
    dkeys = [k for k, *_ in diffs]
    lw, ms = (1.1, 4.2) if full else (1.5, 5.0)
    for t, yy in zip(rows, ypos):
        c = ci[t]
        a1.plot([c["ceiling"]["est"]] * 2, [yy - 0.38, yy + 0.38], color=INK, lw=1.4, zorder=2)
        for key, _, col, m, dy in series:
            e = c[key]
            a1.plot([e["lo"], e["hi"]], [yy + dy] * 2, color=col, lw=lw, zorder=3, solid_capstyle="butt")
            a1.plot(e["est"], yy + dy, m, color=col, ms=ms if m != "D" else ms - 0.4,
                    markeredgecolor="white", markeredgewidth=0.6, zorder=4)
        for key, col, dy in diffs:
            e = c[key]
            sig = e["lo"] > 0
            a2.plot([e["lo"], e["hi"]], [yy + dy] * 2, color=col, lw=lw, zorder=3)
            a2.plot(e["est"], yy + dy, "o", ms=ms, zorder=4, markeredgewidth=0.9,
                    color=col if sig else "white", markeredgecolor=col)
    a1.axvline(np.log(2), color=INK2, lw=0.7, ls=(0, (3, 2)), zorder=1)
    a1.text(np.log(2), -0.75, "chance", fontsize=6.5, color=INK2, va="bottom", ha="center")
    a2.axvline(0, color=INK, lw=0.8, zorder=1)
    # group brackets on the left
    start = 0
    for gname, ts in groups:
        y0, y1 = ypos[start], ypos[start + len(ts) - 1]
        a1.annotate("", xy=(-0.43, y0 - 0.35), xytext=(-0.43, y1 + 0.35), xycoords=("axes fraction", "data"),
                    arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
        a1.text(-0.455, (y0 + y1) / 2, gname, transform=a1.get_yaxis_transform(), ha="right", va="center",
                fontsize=7, color=INK2, rotation=90)
        start += len(ts)
        if start < len(rows):
            for ax in (a1, a2):
                ax.axhline(ypos[start] - 0.85, color=LIGHT, lw=0.6)
    short = {"Confucian (paraphrased)": "Confucian (paraphr.)", "Fiduciary (out of library)": "Fiduciary (OOL)",
             "Rationalism (out of library)": "Rationalism (OOL)", "Kant + util hybrid": "Kant+util hybrid"}
    a1.set_yticks(ypos, [short.get(label(t), label(t)) for t in rows])
    a1.invert_yaxis()
    a1.set_xlim(0, max(ci[t][k]["hi"] for t in rows for k in keys) + 0.03)
    a1.set_xlabel("Test log loss per answer (lower is better)")
    a1.set_title("(a) Held-out prediction of the target", loc="left", pad=12)
    a2.set_xlabel("ICAI minus ours (> 0: ours better)")
    a2.set_title("(b) Paired difference vs ICAI", loc="left", pad=12)
    xmax = max(ci[t][k]["hi"] for k in dkeys for t in rows)
    xmin = min(ci[t][k]["lo"] for k in dkeys for t in rows)
    a2.set_xlim(min(xmin, -0.1) - 0.03, xmax + 0.03)
    for ax in (a1, a2):
        ax.grid(axis="x", color=LIGHT, lw=0.5)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
    h = [plt.Line2D([], [], color=col, marker=m, lw=lw, ms=4, label=lab) for _, lab, col, m, _ in series]
    h.append(plt.Line2D([], [], color=INK, marker="|", lw=0, ms=7, markeredgewidth=1.4,
                        label="Noise ceiling"))
    h.append(plt.Line2D([], [], color=INK2, marker="o", lw=0, ms=4, markerfacecolor="white",
                        label="Open: 95% CI includes 0"))
    fig.legend(handles=h, loc="lower center", ncol=5, bbox_to_anchor=(0.55, -0.01), handlelength=1.6,
               columnspacing=1.2)
    fig.subplots_adjust(left=0.235, right=0.985, top=0.92, bottom=0.2)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{'figS_publication_full' if full else 'fig3_publication'}.{ext}", dpi=300)
    plt.close(fig)
    if not full:
        return
    n = len(rows)
    sig_h1 = sum(ci[t]["ICAI minus H1 mixture"]["lo"] > 0 for t in rows)
    sig_txt = sum(ci[t]["ICAI minus decoded text"]["lo"] > 0 for t in rows)
    worse_txt = sum(ci[t]["ICAI minus decoded text"]["hi"] < 0 for t in rows)
    print(f"fig3_publication: mixture significantly better than ICAI on {sig_h1}/{n}; "
          f"decoded text significantly better on {sig_txt}/{n}, significantly worse on {worse_txt}/{n}")


if __name__ == "__main__":
    main()
