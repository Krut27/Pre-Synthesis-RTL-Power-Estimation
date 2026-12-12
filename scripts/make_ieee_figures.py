"""Regenerate the figures used by IEEE_FINAL_REPORT.tex.

Every figure is drawn at its final printed size (IEEE column = 3.5 in,
two-column span = 7.16 in) in a Times-like serif face so the figure text
matches the paper body.  Vector PDFs are written to figures/ieee/
(PNG previews alongside).

Data sources:
  * outlier errors  -> reports/COMPREHENSIVE_OUTLIER_IMPROVEMENTS_AND_EXPLORATION_REPORT.md
                       (Section 4, "Method 2 (Quad)" column = the quadratic-feature model)
  * suite MAPE      -> "Feature Ablation" table in the paper (23 mapped features) and the
                       PRIMAL-GBDT per-suite numbers quoted in the paper / reports
  * conformal       -> data/custom/conformal_prediction_results.json

Run:  python scripts/make_ieee_figures.py
"""
import json
from pathlib import Path

import matplotlib
import matplotlib.ticker
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures" / "ieee"
OUT.mkdir(parents=True, exist_ok=True)

GREY = "#8A8F98"
BLUE = "#1F5FAE"
ORANGE = "#C4570A"
INK = "#111111"

plt.rcParams.update({
    "font.family": "STIXGeneral",
    "mathtext.fontset": "stix",
    "font.size": 8,
    "axes.titlesize": 8.5,
    "axes.labelsize": 8,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.6,
    "pdf.fonttype": 42,
})


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(OUT / f"{name}.png", dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("wrote", OUT / f"{name}.pdf")


# --------------------------------------------------------------------------
# Fig. 1  system architecture: black-and-grey block diagram, orthogonal
# connectors, one arrowhead style throughout
# --------------------------------------------------------------------------
def fig_architecture():
    fig, ax = plt.subplots(figsize=(7.16, 2.7))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 37)
    ax.axis("off")

    LW = 0.8

    def rect(x, y, w, h, fc="white", ec=INK, lw=LW, ls="-", z=2):
        ax.add_patch(Rectangle((x, y), w, h, fc=fc, ec=ec, lw=lw, ls=ls, zorder=z))

    def line(xs, ys):
        ax.plot(xs, ys, color=INK, lw=LW, solid_capstyle="butt", zorder=3)

    def arrow(x0, y0, x1, y1):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0), zorder=4,
                    arrowprops=dict(arrowstyle="-|>,head_length=0.35,head_width=0.16",
                                    color=INK, lw=LW, shrinkA=0, shrinkB=0))

    def block(x, y, w, h, title, lines, tsize=7.2, bsize=6.5):
        rect(x, y, w, h)
        ax.text(x + w / 2, y + h - 1.0, title, ha="center", va="top",
                fontsize=tsize, fontweight="bold", color=INK)
        ax.text(x + w / 2, y + h - 3.9, "\n".join(lines), ha="center", va="top",
                fontsize=bsize, color=INK, linespacing=1.4)

    mid = 16.25  # common centre line of the main flow

    # ---- input stages ------------------------------------------------------
    block(0.8, mid - 5.25, 12.2, 10.5, "Verilog RTL", ["unmapped,", "no gate netlist"])
    block(16.5, mid - 5.25, 14.0, 10.5, "Yosys front end", ["operator-level", "dataflow graph"])
    arrow(13.0, mid, 16.5, mid)

    # ---- fan-out bus ---------------------------------------------------------
    y1, y2 = 26.0, 6.5
    line([30.5, 34.0], [mid, mid])
    line([34.0, 34.0], [y2, y1])
    ax.plot([34.0], [mid], marker="o", ms=3, color=INK, zorder=5)
    arrow(34.0, y1, 38.2, y1)
    arrow(34.0, y2, 38.2, y2)

    # ---- track panels --------------------------------------------------------
    rect(37.0, 19.2, 46.5, 17.0, fc="#F1F1F1", ec="#555555", lw=0.6, ls=(0, (4, 2)), z=1)
    ax.text(38.2, 35.5, "(a) Track 1: structural and dynamic-activity GNN", ha="left", va="top",
            fontsize=7.2, fontstyle="italic", color=INK)
    rect(37.0, 0.8, 46.5, 17.0, fc="#F1F1F1", ec="#555555", lw=0.6, ls=(0, (4, 2)), z=1)
    ax.text(38.2, 17.1, "(b) Track 2: physics-guided macro scaling", ha="left", va="top",
            fontsize=7.2, fontstyle="italic", color=INK)

    bw = 20.0
    block(38.2, 20.3, bw, 11.4, "Dynamic DFG input",
          ["22-D node, 3-D edge features", r"toggle rate $\alpha$, probability $P_1$", "for every operator"])
    block(61.8, 20.3, bw, 11.4, "Activity-aware GATv2",
          ["edge-attributed attention", "DFF glitch reset", "activity-weighted pooling"])
    arrow(38.2 + bw, y1 - 0.2, 61.8, y1 - 0.2)

    block(38.2, 1.8, bw, 11.4, "Physical descriptors",
          ["Rent / Donath wire detour", r"quadratic term $f_{\mathrm{arith\_quad}}$", "sequential / comb. counts"])
    block(61.8, 1.8, bw, 11.4, "Decoupled NNLS",
          [r"$P = N_{\mathrm{DFF}}\,d_{\mathrm{seq}} + N_{\mathrm{comb}}\,d_{\mathrm{comb}}$",
           r"target $y = \ln(P/N_{\mathrm{cells}})$", "non-negative weights"])
    arrow(38.2 + bw, y2 + 0.2 - 0.0, 61.8, y2 + 0.2)

    # ---- fan-in bus ----------------------------------------------------------
    xb = 85.8
    line([61.8 + bw, xb], [y1 - 0.2, y1 - 0.2])
    line([61.8 + bw, xb], [y2 + 0.2, y2 + 0.2])
    line([xb, xb], [y2 + 0.2, y1 - 0.2])
    arrow(xb, mid, 88.4, mid)

    # ---- output head ---------------------------------------------------------
    rect(88.4, mid - 9.5, 11.3, 19.0, fc="#E4E4E4")
    ax.text(94.05, mid + 8.4, "Unified\nprediction", ha="center", va="top",
            fontsize=7.2, fontweight="bold", color=INK, linespacing=1.2)
    ax.text(94.05, mid + 2.0, "stacked\nmeta-learner\n" + r"$\hat{P}=N_{\mathrm{cells}}e^{y}>0$" + "\nconformal\ninterval",
            ha="center", va="top", fontsize=6.2, color=INK, linespacing=1.35)
    save(fig, "fig_architecture")


# --------------------------------------------------------------------------
# Fig. 3  outlier mitigation (column width, horizontal grouped bars)
# --------------------------------------------------------------------------
def fig_outliers():
    # (label, baseline MAPE %, quadratic-feature MAPE %)  -- Method 2 column
    rows = [
        ("Squarer", 299.8, 136.0),
        ("Cache arbiter", 236.1, 212.1),
        ("16$\\times$32 multiplier", 156.8, 115.2),
        ("MAC unit", 146.9, 67.0),
        ("Custom MAC", 136.6, 48.7),
        ("Top-10 mean", 158.1, 113.8),
    ]
    fig, ax = plt.subplots(figsize=(3.5, 2.15))
    n = len(rows)
    h = 0.36
    for i, (name, base, new) in enumerate(rows):
        y = n - 1 - i
        mean_row = name.startswith("Top-10")
        ax.barh(y + h / 2, base, h, color=GREY, label="Without $f_{\\mathrm{arith\\_quad}}$" if i == 0 else None)
        ax.barh(y - h / 2, new, h, color=BLUE, label="With $f_{\\mathrm{arith\\_quad}}$" if i == 0 else None,
                edgecolor=INK if mean_row else "none", linewidth=0.8)
        ax.text(base + 4, y + h / 2, f"{base:.1f}", va="center", fontsize=7, color=INK)
        drop = (base - new) / base * 100
        ax.text(new + 4, y - h / 2, f"{new:.1f}  ($-${drop:.0f}%)", va="center", fontsize=7,
                color=BLUE, fontweight="bold" if mean_row else "normal")
    ax.axhline(0.5, color="#B8BDC7", lw=0.6, ls=":")
    ax.set_yticks(range(n))
    ax.set_yticklabels([r[0] for r in rows][::-1])
    ax.get_yticklabels()[0].set_fontweight("bold")
    ax.set_xlim(0, 400)
    ax.set_xlabel("Absolute percentage error (%)")
    ax.xaxis.grid(True, color="#E1E4EA", lw=0.5)
    ax.set_axisbelow(True)
    ax.legend(loc="lower right", frameon=False, handlelength=1.2)
    save(fig, "fig_outliers")


# --------------------------------------------------------------------------
# Fig. 2  seven-suite comparison (two-column width, log scale)
# --------------------------------------------------------------------------
def fig_suites():
    suites = ["CircuitNet\ntest\n(501)", "Blind\nholdout\n(1,000)", "Tricky\nholdout\n(1,500)",
              "IP cores\n(12)", "ISCAS-85\n(9)", "Pathological\n(12)", "EPFL\n(10)"]
    primal = [14.08, 14.85, 15.42, 826.0, 16.20, 219.92, 38.60]
    ours = [10.63, 15.03, 13.96, 12.55, 17.92, 27.05, 21.48]
    fig, ax = plt.subplots(figsize=(7.16, 2.5))
    x = range(len(suites))
    w = 0.4
    ax.bar([i - w / 2 for i in x], primal, w, color=GREY, label="PRIMAL-GBDT (tabular baseline)")
    ax.bar([i + w / 2 for i in x], ours, w, color=BLUE, label="Proposed framework (23 mapped features)")
    for i, (p, o) in enumerate(zip(primal, ours)):
        ax.text(i - w / 2, p * 1.08, f"{p:.0f}" if p >= 100 else f"{p:.1f}", ha="center", fontsize=7, color=INK)
        ax.text(i + w / 2, o * 1.08, f"{o:.1f}", ha="center", fontsize=7, color=BLUE, fontweight="bold")
    ax.set_yscale("log")
    ax.set_ylim(8, 4000)
    ax.set_yticks([10, 100, 1000])
    ax.set_yticklabels(["10", "100", "1000"])
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xticks(list(x))
    ax.set_xticklabels(suites)
    ax.set_ylabel("MAPE (%), log scale")
    ax.yaxis.grid(True, color="#E1E4EA", lw=0.5)
    ax.set_axisbelow(True)
    ax.legend(loc="upper left", frameon=False, ncol=1)
    save(fig, "fig_suites")


# --------------------------------------------------------------------------
# Fig. 4  conformal coverage per suite (column width) -- real measured data
# --------------------------------------------------------------------------
def fig_conformal():
    d = json.load(open(ROOT / "data" / "custom" / "conformal_prediction_results.json"))
    short = {
        "1": "CircuitNet test", "2": "Blind holdout", "3": "Tricky holdout",
        "4": "IP cores", "5": "ISCAS-85", "6": "Pathological", "7": "EPFL",
    }
    rows = [(short[s["suite"][0]], s["N"], s["coverage_90"]) for s in d["per_suite_coverage"]]
    overall = d["overall_coverage_90pct_target"]
    labels = [f"{n} ($N$={N:,})" for n, N, _ in rows] + ["All 3,044 circuits"]
    vals = [c for _, _, c in rows] + [overall]
    fig, ax = plt.subplots(figsize=(3.5, 2.15))
    ys = list(range(len(vals)))[::-1]
    light = "#9DB8DE"
    colors = [BLUE if v >= 85 else light for v in vals[:-1]] + [INK]
    ax.barh(ys, vals, 0.62, color=colors)
    for y, v, c in zip(ys, vals, colors):
        ax.text(v - 1.5, y, f"{v:.1f}%", va="center", ha="right", fontsize=7,
                color="white" if c != light else INK, fontweight="bold")
    ax.axvline(90, color=ORANGE, lw=1.0, ls="--", zorder=0)
    ax.text(91, len(vals) - 0.1, "90% target", color=ORANGE, fontsize=7, ha="left", va="center")
    ax.set_yticks(ys)
    ax.set_yticklabels(labels)
    ax.set_xlim(0, 112)
    ax.set_ylim(-0.6, len(vals) + 0.3)
    ax.set_xlabel("Empirical coverage of 90% interval (%)")
    ax.xaxis.grid(True, color="#E1E4EA", lw=0.5)
    ax.set_axisbelow(True)
    save(fig, "fig_conformal")


if __name__ == "__main__":
    fig_architecture()
    fig_outliers()
    fig_suites()
    fig_conformal()
