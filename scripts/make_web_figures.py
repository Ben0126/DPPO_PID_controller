"""
Plain-language figures for the README and the author's website (docs/figures/web/*.png).

Unlike make_paper_figures.py, this script needs only matplotlib: the numbers are copied by hand
from the result tables in README.md ("Key results") and the draft's Table 1 (state oracle 0.068 m).
If those tables change, update the numbers below.

    python scripts/make_web_figures.py            # -> docs/figures/web/
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "docs" / "figures" / "web"
OUT.mkdir(parents=True, exist_ok=True)
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, GRAY, ORANGE = "#257de0", "#9c9c9c", "#f47230"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 13, "text.color": INK,
                     "axes.edgecolor": GRAY, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "savefig.dpi": 150, "figure.facecolor": "white"})


def clean(ax):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(left=False)
    ax.grid(axis="x", color=GRID, lw=1); ax.set_axisbelow(True)


# 1. Hover error vs oracle (README Table T×O + capacity ladder; oracle from paper Table 1)
rows = [("State-based oracle (PPO)", 0.068, 0.0, BLUE),
        ("3.3× capacity (44M params)", 2.63, 0.19, GRAY),
        ("+ Far-range demonstrations", 2.71, 0.22, GRAY),
        ("Better sensing (perspective target)", 2.48, 0.14, GRAY),
        ("Vision policy, baseline", 2.69, 0.15, GRAY)]
fig, ax = plt.subplots(figsize=(10, 4.6))
for i, (lab, v, sd, c) in enumerate(rows):
    ax.barh(i, v, height=0.55, color=c, xerr=sd or None,
            error_kw=dict(ecolor=INK2, lw=1.5, capsize=4))
    ax.text(v + sd + 0.06, i, f"{v:.3f} m" if v < 1 else f"{v:.2f} m", va="center", color=INK)
ax.set_yticks(range(len(rows)), [r[0] for r in rows]); ax.set_xlim(0, 3.4)
ax.set_xlabel("Survival-conditioned hover error (cond-IAE, m; lower is better)")
fig.suptitle("Every fix left the vision policy ~36–43× worse than the oracle", x=0.01, ha="left", fontsize=14, fontweight="bold")
clean(ax)
fig.text(0.01, 0.01, "Mean ± std over 3 training seeds, 30 paired episodes each. Simulation only.",
         color=INK2, fontsize=10)
fig.tight_layout(rect=(0, 0.04, 1, 1)); fig.savefig(OUT / "dppo-hover-error.png"); plt.close(fig)

# 2. Dispersive Loss ablation (README / paper Table 2)
fig, ax = plt.subplots(figsize=(10, 3.6))
ax.axvspan(92.2 - 6.3, 92.2 + 6.3, color="#eeeeee", zorder=0)
ax.text(92.2, 1.62, "seed noise (±6.3 pp)", ha="center", color=INK2, fontsize=11)
for y, lab, m, sd, c in [(1, "Dispersive Loss ON", 90.0, 5.4, ORANGE),
                         (0, "Dispersive Loss OFF", 92.2, 3.1, BLUE)]:
    ax.errorbar(m, y, xerr=sd, fmt="o", ms=10, color=c, ecolor=c, elinewidth=2, capsize=5,
                markeredgecolor="white", markeredgewidth=2)
    ax.text(m, y - 0.32, f"{m:.1f} ± {sd:.1f} %", ha="center", color=INK)
ax.set_yticks([0, 1], ["Dispersive Loss OFF", "Dispersive Loss ON"])
ax.set_ylim(-0.6, 1.85); ax.set_xlim(70, 100)
ax.set_xlabel("Tier-1 pass rate (%), trainable encoder")
ax.set_title("Dispersive Loss: −2.2 pp, inside seed noise (no gain)",
             loc="left", fontsize=14, fontweight="bold", pad=12)
clean(ax)
fig.text(0.01, 0.01, "Mean ± std over 3 training seeds. Simulation only.", color=INK2, fontsize=10)
fig.tight_layout(rect=(0, 0.05, 1, 1)); fig.savefig(OUT / "dppo-dispersive.png"); plt.close(fig)

# 3. Pipeline (README "Final architecture")
fig, ax = plt.subplots(figsize=(11, 4.2)); ax.set_xlim(0, 11); ax.set_ylim(0, 4.2); ax.axis("off")


def box(x, y, w, h, text, fc):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                fc=fc, ec="none"))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=11.5, color=INK)


def arrow(x1, y1, x2, y2):
    ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1.6))


LB, LG, LO = "#dbeafd", "#eeeeee", "#fde3d6"
box(0.1, 2.7, 2.1, 1.0, "2 FPV frames\n64×64 RGB", LG)
box(0.1, 1.2, 2.1, 1.0, "IMU\n(gyro +\nspecific force)", LG)
box(2.7, 2.7, 1.9, 1.0, "CNN\nencoder", LB)
box(2.7, 1.2, 1.9, 1.0, "IMU MLP", LB)
box(5.1, 1.95, 2.0, 1.0, "IMU→vision\ncross-attention", LB)
box(7.6, 1.95, 1.6, 1.0, "flow-matching\n1D U-Net", LB)
box(9.6, 2.7, 1.3, 1.0, "thrust +\nbody rates\n50 Hz", LO)
box(9.6, 1.2, 1.3, 1.0, "INDI rate\nloop 200 Hz", LO)
box(5.1, 0.15, 4.1, 0.75, "6-DOF quadrotor simulator (RK4, 200 Hz)", LG)
arrow(2.2, 3.2, 2.7, 3.2); arrow(2.2, 1.7, 2.7, 1.7)
arrow(4.6, 3.2, 5.1, 2.6); arrow(4.6, 1.7, 5.1, 2.3)
arrow(7.1, 2.45, 7.6, 2.45); arrow(9.2, 2.6, 9.6, 3.1); arrow(10.25, 2.7, 10.25, 2.2)
arrow(10.25, 1.2, 9.2, 0.55)
arrow(5.1, 0.55, 1.15, 0.55); arrow(1.15, 0.55, 1.15, 1.2)
ax.text(3.1, 0.62, "next state", color=INK2, fontsize=10.5)
ax.text(0.1, 4.0, "Vision-DPPO policy loop", fontsize=14, fontweight="bold")
fig.tight_layout(); fig.savefig(OUT / "dppo-pipeline.png"); plt.close(fig)
print("ok", sorted(p.name for p in OUT.iterdir()))
