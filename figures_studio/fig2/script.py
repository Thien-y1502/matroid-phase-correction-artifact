import pathlib, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, LogLocator
import numpy as np
import pandas as pd
from scipy.stats import beta

sys.path.insert(0, r"<LOCAL_WORKSPACE_REDACTED>")
from q1_figure_kit import OI, apply_style, export_figure, ortho_callout, style_axes

DATA_DIR = pathlib.Path(r"<LOCAL_WORKSPACE_REDACTED>")
OUT_BASE = pathlib.Path(r"<LOCAL_WORKSPACE_REDACTED>")
OVERLEAF = pathlib.Path(r"<LOCAL_WORKSPACE_REDACTED>")

PROPOSED = "Slater_plus_mod3"
COMPILED = "conditional_DPP_compiled"
SIGNED = "signed_Slater"
ARITHMETIC = "conditional_DPP_integer_arithmetic"
PRIMARY = [PROPOSED, COMPILED, SIGNED]
POSITIVE = [PROPOSED, COMPILED]

STYLES = {
    PROPOSED: {"label": "Slater + mod-3", "color": OI["blue"], "marker": "o"},
    COMPILED: {"label": "Conditional DPP (compiled)", "color": OI["green"], "marker": "s"},
    SIGNED: {"label": "Signed Slater (negative control)", "color": OI["orange"], "marker": "D"},
    ARITHMETIC: {"label": "DPP arithmetic (finite)", "color": OI["purple"], "marker": "^"},
}

INSTANCE_LABELS = {
    "rank1_opposite": "Rank-1 pair",
    "rank1_triplet": "Rank-1 triplet",
    "triangle": "Triangle",
    "rank2_parallel4": "Parallel pairs",
    "cycle4": "Cycle 4",
    "diamond": "Diamond",
    "k4": "K4",
    "dual_diamond": "Dual diamond",
    "dual_k4": "Dual K4",
    "cycle5": "Cycle 5",
    "fan5": "Fan 5",
    "k5": "K5",
    "loop_coloop": "Loop + coloop",
    "direct_sum": "Direct sum",
    "k4_permuted": "K4, permuted",
    "k4_reoriented": "K4, reoriented",
}

def make_label(instance_id, regime=False, m=None):
    base, weight = instance_id.rsplit("__", 1)
    lbl = INSTANCE_LABELS[base]
    if m is not None:
        lbl += f" ({int(m)})"
    if regime:
        lbl += ", U" if weight == "uniform" else ", W"
    return lbl

def legend_handles(methods, markersize=6.2):
    return [
        Line2D(
            [], [], linestyle="none",
            marker=STYLES[m]["marker"], markersize=markersize,
            markerfacecolor=STYLES[m]["color"], markeredgecolor="white",
            markeredgewidth=0.6, color=STYLES[m]["color"],
            label=STYLES[m]["label"],
        )
        for m in methods
    ]

apply_style(preset="springer_snjnl")
plt.rcParams.update({
    "font.size": 11.2,
    "axes.titlesize": 11.5,
    "axes.labelsize": 11.2,
    "xtick.labelsize": 10.6,
    "ytick.labelsize": 11.0,
    "legend.fontsize": 10.5,
})

scores = pd.read_csv(DATA_DIR / "scores.csv")
case_order = scores["instance_id"].drop_duplicates().tolist()
regimes = ["uniform", "weighted"]
offsets = {PROPOSED: -0.20, COMPILED: 0.0, SIGNED: 0.20}

case_groups = {
    r: [c for c in case_order if c in set(scores.loc[scores.weight_regime == r, "instance_id"])]
    for r in regimes
}

# Taller stacked layout so every single one of the 16 + 8 rows has >= 9.0 pt rendered labels in sn-jnl
fig, axes = plt.subplots(
    2, 1, figsize=(6.3, 8.2),
    gridspec_kw={"height_ratios": [len(case_groups["uniform"]), len(case_groups["weighted"])]},
    sharex=True,
)

for idx, (regime, ax) in enumerate(zip(regimes, axes)):
    cases = case_groups[regime]
    sub = scores.loc[scores.weight_regime == regime]
    row_map = {c: i for i, c in enumerate(cases)}
    for y in range(len(cases)):
        ax.axhline(y, color="#E2E8F0", lw=0.65, zorder=0)
    for method in PRIMARY:
        pts = sub.loc[sub.method == method].copy()
        ys = [row_map[c] + offsets[method] for c in pts.instance_id]
        st = STYLES[method]
        ax.scatter(
            pts.fidelity, ys, s=46, marker=st["marker"], color=st["color"],
            edgecolors="white", linewidths=0.5, zorder=3,
        )
    lbls = [
        make_label(c, m=sub.loc[sub.instance_id == c, "m"].iloc[0])
        for c in cases
    ]
    ax.set_yticks(range(len(cases)))
    ax.set_yticklabels(lbls)
    ax.set_ylim(len(cases) - 0.45, -0.65)
    ax.set_xlim(-0.04, 1.05)
    ax.set_xticks([0.0, 0.25, 0.50, 0.75, 1.0])
    title_txt = "Uniform weights ($n=16$)" if regime == "uniform" else "Nonuniform weights ($n=8$)"
    ax.set_title(f"({chr(97 + idx)}) {title_txt}", loc="left", pad=6)
    style_axes(ax, grid="major")
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0, pad=5)

axes[1].set_xlabel("Coherent fidelity against positive reference")
fig.legend(
    handles=legend_handles(PRIMARY), loc="upper center", bbox_to_anchor=(0.56, 0.992),
    ncol=2, frameon=False, columnspacing=1.2, handletextpad=0.45,
)
fig.subplots_adjust(left=0.33, right=0.97, bottom=0.075, top=0.90, hspace=0.18)

out_dir = OUT_BASE / "fig2"
export_figure(fig, out_dir, "fig2", overleaf_pdf=OVERLEAF / "fig2.pdf", source_csvs=[DATA_DIR / "scores.csv"], preset="springer_snjnl", dpi=600)
