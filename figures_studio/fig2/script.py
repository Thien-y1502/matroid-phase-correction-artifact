import pathlib, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

sys.path.insert(0, r"<LOCAL_WORKSPACE_REDACTED>")
from q1_figure_kit import OI, apply_style, export_figure, place_top_legend, style_axes

DATA_DIR = pathlib.Path(r"<LOCAL_WORKSPACE_REDACTED>")
OUT_BASE = pathlib.Path(r"<LOCAL_WORKSPACE_REDACTED>")
OVERLEAF = pathlib.Path(r"<LOCAL_WORKSPACE_REDACTED>")

PROPOSED = "Slater_plus_mod3"
COMPILED = "conditional_DPP_compiled"
SIGNED = "signed_Slater"
PRIMARY = [PROPOSED, COMPILED, SIGNED]

STYLES = {
    PROPOSED: {"label": "Slater + mod-3", "color": OI["blue"], "marker": "o"},
    COMPILED: {"label": "Conditional DPP (compiled)", "color": OI["green"], "marker": "s"},
    SIGNED: {"label": "Signed Slater (negative control)", "color": OI["orange"], "marker": "D"},
}

INSTANCE_LABELS = {
    "rank1_opposite": "Rank-1 pair",
    "rank1_triplet": "Rank-1 triplet",
    "triangle": "Triangle",
    "rank2_parallel4": "Parallel pairs",
    "cycle4": "Cycle 4",
    "diamond": "Diamond",
    "k4": "$K_4$",
    "dual_diamond": "Dual diamond",
    "dual_k4": "Dual $K_4$",
    "cycle5": "Cycle 5",
    "fan5": "Fan 5",
    "k5": "$K_5$",
    "loop_coloop": "Loop + coloop",
    "direct_sum": "Direct sum",
    "k4_permuted": "$K_4$, permuted",
    "k4_reoriented": "$K_4$, reoriented",
}

def make_label(instance_id, m=None):
    base, _ = instance_id.rsplit("__", 1)
    lbl = INSTANCE_LABELS[base]
    if m is not None:
        lbl += f" ({int(m)})"
    return lbl

def legend_handles(methods, markersize=5.4):
    return [
        Line2D(
            [], [], linestyle="none",
            marker=STYLES[m]["marker"], markersize=markersize,
            markerfacecolor=STYLES[m]["color"], markeredgecolor="white",
            markeredgewidth=0.5, color=STYLES[m]["color"],
            label=STYLES[m]["label"],
        )
        for m in methods
    ]

apply_style(preset="springer_snjnl", base_font=9.5, title_font=10.0, tick_font=9.0, legend_font=8.5)

scores = pd.read_csv(DATA_DIR / "scores.csv")
case_order = scores["instance_id"].drop_duplicates().tolist()
regimes = ["uniform", "weighted"]
offsets = {PROPOSED: -0.25, COMPILED: 0.0, SIGNED: 0.25}
sizes = {PROPOSED: 28, COMPILED: 25, SIGNED: 26}

case_groups = {
    r: [c for c in case_order if c in set(scores.loc[scores.weight_regime == r, "instance_id"])]
    for r in regimes
}

fig, axes = plt.subplots(1, 2, figsize=(6.35, 4.95))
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
            pts.fidelity, ys, s=sizes[method], marker=st["marker"], color=st["color"],
            edgecolors="white", linewidths=0.45, zorder=3,
        )
    lbls = [
        make_label(c, m=sub.loc[sub.instance_id == c, "m"].iloc[0])
        for c in cases
    ]
    ax.set_yticks(range(len(cases)))
    ax.set_yticklabels(lbls, fontsize=9.0)
    ax.set_ylim(len(cases) - 0.35, -0.65)
    ax.set_xlim(-0.04, 1.06)
    ax.set_xticks([0.0, 0.25, 0.50, 0.75, 1.0])
    ax.set_xlabel("Coherent fidelity")
    title_txt = "Uniform weights ($n=16$)" if regime == "uniform" else "Nonuniform weights ($n=8$)"
    ax.set_title(f"({chr(97 + idx)}) {title_txt}", loc="left", pad=5, fontsize=9.8)
    style_axes(ax, grid="major")
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0, pad=4)

fig.tight_layout()
place_top_legend(fig, handles=legend_handles(PRIMARY), labels=[STYLES[m]["label"] for m in PRIMARY], ncol=3, y=1.01, fontsize=8.5, columnspacing=0.8)
export_figure(fig, OUT_BASE / "fig2", "fig2", overleaf_pdf=OVERLEAF / "fig2.pdf", source_csvs=[DATA_DIR / "scores.csv"], preset="springer_snjnl", dpi=600)
