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
    "font.size": 10.6,
    "axes.titlesize": 10.8,
    "axes.labelsize": 10.4,
    "xtick.labelsize": 9.8,
    "ytick.labelsize": 9.8,
    "legend.fontsize": 9.6,
})

resources = pd.read_csv(DATA_DIR / "resources.csv")
arith = pd.read_csv(DATA_DIR / "arithmetic_resources.csv")
scores = pd.read_csv(DATA_DIR / "scores.csv")
meta = scores.drop_duplicates("instance_id")[["instance_id", "m", "r", "weight_regime"]]

core = resources.loc[resources.method.isin(POSITIVE)].copy()
frame = pd.concat([core, arith], ignore_index=True, sort=False)
frame = frame.merge(meta, on="instance_id", how="left", validate="many_to_one")

def compact_num(val, _):
    if val == 0:
        return "0"
    if abs(val) >= 1e6:
        return f"{val/1e6:g}M"
    if abs(val) >= 1e3:
        return f"{val/1e3:g}k"
    return f"{val:g}"

topologies = ["all_to_all", "line"]
topo_labels = {"all_to_all": "All-to-all connectivity", "line": "Linear connectivity"}
methods = [PROPOSED, COMPILED, ARITHMETIC]
metrics = [("compiled_cx", "Compiled CX gates (symlog)"), ("two_qubit_depth", "Two-qubit depth (symlog)")]

fig, axes = plt.subplots(2, 2, figsize=(8.2, 6.2))
for r_i, (metric, ylabel) in enumerate(metrics):
    for c_i, topo in enumerate(topologies):
        ax = axes[r_i, c_i]
        cur = frame.loc[frame.topology == topo]
        for method in methods:
            pts = cur.loc[cur.method == method]
            if pts.empty:
                continue
            st = STYLES[method]
            ax.scatter(
                pts.m, pts[metric], marker=st["marker"],
                s=46 if method == ARITHMETIC else 38,
                color=st["color"], alpha=0.90, edgecolors="white", linewidths=0.5, zorder=3,
            )
        ax.set_yscale("symlog", base=10, linthresh=1, linscale=0.6)
        vmax = max(1.0, float(cur[metric].max()))
        ymax = 10 ** (np.ceil(np.log10(vmax)) + 0.25)
        ax.set_ylim(-0.08, ymax)
        powers = [10 ** k for k in range(0, int(np.ceil(np.log10(ymax))) + 1)]
        ticks = [0] + [v for v in powers if v <= ymax]
        if len(ticks) > 7:
            ticks = [0] + ticks[1::2]
        ax.set_yticks(ticks)
        ax.yaxis.set_major_formatter(FuncFormatter(compact_num))
        mvals = sorted(cur.m.unique().tolist())
        ax.set_xticks(mvals)
        ax.set_xlim(min(mvals) - 0.45, max(mvals) + 0.45)
        ax.set_xlabel("Data qubits $m$")
        if c_i == 0:
            ax.set_ylabel(ylabel)
        panel = chr(97 + r_i * 2 + c_i)
        ax.set_title(f"({panel}) {topo_labels[topo]}", loc="left", pad=6)
        style_axes(ax, grid="major")
        ax.grid(axis="x", visible=False)

fig.legend(
    handles=legend_handles(methods), loc="upper center", bbox_to_anchor=(0.52, 0.992),
    ncol=3, frameon=False, columnspacing=1.1, handletextpad=0.4,
)
fig.subplots_adjust(left=0.11, right=0.98, bottom=0.10, top=0.89, wspace=0.22, hspace=0.40)

out_dir = OUT_BASE / "fig4"
export_figure(
    fig, out_dir, "fig4", overleaf_pdf=OVERLEAF / "fig4.pdf",
    source_csvs=[DATA_DIR / "resources.csv", DATA_DIR / "arithmetic_resources.csv", DATA_DIR / "scores.csv"],
    preset="springer_snjnl", dpi=600,
)
