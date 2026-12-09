import pathlib, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd

sys.path.insert(0, r"<LOCAL_WORKSPACE_REDACTED>")
from q1_figure_kit import OI, apply_style, export_figure, place_top_legend, style_axes

DATA_DIR = pathlib.Path(r"<LOCAL_WORKSPACE_REDACTED>")
OUT_BASE = pathlib.Path(r"<LOCAL_WORKSPACE_REDACTED>")
OVERLEAF = pathlib.Path(r"<LOCAL_WORKSPACE_REDACTED>")

PROPOSED = "Slater_plus_mod3"
COMPILED = "conditional_DPP_compiled"
ARITHMETIC = "conditional_DPP_integer_arithmetic"
POSITIVE = [PROPOSED, COMPILED]

STYLES = {
    PROPOSED: {"label": "Slater + mod-3", "color": OI["blue"], "marker": "o"},
    COMPILED: {"label": "Conditional DPP (compiled)", "color": OI["green"], "marker": "s"},
    ARITHMETIC: {"label": "DPP arithmetic (finite)", "color": OI["purple"], "marker": "^"},
}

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

resources = pd.read_csv(DATA_DIR / "resources.csv")
arith = pd.read_csv(DATA_DIR / "arithmetic_resources.csv")
scores = pd.read_csv(DATA_DIR / "scores.csv")
meta = scores.drop_duplicates("instance_id")[["instance_id", "m", "r", "weight_regime"]]

core = resources.loc[resources.method.isin(POSITIVE)].copy()
frame = pd.concat([core, arith], ignore_index=True, sort=False)
frame = frame.merge(meta, on="instance_id", how="left", validate="many_to_one")

def compact_num(val, _):
    if abs(val) >= 1e6:
        return f"{val/1e6:g}M"
    if abs(val) >= 1e3:
        return f"{val/1e3:g}k"
    return f"{val:g}"

topologies = ["all_to_all", "line"]
topo_labels = {"all_to_all": "All-to-all connectivity", "line": "Linear connectivity"}
methods = [PROPOSED, COMPILED, ARITHMETIC]
metrics = [("compiled_cx", "Compiled CX gates"), ("two_qubit_depth", "Two-qubit depth")]
x_dodge = {PROPOSED: -0.14, COMPILED: 0.0, ARITHMETIC: 0.14}

fig, axes = plt.subplots(2, 2, figsize=(6.35, 4.75))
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
                pts.m + x_dodge[method], pts[metric], marker=st["marker"],
                s=36 if method == ARITHMETIC else 32,
                color=st["color"], alpha=0.90, edgecolors="white", linewidths=0.45, zorder=3,
            )
        ax.set_yscale("log")
        vmax = max(10.0, float(cur[metric].max()))
        ymax = 10 ** (np.ceil(np.log10(vmax)) + 0.25)
        ax.set_ylim(0.8, ymax)
        powers = [10 ** k for k in range(0, int(np.ceil(np.log10(ymax))) + 1)]
        ticks = [v for v in powers if v <= ymax]
        ax.set_yticks(ticks)
        ax.yaxis.set_major_formatter(FuncFormatter(compact_num))
        mvals = sorted(cur.m.unique().tolist())
        ax.set_xticks(mvals)
        ax.set_xlim(min(mvals) - 0.50, max(mvals) + 0.50)
        ax.set_xlabel("Data qubits $m$")
        if c_i == 0:
            ax.set_ylabel(ylabel)
        panel = chr(97 + r_i * 2 + c_i)
        ax.set_title(f"({panel}) {topo_labels[topo]}", loc="left", pad=5, fontsize=9.8)
        style_axes(ax, grid="major")
        ax.grid(axis="x", visible=False)

fig.tight_layout()
place_top_legend(fig, handles=legend_handles(methods), labels=[STYLES[m]["label"] for m in methods], ncol=3, y=1.01, fontsize=8.5, columnspacing=0.8)
export_figure(
    fig, OUT_BASE / "fig4", "fig4", overleaf_pdf=OVERLEAF / "fig4.pdf",
    source_csvs=[DATA_DIR / "resources.csv", DATA_DIR / "arithmetic_resources.csv", DATA_DIR / "scores.csv"],
    preset="springer_snjnl", dpi=600,
)
