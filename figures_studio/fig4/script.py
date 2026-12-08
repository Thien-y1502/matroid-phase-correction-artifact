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

FLOOR = 1e-15
prec = pd.read_csv(DATA_DIR / "precision.csv")
scores = pd.read_csv(DATA_DIR / "scores.csv")
case_order = scores["instance_id"].drop_duplicates().tolist()
bits = sorted(prec["angle_bits"].unique().tolist())

prec["infid"] = np.maximum(0.0, 1.0 - prec.fidelity)
prec["infid_disp"] = np.maximum(FLOOR, prec["infid"])

sum_rows = []
for (method, b), grp in prec.groupby(["method", "angle_bits"], sort=False):
    sum_rows.append({"method": method, "angle_bits": int(b), "kind": "median", "val": max(FLOOR, float(grp.infid.median()))})
    sum_rows.append({"method": method, "angle_bits": int(b), "kind": "maximum", "val": max(FLOOR, float(grp.infid.max()))})
summary = pd.DataFrame(sum_rows)

ymax = min(1.0, 10 ** (np.ceil(np.log10(max(FLOOR * 10, float(prec.infid.max())))) + 0.3))

sum_handles = [
    Line2D([], [], color="#94A3B8", lw=0.85, label="Each fixed instance (24 traces)"),
    Line2D([], [], color=OI["slate"], marker="o", markersize=5.0, lw=1.8, label="Suite median"),
    Line2D([], [], color=OI["slate"], ls="--", marker="s", markersize=5.0, lw=1.5, label="Suite maximum"),
]

fig, axes = plt.subplots(1, 2, figsize=(8.2, 4.3), sharey=True)
for idx, (method, ax) in enumerate(zip(POSITIVE, axes)):
    cur = prec.loc[prec.method == method]
    for case in case_order:
        pts = cur.loc[cur.instance_id == case].sort_values("angle_bits")
        ax.plot(pts.angle_bits, pts.infid_disp, color="#CBD5E1", alpha=0.85, lw=0.85, marker=".", markersize=3.2, zorder=1)
    col = STYLES[method]["color"]
    for kind, ls, mk in [("median", "-", "o"), ("maximum", "--", "s")]:
        pts = summary.loc[(summary.method == method) & (summary.kind == kind)].sort_values("angle_bits")
        ax.plot(
            pts.angle_bits, pts.val, color=col, lw=2.0 if kind == "median" else 1.7,
            ls=ls, marker=mk, markersize=5.2, markeredgecolor="white", markeredgewidth=0.5, zorder=3,
        )
    ax.axhline(FLOOR, color=OI["grey"], lw=0.95, ls=":", zorder=2)
    ax.set_yscale("log")
    ax.set_ylim(FLOOR / 3.0, ymax)
    ax.set_xlim(min(bits) - 0.5, max(bits) + 0.5)
    ax.set_xticks(bits)
    ax.yaxis.set_major_locator(LogLocator(base=10, numticks=6))
    ax.set_xlabel("Rotation-grid bits $b$")
    if idx == 0:
        ax.set_ylabel(r"Infidelity, $1 - F$")
        ortho_callout(ax, r"Display floor ($10^{-15}$)", (12.0, 1e-15), (7.6, 5e-13), color=OI["slate"], fontsize=9.2)
    ax.set_title(f"({chr(97 + idx)}) {STYLES[method]['label']}", loc="left", pad=6)
    style_axes(ax, grid="major")
    ax.grid(axis="x", visible=False)

fig.legend(
    handles=sum_handles, loc="upper center", bbox_to_anchor=(0.52, 0.992),
    ncol=3, frameon=False, columnspacing=1.2, handletextpad=0.45,
)
fig.subplots_adjust(left=0.11, right=0.98, bottom=0.15, top=0.82, wspace=0.14)

out_dir = OUT_BASE / "fig4"
export_figure(fig, out_dir, "fig4", overleaf_pdf=OVERLEAF / "fig4.pdf", source_csvs=[DATA_DIR / "precision.csv"], preset="springer_snjnl", dpi=600)
