import pathlib, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import LogLocator
import numpy as np
import pandas as pd

sys.path.insert(0, r"<LOCAL_WORKSPACE_REDACTED>")
from q1_figure_kit import OI, apply_style, export_figure, place_panel_top_legend, style_axes

DATA_DIR = pathlib.Path(r"<LOCAL_WORKSPACE_REDACTED>")
OUT_BASE = pathlib.Path(r"<LOCAL_WORKSPACE_REDACTED>")
OVERLEAF = pathlib.Path(r"<LOCAL_WORKSPACE_REDACTED>")

PROPOSED = "Slater_plus_mod3"
COMPILED = "conditional_DPP_compiled"
POSITIVE = [PROPOSED, COMPILED]

STYLES = {
    PROPOSED: {"label": "Slater + mod-3", "color": OI["blue"]},
    COMPILED: {"label": "Conditional DPP (compiled)", "color": OI["green"]},
}

apply_style(preset="springer_snjnl", base_font=9.5, title_font=10.0, tick_font=9.0, legend_font=8.5)

FLOOR = 1e-15
BREAK_BOT = 1e-10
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

ymax = min(1.0, 10 ** (np.ceil(np.log10(max(1e-9, float(prec.infid.max())))) + 0.3))

fig = plt.figure(figsize=(6.35, 3.30))
gs = fig.add_gridspec(2, 2, height_ratios=[4.3, 1.0], hspace=0.14, wspace=0.14)
axes_top = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])]
axes_bot = [fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])]

for idx, method in enumerate(POSITIVE):
    ax_t = axes_top[idx]
    ax_b = axes_bot[idx]
    cur = prec.loc[prec.method == method]
    col = STYLES[method]["color"]

    for case in case_order:
        pts = cur.loc[cur.instance_id == case].sort_values("angle_bits")
        ys = pts.infid_disp.to_numpy()
        ax_t.plot(pts.angle_bits, np.where(ys >= BREAK_BOT, ys, np.nan), color="#CBD5E1", alpha=0.85, lw=0.85, marker=".", markersize=3.0, zorder=1)
        floored = pts[ys < BREAK_BOT]
        if not floored.empty:
            ax_b.scatter(floored.angle_bits, np.zeros(len(floored)), color="#94A3B8", s=14, zorder=2)

    for kind, ls, mk in [("median", "-", "o"), ("maximum", "--", "s")]:
        pts = summary.loc[(summary.method == method) & (summary.kind == kind)].sort_values("angle_bits")
        ax_t.plot(
            pts.angle_bits, np.where(pts.val >= BREAK_BOT, pts.val, np.nan), color=col,
            lw=2.0 if kind == "median" else 1.7, ls=ls, marker=mk, markersize=4.8,
            markeredgecolor="white", markeredgewidth=0.45, zorder=3,
        )

    ax_t.set_yscale("log")
    ax_t.set_ylim(BREAK_BOT, ymax)
    ax_t.set_xlim(min(bits) - 0.5, max(bits) + 0.5)
    ax_t.set_xticks(bits)
    ax_t.set_xticklabels([])
    ax_t.yaxis.set_major_locator(LogLocator(base=10, numticks=5))
    ax_t.spines["bottom"].set_visible(False)
    ax_t.tick_params(axis="x", length=0)
    if idx == 0:
        ax_t.set_ylabel(r"Infidelity, $1 - F$")
    else:
        ax_t.set_yticklabels([])
    ax_t.set_title(f"({chr(97 + idx)}) {STYLES[method]['label']}", loc="left", pad=5, fontsize=9.8)
    style_axes(ax_t, grid="major")
    ax_t.grid(axis="x", visible=False)

    ax_b.set_xlim(min(bits) - 0.5, max(bits) + 0.5)
    ax_b.set_ylim(-0.5, 0.5)
    ax_b.set_xticks(bits)
    ax_b.set_yticks([0.0])
    if idx == 0:
        ax_b.set_yticklabels([r"$\leq 10^{-15}$"], fontsize=8.5)
    else:
        ax_b.set_yticklabels([])
    ax_b.set_xlabel("Rotation-grid bits $b$")
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)
    ax_b.grid(True, axis="y", linestyle=":", linewidth=0.65, alpha=0.45)

    # Diagonal break marks along left spine
    d = 0.022
    ax_t.plot((-d, +d), (-d, +d), transform=ax_t.transAxes, color="#334155", lw=0.9, clip_on=False)
    ax_b.plot((-d, +d), (1 - d, 1 + d), transform=ax_b.transAxes, color="#334155", lw=0.9, clip_on=False)

fig.subplots_adjust(left=0.14, right=0.98, top=0.82, bottom=0.15)
for idx, method in enumerate(POSITIVE):
    col = STYLES[method]["color"]
    h = [
        Line2D([], [], color="#94A3B8", lw=0.85, label="24 instances"),
        Line2D([], [], color=col, marker="o", ms=4.6, lw=1.8, label="Median"),
        Line2D([], [], color=col, ls="--", marker="s", ms=4.6, lw=1.5, label="Maximum"),
    ]
    place_panel_top_legend(axes_top[idx], handles=h, labels=[x.get_label() for x in h], ncol=3, fontsize=8.5, pad=4.5, columnspacing=0.5, handlelength=1.1)

export_figure(fig, OUT_BASE / "fig5", "fig5", overleaf_pdf=OVERLEAF / "fig5.pdf", source_csvs=[DATA_DIR / "precision.csv"], preset="springer_snjnl", dpi=600)
