import pathlib, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy.stats import beta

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
    "k4": "$K_4$",
    "dual_k4": "Dual $K_4$",
}

def make_label(instance_id):
    base, weight = instance_id.rsplit("__", 1)
    lbl = INSTANCE_LABELS[base]
    lbl += ", uniform" if weight == "uniform" else ", weighted"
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

shots = pd.read_csv(DATA_DIR / "shots.csv")
scores = pd.read_csv(DATA_DIR / "scores.csv")
case_order = scores["instance_id"].drop_duplicates().tolist()
cases = [c for c in case_order if c in set(shots.instance_id)]

counts = np.rint(shots.zero_frequency.to_numpy() * shots.shots.to_numpy()).astype(np.int64)
n = shots.shots.to_numpy(dtype=np.int64)
exp_lo = np.array([0.0 if k == 0 else beta.ppf(0.025, k, tot - k + 1) for k, tot in zip(counts, n)])
exp_hi = np.array([1.0 if k == tot else beta.ppf(0.975, k + 1, tot - k) for k, tot in zip(counts, n)])
assert max(np.max(abs(exp_lo - shots.ci_low)), np.max(abs(exp_hi - shots.ci_high))) <= 2e-10

pos = {c: i for i, c in enumerate(cases)}
offsets = {PROPOSED: -0.22, COMPILED: 0.0, SIGNED: 0.22}
shots["display_y"] = [pos[c] + offsets[m] for c, m in zip(shots.instance_id, shots.method)]

fig, ax = plt.subplots(figsize=(6.35, 4.35))
for y in range(len(cases)):
    ax.axhline(y, color="#E2E8F0", lw=0.65, zorder=0)

for method in PRIMARY:
    pts = shots.loc[shots.method == method]
    st = STYLES[method]
    err_lo = np.maximum(0.0, pts.zero_frequency.to_numpy() - pts.ci_low.to_numpy())
    err_hi = np.maximum(0.0, pts.ci_high.to_numpy() - pts.zero_frequency.to_numpy())
    ax.errorbar(
        pts.zero_frequency, pts.display_y, xerr=np.vstack([err_lo, err_hi]),
        fmt=st["marker"], color=st["color"], markersize=4.8,
        markeredgecolor="white", markeredgewidth=0.45,
        lw=1.25, capsize=2.8, capthick=0.95, zorder=3,
    )

ax.set_yticks(range(len(cases)))
ax.set_yticklabels([make_label(c) for c in cases], fontsize=9.0)
ax.set_ylim(len(cases) - 0.35, -0.65)
ax.set_xlim(-0.04, 1.06)
ax.set_xticks([0.0, 0.25, 0.50, 0.75, 1.0])
ax.set_xlabel("All-zero inverse-target witness frequency (8,192 shots, 95% Clopper-Pearson CI)")
ax.tick_params(axis="y", length=0, pad=5)
style_axes(ax, grid="major")
ax.grid(axis="y", visible=False)

fig.tight_layout()
place_top_legend(fig, handles=legend_handles(PRIMARY), labels=[STYLES[m]["label"] for m in PRIMARY], ncol=3, y=1.01, fontsize=8.5, columnspacing=0.8)
export_figure(fig, OUT_BASE / "fig3", "fig3", overleaf_pdf=OVERLEAF / "fig3.pdf", source_csvs=[DATA_DIR / "shots.csv"], preset="springer_snjnl", dpi=600)
