"""Rebuild all 5 V2 publication figures for 23_J26_Matroid_Phase_Correction.

All numerical values are read verbatim from experiments/results/*.csv (copied
untouched from source_original_readonly/reproducibility/evidence_tables/).
"""
from __future__ import annotations

import pathlib
import subprocess
import sys

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from scipy.stats import beta

STUDIO_V2 = pathlib.Path(r"<LOCAL_WORKSPACE_REDACTED>")
sys.path.insert(0, str(STUDIO_V2))
from compile_tikz import compile_tikz  # noqa: E402

PAPER = pathlib.Path(r"<LOCAL_WORKSPACE_REDACTED>")
DATA_DIR = PAPER / "experiments" / "results"
FIG_STUDIO = PAPER / "figures_studio"
OVERLEAF = PAPER / "overleaf_package"


def build_tikz_diagrams() -> None:
    fig1_tex = r"""\documentclass[border=6pt]{standalone}
\usepackage[T1]{fontenc}
\usepackage{lmodern}
\usepackage{amsmath,amssymb}
\usepackage{tikz}
\usetikzlibrary{arrows.meta,positioning,calc}
\definecolor{oiBlue}{HTML}{0072B2}
\definecolor{oiOrange}{HTML}{D55E00}
\definecolor{oiGreen}{HTML}{009E73}
\definecolor{oiSlate}{HTML}{334155}
\definecolor{oiGrey}{HTML}{64748B}
\begin{document}
\begin{tikzpicture}[
  x=1cm, y=1cm, >=Latex, font=\normalsize,
  gate/.style={draw=#1, fill=#1!8, rounded corners=2pt, line width=0.95pt, align=center, inner sep=5pt},
  blk/.style={draw=oiSlate, fill=oiSlate!4, rounded corners=2pt, line width=0.95pt, align=center, inner sep=5pt},
  wire/.style={line width=0.95pt, color=oiSlate},
  darr/.style={-{Latex[length=2.2mm]}, dashed, line width=0.85pt, color=oiGrey}
]
% Classical specification header
\node[draw=oiSlate!70, fill=oiSlate!5, rounded corners=2pt, line width=0.8pt, inner sep=4pt, anchor=west]
  (spec) at (0.75, 2.35) {Classical specification: ordered TU matrix $A$ and positive weights $w$};

% Wires Y coordinates: data=0.80, work= -0.55, sign= -1.85
\node[anchor=east] at (0.0, 0.80) {$\lvert 0^m \rangle$};
\node[anchor=east] at (0.0, -0.55) {$\lvert 0^{a-1} \rangle$};
\node[anchor=east] at (0.0, -1.85) {$\lvert 0 \rangle$};

% Left wire stubs
\draw[wire] (0.15, 0.80) -- (1.05, 0.80);
\draw[wire] (0.15, -0.55) -- (4.50, -0.55);
\draw[wire] (0.15, -1.85) -- (4.50, -1.85);

% Slater source block on data wire
\node[gate=oiBlue, minimum width=26mm, minimum height=12mm] (us) at (2.35, 0.80)
  {$U_{\mathrm{S}}(A,w)$\\adjacent Givens};

% Wire between Us and CA
\draw[wire] (us.east) -- (4.50, 0.80);
\node[above=2pt, text=oiBlue] at (4.05, 0.80) {$\lvert\Phi\rangle$};

% Forward computation CA spanning all three rails
\node[blk, minimum width=28mm, minimum height=40mm] (ca) at (5.90, -0.52)
  {$C_A$\\[4pt]select and\\eliminate over $\mathbb{F}_3$};

% Middle wires between CA and CA^\dagger
\draw[wire] (7.30, 0.80) -- (11.00, 0.80);
\draw[wire] (7.30, -0.55) -- (11.00, -0.55);
\draw[wire] (7.30, -1.85) -- (8.65, -1.85);
\node[gate=oiOrange, minimum width=9mm, minimum height=9mm] (zgate) at (9.15, -1.85) {$Z$};
\draw[wire] (zgate.east) -- (11.00, -1.85);

% Note above middle wires & sign bit annotation below Z
\node[anchor=south, align=center, font=\small, text=oiSlate] at (9.15, 1.05) {No intermediate\\measurement};
\node[anchor=north, align=center, font=\small, text=oiOrange!90!black] at (9.15, -2.55)
  {Sign bit $= 1$ exactly when\\$\det(A_B) \bmod 3 = 2$};

% Uncompute block CA^\dagger spanning all three rails
\node[blk, minimum width=26mm, minimum height=40mm] (cadag) at (12.30, -0.52)
  {$C_A^{\dagger}$\\[4pt]uncompute};

% Right output wires & kets
\draw[wire] (13.60, 0.80) -- (14.45, 0.80);
\draw[wire] (13.60, -0.55) -- (14.45, -0.55);
\draw[wire] (13.60, -1.85) -- (14.45, -1.85);

\node[anchor=west] at (14.55, 0.80) {$\lvert \psi_+(A,w) \rangle$};
\node[anchor=west] at (14.55, -0.55) {$\lvert 0^{a-1} \rangle$};
\node[anchor=west] at (14.55, -1.85) {$\lvert 0 \rangle$};

% Orthogonal dashed classical configuration feeds
\draw[darr] (2.35, 1.98) -- (us.north);
\draw[darr] (5.90, 1.98) -- (ca.north);
\end{tikzpicture}
\end{document}
"""
    d = FIG_STUDIO / "fig1"
    d.mkdir(parents=True, exist_ok=True)
    tex_path = d / "fig1.tex"
    tex_path.write_text(fig1_tex, encoding="utf-8")
    res = compile_tikz(tex_path, d, stem="fig1", overleaf_pdf=OVERLEAF / "fig1.pdf", dpi=600)
    print("[TikZ] fig1:", res["outputs"]["pdf"]["file"])


COMMON_HEADER = '''import pathlib, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, LogLocator
import numpy as np
import pandas as pd
from scipy.stats import beta

sys.path.insert(0, r"D:\\AI_WORK\\Fix_paper\\Q1_UPGRADE_202612\\_SHARED_Q1_STUDIO_V2")
from q1_figure_kit import OI, apply_style, export_figure, ortho_callout, style_axes

DATA_DIR = pathlib.Path(r"D:\\AI_WORK\\Fix_paper\\Q1_UPGRADE_202612\\23_J26_Matroid_Phase_Correction\\experiments\\results")
OUT_BASE = pathlib.Path(r"D:\\AI_WORK\\Fix_paper\\Q1_UPGRADE_202612\\23_J26_Matroid_Phase_Correction\\figures_studio")
OVERLEAF = pathlib.Path(r"D:\\AI_WORK\\Fix_paper\\Q1_UPGRADE_202612\\23_J26_Matroid_Phase_Correction\\overleaf_package")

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
'''

FIG_SCRIPTS = {
    "fig2": COMMON_HEADER + r'''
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
''',
    "fig3": COMMON_HEADER + r'''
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

out_dir = OUT_BASE / "fig3"
export_figure(
    fig, out_dir, "fig3", overleaf_pdf=OVERLEAF / "fig3.pdf",
    source_csvs=[DATA_DIR / "resources.csv", DATA_DIR / "arithmetic_resources.csv", DATA_DIR / "scores.csv"],
    preset="springer_snjnl", dpi=600,
)
''',
    "fig4": COMMON_HEADER + r'''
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
''',
    "fig5": COMMON_HEADER + r'''
apply_style(preset="springer_snjnl")
plt.rcParams.update({
    "font.size": 10.6,
    "axes.titlesize": 10.8,
    "axes.labelsize": 10.4,
    "xtick.labelsize": 10.0,
    "ytick.labelsize": 10.2,
    "legend.fontsize": 9.5,
})

shots = pd.read_csv(DATA_DIR / "shots.csv")
scores = pd.read_csv(DATA_DIR / "scores.csv")
case_order = scores["instance_id"].drop_duplicates().tolist()
cases = [c for c in case_order if c in set(shots.instance_id)]

# Reconcile Clopper-Pearson 95% exact intervals from integer success counts
counts = np.rint(shots.zero_frequency.to_numpy() * shots.shots.to_numpy()).astype(np.int64)
n = shots.shots.to_numpy(dtype=np.int64)
exp_lo = np.array([0.0 if k == 0 else beta.ppf(0.025, k, tot - k + 1) for k, tot in zip(counts, n)])
exp_hi = np.array([1.0 if k == tot else beta.ppf(0.975, k + 1, tot - k) for k, tot in zip(counts, n)])
assert max(np.max(abs(exp_lo - shots.ci_low)), np.max(abs(exp_hi - shots.ci_high))) <= 2e-10

pos = {c: i for i, c in enumerate(cases)}
offsets = {PROPOSED: -0.20, COMPILED: 0.0, SIGNED: 0.20}
shots["display_y"] = [pos[c] + offsets[m] for c, m in zip(shots.instance_id, shots.method)]

fig, ax = plt.subplots(figsize=(7.6, 5.4))
for y in range(len(cases)):
    ax.axhline(y, color="#E2E8F0", lw=0.65, zorder=0)

for method in PRIMARY:
    pts = shots.loc[shots.method == method]
    st = STYLES[method]
    err_lo = np.maximum(0.0, pts.zero_frequency.to_numpy() - pts.ci_low.to_numpy())
    err_hi = np.maximum(0.0, pts.ci_high.to_numpy() - pts.zero_frequency.to_numpy())
    ax.errorbar(
        pts.zero_frequency, pts.display_y, xerr=np.vstack([err_lo, err_hi]),
        fmt=st["marker"], color=st["color"], markersize=5.4,
        markeredgecolor="white", markeredgewidth=0.5,
        lw=1.35, capsize=3.0, capthick=1.0, zorder=3,
    )

ax.set_yticks(range(len(cases)))
ax.set_yticklabels([make_label(c, regime=True) for c in cases])
ax.set_ylim(len(cases) - 0.45, -0.65)
ax.set_xlim(-0.04, 1.05)
ax.set_xticks([0.0, 0.25, 0.50, 0.75, 1.0])
ax.set_xlabel("All-zero inverse-target witness frequency (8,192 shots, 95% Clopper--Pearson CI)")
ax.tick_params(axis="y", length=0, pad=5)
style_axes(ax, grid="major")
ax.grid(axis="y", visible=False)

fig.legend(
    handles=legend_handles(PRIMARY), loc="upper center", bbox_to_anchor=(0.56, 0.99),
    ncol=2, frameon=False, columnspacing=1.2, handletextpad=0.45,
)
fig.subplots_adjust(left=0.31, right=0.97, bottom=0.12, top=0.86)

out_dir = OUT_BASE / "fig5"
export_figure(fig, out_dir, "fig5", overleaf_pdf=OVERLEAF / "fig5.pdf", source_csvs=[DATA_DIR / "shots.csv"], preset="springer_snjnl", dpi=600)
''',
}


def build_contact_sheet() -> None:
    pngs = [FIG_STUDIO / f"fig{i}" / f"fig{i}.png" for i in range(1, 6)]
    imgs = [Image.open(p).convert("RGB") for p in pngs]
    tw, th = 760, 540
    cols = 3
    rows = (len(imgs) + cols - 1) // cols
    canvas = Image.new("RGB", (cols * tw, rows * th), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    for idx, im in enumerate(imgs):
        r, c = divmod(idx, cols)
        scale = min((tw - 30) / im.width, (th - 45) / im.height)
        nw, nh = int(im.width * scale), int(im.height * scale)
        resized = im.resize((nw, nh), Image.Resampling.LANCZOS)
        x0 = c * tw + (tw - nw) // 2
        y0 = r * th + 28 + (th - 35 - nh) // 2
        canvas.paste(resized, (x0, y0))
        draw.text((c * tw + 12, r * th + 8), f"fig{idx + 1}", fill=(20, 20, 20))
    canvas.save(FIG_STUDIO / "visual_v2_contact_sheet.png", quality=90)


def main() -> None:
    build_tikz_diagrams()
    for name, code in FIG_SCRIPTS.items():
        d = FIG_STUDIO / name
        d.mkdir(parents=True, exist_ok=True)
        sp = d / "script.py"
        sp.write_text(code, encoding="utf-8")
        subprocess.run([sys.executable, str(sp)], check=True)
        print(f"[Matplotlib] {name} built via script.py")
    build_contact_sheet()
    print("23_J26 V2 figure suite complete (5 figures).")


if __name__ == "__main__":
    main()
