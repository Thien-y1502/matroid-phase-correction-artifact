"""Evidence-only, publication-sized MATROID-QSAMPLE figure regeneration.

Run: python figures.py --root PATH_TO_RESULT_ROOT
Input: processed_results/{scores,resources,precision,shots,arithmetic_resources}.csv
Output: vector PDF, SVG with editable text, 450-dpi PNG, plot CSV, English
caption, source hashes, and machine QA. No experimental data are fabricated.

The generic 180-mm/85-mm layouts are explicit design sizes, not a declaration
of compliance with a particular journal. Actual visual inspection is required
after generation; the manifest never labels automatic checks as visual PASS.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import xml.etree.ElementTree as ET

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "matroid_qsample_mplcache"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, LogLocator
import numpy as np
import pandas as pd
from scipy.stats import beta


PROPOSED = "Slater_plus_mod3"
COMPILED = "conditional_DPP_compiled"
SIGNED = "signed_Slater"
ARITHMETIC = "conditional_DPP_integer_arithmetic"
PRIMARY = [PROPOSED, COMPILED, SIGNED]
POSITIVE = [PROPOSED, COMPILED]
STYLES = {
    PROPOSED: {"label": "Slater + mod-3", "color": "#0072B2", "marker": "o"},
    COMPILED: {"label": "Conditional DPP (compiled)", "color": "#009E73", "marker": "s"},
    SIGNED: {"label": "Signed Slater", "color": "#D55E00", "marker": "D"},
    ARITHMETIC: {"label": "DPP arithmetic (finite)", "color": "#8B64A6", "marker": "^"},
}
INSTANCE_LABELS = {
    "rank1_opposite": "Rank-1 pair", "rank1_triplet": "Rank-1 triplet",
    "triangle": "Triangle", "rank2_parallel4": "Parallel pairs",
    "cycle4": "Cycle 4", "diamond": "Diamond", "k4": "K4",
    "dual_diamond": "Dual diamond", "dual_k4": "Dual K4",
    "cycle5": "Cycle 5", "fan5": "Fan 5", "k5": "K5",
    "loop_coloop": "Loop + coloop", "direct_sum": "Direct sum",
    "k4_permuted": "K4, permuted", "k4_reoriented": "K4, reoriented",
}
TOPOLOGY_LABELS = {"all_to_all": "All-to-all", "line": "Linear connectivity"}
FLOOR = 1e-15
MM = 1 / 25.4
PNG_DPI = 450


def _digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _dump_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                          encoding="utf-8")


def _style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8,
        "axes.labelsize": 8.2, "axes.titlesize": 9.0,
        "xtick.labelsize": 7.3, "ytick.labelsize": 7.3,
        "legend.fontsize": 7.6, "axes.linewidth": 0.65,
        "lines.linewidth": 1.1, "xtick.major.width": 0.6,
        "ytick.major.width": 0.6, "xtick.major.size": 3,
        "ytick.major.size": 2.5, "axes.edgecolor": "#555555",
        "axes.labelcolor": "#222222", "text.color": "#222222",
        "xtick.color": "#333333", "ytick.color": "#333333",
        "figure.facecolor": "white", "axes.facecolor": "white",
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
        "svg.hashsalt": "matroid_qsample_fixed_figure_geometry",
        "savefig.facecolor": "white", "axes.unicode_minus": True,
    })


def _read_table(root, name, columns, numeric):
    path = root / "processed_results" / f"{name}.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Required figure evidence is absent: {path}")
    frame = pd.read_csv(path)
    missing = set(columns) - set(frame.columns)
    if missing or frame.empty:
        raise ValueError(f"Invalid {name}.csv: missing={sorted(missing)}, rows={len(frame)}")
    for key in numeric:
        frame[key] = pd.to_numeric(frame[key], errors="raise")
        if not np.isfinite(frame[key].to_numpy(dtype=float)).all():
            raise ValueError(f"Non-finite required values in {name}.{key}")
    for key in set(columns) - set(numeric):
        if frame[key].isna().any():
            raise ValueError(f"Missing required identifiers in {name}.{key}")
    return frame, path


def _probability(frame, columns, name):
    for key in columns:
        values = frame[key].to_numpy(dtype=float)
        if np.any(values < -1e-10) or np.any(values > 1 + 1e-10):
            raise ValueError(f"Out-of-range probability in {name}.{key}")


def _unique(frame, keys, name):
    if frame.duplicated(keys).any():
        raise ValueError(f"Duplicate scientific records in {name}: {keys}")


def _positive_integers(frame, columns, name, zero_allowed=False):
    for key in columns:
        values = frame[key].to_numpy(dtype=float)
        if np.any(values < (0 if zero_allowed else 1)) or not np.all(values == np.rint(values)):
            raise ValueError(f"Invalid count in {name}.{key}")
        frame[key] = values.astype(np.int64)


def _load_evidence(root):
    score_columns = ["instance_id", "method", "m", "r", "weight_regime", "fidelity", "born_tvd", "preprocessing_seconds"]
    resource_columns = ["instance_id", "method", "topology", "compiler_seed", "total_qubits", "compiled_cx", "compiled_depth", "two_qubit_depth"]
    precision_columns = ["instance_id", "method", "angle_bits", "fidelity", "born_tvd"]
    shot_columns = ["instance_id", "method", "zero_frequency", "ci_low", "ci_high", "shots"]
    scores, p1 = _read_table(root, "scores", score_columns, ["m", "r", "fidelity", "born_tvd", "preprocessing_seconds"])
    resources, p2 = _read_table(root, "resources", resource_columns, resource_columns[3:])
    precision, p3 = _read_table(root, "precision", precision_columns, precision_columns[2:])
    shots, p4 = _read_table(root, "shots", shot_columns, shot_columns[2:])
    arithmetic, p5 = _read_table(root, "arithmetic_resources", resource_columns + ["fidelity"], resource_columns[3:] + ["fidelity"])
    _unique(scores, ["instance_id", "method"], "scores")
    _unique(resources, ["instance_id", "method", "topology", "compiler_seed"], "resources")
    _unique(precision, ["instance_id", "method", "angle_bits"], "precision")
    _unique(shots, ["instance_id", "method"], "shots")
    _unique(arithmetic, ["instance_id", "method", "topology", "compiler_seed"], "arithmetic_resources")
    if set(scores["method"]) != set(PRIMARY):
        raise ValueError("Unexpected primary method identity")
    if set(resources["method"]) != set(PRIMARY):
        raise ValueError("Unexpected native-resource method identity")
    if set(precision["method"]) != set(POSITIVE) or set(shots["method"]) != set(PRIMARY):
        raise ValueError("Unexpected precision or witness method identity")
    if set(arithmetic["method"]) != {ARITHMETIC}:
        raise ValueError("Unexpected arithmetic method identity")
    if not set(scores["weight_regime"]).issubset({"uniform", "weighted"}):
        raise ValueError("Unknown weight regime")
    for name, frame in [("scores", scores), ("precision", precision), ("arithmetic", arithmetic)]:
        _probability(frame, [key for key in ["fidelity", "born_tvd"] if key in frame], name)
    _probability(shots, ["zero_frequency", "ci_low", "ci_high"], "shots")
    _positive_integers(scores, ["m", "r"], "scores")
    _positive_integers(precision, ["angle_bits"], "precision")
    _positive_integers(shots, ["shots"], "shots")
    for name, frame in [("resources", resources), ("arithmetic_resources", arithmetic)]:
        _positive_integers(frame, ["compiler_seed", "compiled_cx", "compiled_depth", "two_qubit_depth"], name, True)
        _positive_integers(frame, ["total_qubits"], name)
        if not set(frame["topology"]).issubset(TOPOLOGY_LABELS):
            raise ValueError("Unknown connectivity model")
    if np.any(scores["r"] > scores["m"]) or np.any(scores["preprocessing_seconds"] < 0):
        raise ValueError("Invalid matrix rank or time")
    case_order = scores["instance_id"].drop_duplicates().tolist()
    contract_path = root / "experiment_contract.json"
    if contract_path.exists():
        contract = json.loads(contract_path.read_text(encoding="utf-8"))
        expected = [case["id"] for case in contract["instances"]]
        if set(expected) != set(case_order):
            raise ValueError("Figure evidence does not cover the frozen instance contract")
        case_order = expected
    for key, group in scores.groupby("instance_id", sort=False):
        if set(group["method"]) != set(PRIMARY):
            raise ValueError(f"Missing primary method for {key}")
        if any(group[c].nunique() != 1 for c in ["m", "r", "weight_regime"]):
            raise ValueError("Inconsistent instance metadata")
    for key, group in resources.groupby(["instance_id", "topology", "compiler_seed"], sort=False):
        if set(group["method"]) != set(PRIMARY):
            raise ValueError(f"Unpaired resource record {key}")
    bits = sorted(precision["angle_bits"].unique().tolist())
    for case in case_order:
        for method in POSITIVE:
            observed = precision.loc[(precision.instance_id == case) & (precision.method == method), "angle_bits"].tolist()
            if sorted(observed) != bits:
                raise ValueError(f"Incomplete precision curve: {case}, {method}")
    for key, group in shots.groupby("instance_id", sort=False):
        if set(group["method"]) != set(PRIMARY):
            raise ValueError(f"Missing witness method for {key}")
    known = set(case_order)
    for name, frame in [("resources", resources), ("precision", precision), ("shots", shots), ("arithmetic", arithmetic)]:
        if not set(frame["instance_id"]).issubset(known):
            raise ValueError(f"Unknown instance in {name}")
    # Independently check the advertised exact two-sided binomial intervals.
    recovered_counts = shots.zero_frequency.to_numpy() * shots.shots.to_numpy()
    if np.max(np.abs(recovered_counts - np.rint(recovered_counts))) > 1e-6:
        raise ValueError("Witness frequencies do not correspond to integer shot counts")
    counts = np.rint(recovered_counts).astype(np.int64)
    n = shots.shots.to_numpy(dtype=np.int64)
    expected_low = np.array([0.0 if k == 0 else beta.ppf(0.025, k, total - k + 1) for k, total in zip(counts, n)])
    expected_high = np.array([1.0 if k == total else beta.ppf(0.975, k + 1, total - k) for k, total in zip(counts, n)])
    ci_error = float(max(np.max(abs(expected_low - shots.ci_low)), np.max(abs(expected_high - shots.ci_high))))
    if ci_error > 2e-10:
        raise ValueError("Supplied intervals differ from 95% Clopper-Pearson intervals")
    if np.any(shots.ci_low > shots.zero_frequency + 1e-12) or np.any(shots.ci_high < shots.zero_frequency - 1e-12):
        raise ValueError("Negative witness interval width")
    shots = shots.copy()
    shots["zero_count_verified"] = counts
    meta = scores.drop_duplicates("instance_id")[["instance_id", "m", "r", "weight_regime"]]
    return {"scores": scores, "resources": resources, "precision": precision,
            "shots": shots, "arithmetic": arithmetic, "case_order": case_order,
            "meta": meta, "paths": [p1, p2, p3, p4, p5], "bits": bits,
            "clopper_pearson_max_absolute_reconciliation_error": ci_error}


def _label(instance_id, regime=False, m=None):
    base, weight = instance_id.rsplit("__", 1)
    if base not in INSTANCE_LABELS:
        raise ValueError(f"Unrecognized prespecified figure label: {base}")
    label = INSTANCE_LABELS[base]
    if m is not None:
        label += f" ({int(m)})"
    if regime:
        label += " · " + ("U" if weight == "uniform" else "W")
    return label


def _legend(methods, markersize=4.5):
    return [Line2D([], [], linestyle="none", marker=STYLES[m]["marker"],
                   markersize=markersize, markerfacecolor=STYLES[m]["color"],
                   markeredgecolor="white", markeredgewidth=0.45,
                   color=STYLES[m]["color"], label=STYLES[m]["label"]) for m in methods]


def _axis(ax, *, grid="x"):
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_axisbelow(True)
    if grid:
        ax.grid(axis=grid, color="#E6E6E6", linewidth=0.6)


def _save(fig, root, stem, width_mm, height_mm):
    fig.set_size_inches(width_mm * MM, height_mm * MM, forward=True)
    # Fixed dimensions are preserved; bbox_inches='tight' would change print size.
    fig.canvas.draw()
    files = []
    for extension in ["pdf", "svg", "png"]:
        path = root / "figures" / f"{stem}.{extension}"
        options = {"dpi": PNG_DPI} if extension == "png" else {}
        fig.savefig(path, **options)
        files.append(path)
    from PIL import Image
    svg = ET.parse(files[1])
    text_nodes = len(svg.findall(".//{http://www.w3.org/2000/svg}text"))
    with Image.open(files[2]) as img:
        pixels, dpi = list(img.size), list(img.info.get("dpi", (0, 0)))
    if text_nodes == 0 or not files[0].read_bytes().startswith(b"%PDF-"):
        raise ValueError("Figure vector-format or editable-text check failed")
    if min(dpi) < 449 or pixels[0] < int(width_mm * MM * 449):
        raise ValueError("Figure PNG resolution check failed")
    # Detect text outside the actual canvas; overlaps remain a visual QA task.
    # PNG export temporarily uses 450 dpi and can leave label coordinates from
    # that renderer. Redraw at the canvas DPI before testing its pixel bounds.
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    outside = []
    # A LogLocator can retain undrawn ticks outside the view limits. Check
    # actual in-view labels rather than falsely treating those as clipped text.
    checked_text = list(fig.texts)
    for ax in fig.axes:
        checked_text.extend(ax.texts)
        checked_text.extend([ax.title, ax._left_title, ax._right_title,
                             ax.xaxis.label, ax.yaxis.label])
        for axis, limits in [(ax.xaxis, ax.get_xlim()), (ax.yaxis, ax.get_ylim())]:
            low, high = sorted(limits)
            for tick in axis.get_major_ticks() + axis.get_minor_ticks():
                if low <= tick.get_loc() <= high:
                    checked_text.extend([tick.label1, tick.label2])
    for text in checked_text:
        if not text.get_visible() or not text.get_text().strip():
            continue
        box = text.get_window_extent(renderer)
        if box.x0 < -1.5 or box.y0 < -1.5 or box.x1 > fig.bbox.width + 1.5 or box.y1 > fig.bbox.height + 1.5:
            outside.append(text.get_text())
    plt.close(fig)
    if outside:
        raise ValueError(f"Text extends outside {stem} canvas: {outside}")
    return {"stem": stem, "width_mm": width_mm, "height_mm": height_mm,
            "files": [{"path": str(p.relative_to(root)), "sha256": _digest(p)} for p in files],
            "png_pixels": pixels, "png_dpi": dpi, "svg_text_nodes": text_nodes,
            "text_outside_canvas": outside, "automatic_file_QA": "PASS",
            "manual_visual_QA": "UNVERIFIED_PENDING_ACTUAL_RENDER_INSPECTION"}


def _write_data(root, figure_id, frame):
    path = root / "figure_data" / f"{figure_id}_plot_data.csv"
    frame.to_csv(path, index=False, float_format="%.17g")
    return {"path": str(path.relative_to(root)), "sha256": _digest(path), "rows": len(frame)}


def _figure_one(root, data):
    frame = data["scores"].copy()
    offsets = {PROPOSED: -0.17, COMPILED: 0.0, SIGNED: 0.17}
    plot_rows = []
    regimes = [r for r in ["uniform", "weighted"] if r in set(frame.weight_regime)]
    case_groups = {r: [case for case in data["case_order"]
                      if case in set(frame.loc[frame.weight_regime == r, "instance_id"])] for r in regimes}
    for regime in regimes:
        for row_index, case in enumerate(case_groups[regime]):
            for method in PRIMARY:
                row = frame.loc[(frame.instance_id == case) & (frame.method == method)].iloc[0].to_dict()
                row.update({"panel": regime, "row_index": row_index,
                            "display_y": row_index + offsets[method],
                            "display_label": _label(case, m=row["m"])})
                plot_rows.append(row)
    plot = pd.DataFrame(plot_rows)
    variants = []
    for single in (False, True):
        if single:
            height = 198
            fig, axes = plt.subplots(len(regimes), 1, gridspec_kw={"height_ratios": [len(case_groups[r]) for r in regimes]})
            fig.subplots_adjust(left=0.425, right=0.985, bottom=0.125, top=0.905, hspace=0.34)
            fig.legend(handles=_legend(PRIMARY), loc="upper center", bbox_to_anchor=(0.5, 0.995),
                       ncol=1, frameon=False, handletextpad=0.5, labelspacing=0.3, fontsize=7.4)
            width, suffix = 85, "85mm"
        else:
            width, height, suffix = 180, 122, "180mm"
            fig, axes = plt.subplots(1, len(regimes))
            fig.subplots_adjust(left=0.18, right=0.985, bottom=0.14, top=0.86, wspace=0.81)
            fig.legend(handles=_legend(PRIMARY), loc="upper center", bbox_to_anchor=(0.51, 0.985),
                       ncol=3, frameon=False, columnspacing=1.0, handletextpad=0.4)
        axes = np.atleast_1d(axes).ravel()
        for panel, (regime, ax) in enumerate(zip(regimes, axes)):
            cases = case_groups[regime]
            current = plot.loc[plot.panel == regime]
            _axis(ax)
            for method in PRIMARY:
                points = current.loc[current.method == method]
                s = STYLES[method]
                ax.scatter(points.fidelity, points.display_y, s=19, marker=s["marker"],
                           color=s["color"], edgecolors="white", linewidths=0.35, zorder=3)
            for y in range(len(cases)):
                ax.axhline(y, color="#F0F0F0", linewidth=0.45, zorder=0)
            labels = [current.loc[current.instance_id == case, "display_label"].iloc[0] for case in cases]
            ax.set_yticks(range(len(cases)), labels=labels)
            ax.set_ylim(len(cases) - 0.5, -0.65)
            ax.set_xlim(-0.035, 1.04)
            ax.set_xticks([0, 0.5, 1] if single else [0, 0.25, 0.5, 0.75, 1])
            ax.set_xlabel("Coherent fidelity")
            regime_title = "Uniform weights" if regime == "uniform" else "Nonuniform weights"
            ax.set_title(f"({chr(97 + panel)}) {regime_title} · n={len(cases)}", loc="left", pad=7)
            ax.tick_params(axis="y", length=0, pad=4)
        footer = ("Parentheses give data qubits m.\nVertical offsets separate methods." if single else
                  "Parentheses give data qubits m. Vertical marker offsets separate methods.")
        fig.text(0.5, 0.025 if not single else 0.022, footer,
                 ha="center", va="bottom", fontsize=6.8 if single else 7.2, wrap=True)
        variants.append(_save(fig, root, "fig01_coherent_fidelity_" + suffix, width, height))
    caption = (
        "Coherent fidelity of the positive weighted TU-base target for the fixed ordered matrix suite. "
        f"The uniform and weighted panels contain {len(case_groups.get('uniform', []))} and "
        f"{len(case_groups.get('weighted', []))} cases, respectively. Each symbol is one ideal-unitary "
        "state comparison against the independent determinant reference. The signed Slater state is the "
        "negative control; the other methods include Slater preparation with reversible modulo-3 phase "
        "correction and conditional-DPP preparation compiled from exact prefix probabilities. Parentheses "
        "in row labels denote the number of data qubits. Small vertical offsets distinguish methods, "
        "including coincident fidelities; no fidelity values are displaced. Deterministic comparisons "
        "carry no confidence intervals. The cases are fixed tests, not a sample from a population of matroids."
    )
    return {"figure_id": "fig01", "RQ": "RQ1 and RQ3", "question": "Does correct sampling conceal incorrect coherence?",
            "plot_data": _write_data(root, "fig01", plot), "variants": variants, "caption": caption,
            "source_names": ["scores.csv"],
            "transformations": ["Frozen contract order within each weight regime", "Only categorical vertical marker offsets; fidelity unchanged",
                                "All 72 source score rows retained; no uncertainty invented"]}


def _compact_number(value, _):
    if value == 0:
        return "0"
    if abs(value) >= 1e6:
        return f"{value / 1e6:g}M"
    if abs(value) >= 1e3:
        return f"{value / 1e3:g}k"
    return f"{value:g}"


def _figure_two(root, data):
    core = data["resources"].loc[data["resources"].method.isin(POSITIVE)].copy()
    frame = pd.concat([core, data["arithmetic"]], ignore_index=True, sort=False)
    frame = frame.merge(data["meta"], on="instance_id", how="left", validate="many_to_one")
    frame["resource_scope"] = "preparation only; target verification excluded"
    topologies = [t for t in ["all_to_all", "line"] if t in set(frame.topology)]
    methods = [PROPOSED, COMPILED, ARITHMETIC]
    fig, axes = plt.subplots(2, len(topologies), squeeze=False)
    fig.subplots_adjust(left=0.115, right=0.985, bottom=0.15, top=0.875, wspace=0.30, hspace=0.46)
    fig.legend(handles=_legend(methods), loc="upper center", bbox_to_anchor=(0.53, 0.993),
               ncol=3, frameon=False, columnspacing=0.8, handletextpad=0.35, fontsize=7.3)
    metrics = [("compiled_cx", "CX gates"), ("two_qubit_depth", "Two-qubit depth")]
    for row_index, (metric, label) in enumerate(metrics):
        for column, topology in enumerate(topologies):
            ax = axes[row_index, column]
            current = frame.loc[frame.topology == topology]
            _axis(ax, grid="y")
            for method in methods:
                points = current.loc[current.method == method]
                if points.empty:
                    continue
                s = STYLES[method]
                ax.scatter(points.m, points[metric], marker=s["marker"], s=22 if method == ARITHMETIC else 18,
                           color=s["color"], alpha=0.88, edgecolors="white", linewidths=0.35, zorder=3)
            ax.set_yscale("symlog", base=10, linthresh=1, linscale=0.6)
            maximum = max(1.0, float(current[metric].max()))
            ymax = 10 ** (np.ceil(np.log10(maximum)) + 0.18)
            ax.set_ylim(-0.08, ymax)
            powers = [10 ** k for k in range(0, int(np.ceil(np.log10(ymax))) + 1)]
            ticks = [0] + [v for v in powers if v <= ymax]
            if len(ticks) > 8:
                ticks = [0] + ticks[1::2]
            ax.set_yticks(ticks)
            ax.yaxis.set_major_formatter(FuncFormatter(_compact_number))
            m_values = sorted(current.m.unique().tolist())
            ax.set_xticks(m_values)
            ax.set_xlim(min(m_values) - 0.45, max(m_values) + 0.45)
            ax.set_xlabel("Data qubits m")
            ax.set_ylabel(label + " (symlog)")
            panel = chr(97 + row_index * len(topologies) + column)
            ax.set_title(f"({panel}) {TOPOLOGY_LABELS[topology]}", loc="left", pad=6)
    fig.text(0.52, 0.047, "Exact compiled circuits; coincident points retained. Linear below 1, logarithmic above 1.",
             ha="center", fontsize=7.0)
    fig.text(0.52, 0.020, "The conditional-DPP baseline compiles the prefix tree; arithmetic points are finite microcases.",
             ha="center", fontsize=7.0)
    variants = [_save(fig, root, "fig02_preparation_resources_180mm", 180, 138)]
    all_count = int((frame.topology == "all_to_all").sum())
    line_count = int((frame.topology == "line").sum())
    caption = (
        "Preparation-only resources of the implemented positive-state loaders under the fixed native compiler. "
        "The upper row reports CX gates and the lower row reports depth after restricting the circuit to "
        "two-qubit gates; columns distinguish all-to-all and linear connectivity. Every symbol is an "
        f"actual compiled instance and seed ({all_count} all-to-all and {line_count} linear records, including "
        "the finite arithmetic records where available). Exact overlapping coordinates are retained without "
        "jitter or averaging. The vertical scale is linear below one and logarithmic above one, preserving "
        "zero-cost records. Conditional-DPP prefix compilation has explicitly exponential preprocessing. "
        "The additional reversible arithmetic implementation uses a finite-rank determinant expansion and "
        "a fully charged arithmetic-value rotation table. The comparison concerns the recorded finite "
        "implementations and provides no claim of asymptotic dominance or optimal conditional-DPP cost. "
        "Inverse-target verification is excluded from preparation costs. Full widths, depths, seeds and "
        "compiler settings remain in the companion plotting table."
    )
    return {"figure_id": "fig02", "RQ": "RQ2", "question": "What native preparation resources do the matched finite implementations require?",
            "plot_data": _write_data(root, "fig02", frame), "variants": variants, "caption": caption,
            "source_names": ["resources.csv", "arithmetic_resources.csv", "scores.csv"],
            "transformations": ["Positive-state methods only; signed negative-control resources remain in source CSV",
                                "Join ground-set size and weight regime from scores by exact instance ID",
                                "All compiler seeds and exact coincident points retained; no averaging or jitter",
                                "Symmetric-log axis with linthresh=1; zeros retained"]}


def _figure_three(root, data):
    raw = data["precision"].copy()
    raw["row_kind"] = "individual"
    raw["infidelity_raw"] = 1.0 - raw.fidelity
    raw["infidelity_nonnegative"] = np.maximum(0.0, raw.infidelity_raw)
    raw["infidelity_display"] = np.maximum(FLOOR, raw.infidelity_nonnegative)
    raw["at_display_floor"] = raw.infidelity_nonnegative <= FLOOR
    summary_rows = []
    for (method, bits), group in raw.groupby(["method", "angle_bits"], sort=False):
        for kind, value in [("median", group.infidelity_nonnegative.median()), ("maximum", group.infidelity_nonnegative.max())]:
            summary_rows.append({"instance_id": "ALL_FIXED_INSTANCES", "method": method,
                                 "angle_bits": int(bits), "row_kind": kind,
                                 "infidelity_nonnegative": float(value), "infidelity_display": max(FLOOR, float(value)),
                                 "at_display_floor": bool(value <= FLOOR), "n_instances": len(group)})
    summary = pd.DataFrame(summary_rows)
    plot = pd.concat([raw, summary], ignore_index=True, sort=False)
    maximum = max(FLOOR * 10, float(raw.infidelity_nonnegative.max()))
    ytop = min(1.1, 10 ** (np.ceil(np.log10(maximum)) + 0.25))
    variants = []
    summary_handles = [Line2D([], [], color="#A2A2A2", linewidth=0.65, label="Each fixed instance"),
                       Line2D([], [], color="#333333", marker="o", markersize=3, linewidth=1.6, label="Median"),
                       Line2D([], [], color="#333333", linestyle="--", marker="s", markersize=3, linewidth=1.3, label="Maximum")]
    for single in (False, True):
        if single:
            width, height, suffix = 85, 170, "85mm"
            fig, axes = plt.subplots(2, 1)
            fig.subplots_adjust(left=0.22, right=0.985, bottom=0.205, top=0.855, hspace=0.53)
            fig.legend(handles=summary_handles, loc="upper center", bbox_to_anchor=(0.51, 0.99),
                       ncol=1, frameon=False, labelspacing=0.28, fontsize=7.3)
        else:
            width, height, suffix = 180, 94, "180mm"
            fig, axes = plt.subplots(1, 2)
            fig.subplots_adjust(left=0.10, right=0.985, bottom=0.25, top=0.80, wspace=0.28)
            fig.legend(handles=summary_handles, loc="upper center", bbox_to_anchor=(0.52, 0.99),
                       ncol=3, frameon=False, columnspacing=1.3)
        for panel, (method, ax) in enumerate(zip(POSITIVE, np.atleast_1d(axes).ravel())):
            _axis(ax, grid="y")
            current = raw.loc[raw.method == method]
            for case in data["case_order"]:
                points = current.loc[current.instance_id == case].sort_values("angle_bits")
                ax.plot(points.angle_bits, points.infidelity_display, color="#A2A2A2", alpha=0.62,
                        linewidth=0.55, marker=".", markersize=2.1, zorder=1)
            color = STYLES[method]["color"]
            for kind, linestyle, marker in [("median", "-", "o"), ("maximum", "--", "s")]:
                points = summary.loc[(summary.method == method) & (summary.row_kind == kind)].sort_values("angle_bits")
                ax.plot(points.angle_bits, points.infidelity_display, color=color, linewidth=1.65 if kind == "median" else 1.3,
                        linestyle=linestyle, marker=marker, markersize=3.2, markeredgewidth=0.4,
                        markeredgecolor="white", zorder=3)
            ax.axhline(FLOOR, color="#B8B8B8", linewidth=0.65, linestyle=":", zorder=0)
            ax.set_yscale("log")
            ax.set_ylim(FLOOR / 1.8, ytop)
            ax.set_xlim(min(data["bits"]) - 0.4, max(data["bits"]) + 0.4)
            ax.set_xticks(data["bits"])
            ax.yaxis.set_major_locator(LogLocator(base=10, numticks=6))
            ax.set_xlabel("Rotation-grid bits b")
            ax.set_ylabel("Infidelity, 1 − F")
            title = STYLES[method]["label"] if not single or method == PROPOSED else "Conditional DPP\n(compiled)"
            ax.set_title(f"({chr(97 + panel)}) {title}", loc="left", pad=7)
        if single:
            fig.text(0.54, 0.073, "Values ≤ 10⁻¹⁵ are shown at the floor.\nDescriptive median and maximum;\nno confidence intervals.",
                     ha="center", va="center", fontsize=7.1, linespacing=1.4)
        else:
            fig.text(0.53, 0.083, "Values ≤ 10⁻¹⁵ are shown at the floor; all instance traces are retained.", ha="center", fontsize=7.2)
            fig.text(0.53, 0.035, "Median and maximum describe the fixed suite; neither curve is a confidence bound.", ha="center", fontsize=7.2)
        variants.append(_save(fig, root, "fig03_rotation_precision_" + suffix, width, height))
    caption = (
        "Sensitivity of coherent preparation to a fixed angular quantization grid. Each continuous source "
        "rotation parameter is rounded to the nearest multiple of 2π/2ᵇ; the reversible modulo-3 phase "
        f"oracle is unchanged. Each panel retains all {len(data['case_order'])} fixed instance traces. "
        "The solid marked line is the median infidelity and the dashed marked line is the maximum "
        "infidelity over the same fixed cases at each precision. The summaries are descriptive, not "
        "population estimates or confidence intervals. Numerical infidelities at or below 10⁻¹⁵, "
        "including roundoff-sized negative values of 1−F, are displayed at 10⁻¹⁵; the original fidelities "
        "and raw differences are retained in the plotting table. Straight segments connect only evaluated "
        "grid precisions. The experiment concerns ideal continuous-rotation circuits and is not a "
        "fault-tolerant Clifford+T synthesis benchmark."
    )
    return {"figure_id": "fig03", "RQ": "RQ3", "question": "How does the fixed angular grid affect coherent fidelity across all fixed cases?",
            "plot_data": _write_data(root, "fig03", plot), "variants": variants, "caption": caption,
            "source_names": ["precision.csv"],
            "transformations": ["Raw infidelity=1-fidelity retained verbatim", "Negative roundoff clipped to zero only for descriptive infidelity summaries",
                                "Display floor 1e-15; values and clipping flags retained", "Median and maximum at each precision over all fixed instances",
                                "No smoothing, fitting, confidence bands, or omitted instance traces"]}


def _figure_four(root, data):
    frame = data["shots"].copy()
    cases = [c for c in data["case_order"] if c in set(frame.instance_id)]
    positions = {case: i for i, case in enumerate(cases)}
    offsets = {PROPOSED: -0.18, COMPILED: 0.0, SIGNED: 0.18}
    frame["display_y"] = [positions[case] + offsets[method] for case, method in zip(frame.instance_id, frame.method)]
    frame["display_label"] = [_label(case, regime=True) for case in frame.instance_id]
    fig, ax = plt.subplots()
    fig.subplots_adjust(left=0.25, right=0.985, bottom=0.17, top=0.86)
    fig.legend(handles=_legend(PRIMARY), loc="upper center", bbox_to_anchor=(0.56, 0.985),
               ncol=3, frameon=False, columnspacing=1.0, handletextpad=0.4)
    _axis(ax)
    for y in range(len(cases)):
        ax.axhline(y, color="#EEEEEE", linewidth=0.5, zorder=0)
    for method in PRIMARY:
        points = frame.loc[frame.method == method]
        s = STYLES[method]
        left = np.maximum(0.0, points.zero_frequency.to_numpy() - points.ci_low.to_numpy())
        right = np.maximum(0.0, points.ci_high.to_numpy() - points.zero_frequency.to_numpy())
        ax.errorbar(points.zero_frequency, points.display_y, xerr=np.vstack([left, right]),
                    fmt=s["marker"], color=s["color"], markersize=3.8, markeredgecolor="white",
                    markeredgewidth=0.4, linewidth=1.0, capsize=2.0, capthick=0.8, zorder=3)
    ax.set_yticks(range(len(cases)), labels=[_label(case, regime=True) for case in cases])
    ax.set_ylim(len(cases) - 0.5, -0.65)
    ax.set_xlim(-0.025, 1.035)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
    ax.tick_params(axis="y", length=0, pad=5)
    ax.set_xlabel("All-zero inverse-target witness frequency")
    ax.set_title(f"Finite-shot phase-sensitive verification · {len(cases)} fixed cases", loc="left", pad=9)
    shot_values = sorted(frame.shots.unique().tolist())
    shot_text = f"{shot_values[0]:,} shots per circuit" if len(shot_values) == 1 else "Shot counts are recorded for every circuit"
    fig.text(0.57, 0.035, shot_text + "; exact 95% Clopper–Pearson intervals. U: uniform; W: weighted.",
             ha="center", fontsize=7.1)
    variants = [_save(fig, root, "fig04_finite_shot_witness_180mm", 180, 111)]
    caption = (
        "Finite-shot phase-sensitive verification on the prespecified compiled-circuit subset. "
        "After preparation and inverse-target verification, the frequency of the all-zero full-register "
        "outcome is measured. Points show actual recorded frequencies, and horizontal bars show "
        "two-sided 95% Clopper–Pearson intervals, independently recomputed from integer success counts "
        f"({shot_text.lower()}). All {len(cases)} fixed cases and all three methods are retained. "
        "U and W denote uniform and weighted inputs. Vertical offsets separate methods without altering "
        "frequencies or intervals. Narrow endpoint intervals can be smaller than the symbols at the full "
        "probability scale. The intervals describe measurement uncertainty conditional on each fixed "
        "ideal circuit; the cases are not independent draws from a matroid population. Verification "
        "resources are recorded separately and are excluded from preparation-only costs."
    )
    return {"figure_id": "fig04", "RQ": "RQ3", "question": "Does the executed inverse-target witness distinguish coherence from mere Born sampling?",
            "plot_data": _write_data(root, "fig04", frame), "variants": variants, "caption": caption,
            "source_names": ["shots.csv"],
            "transformations": ["Frozen contract case order; all prespecified witness records retained",
                                "Integer success counts recovered and checked from frequency*shots",
                                "95% Clopper-Pearson interval independently reconciled against scipy.stats.beta",
                                "Only categorical vertical method offsets; no frequency alteration"]}


def generate_figures(root):
    """Generate four evidence figures and return a JSON-serializable manifest."""
    root = Path(root).expanduser().resolve()
    (root / "figures").mkdir(parents=True, exist_ok=True)
    (root / "figure_data").mkdir(parents=True, exist_ok=True)
    _style()
    data = _load_evidence(root)
    script_path = root / "figure_data" / "plot_figures.py"
    if Path(__file__).resolve() != script_path.resolve():
        shutil.copyfile(__file__, script_path)
    source_hashes = {p.name: {"path": str(p.relative_to(root)), "sha256": _digest(p)} for p in data["paths"]}
    results = [_figure_one(root, data), _figure_two(root, data), _figure_three(root, data), _figure_four(root, data)]
    for result in results:
        caption_path = root / "figure_data" / f"{result['figure_id']}_caption_en.txt"
        caption_path.write_text(result.pop("caption") + "\n", encoding="utf-8")
        result["caption"] = {"path": str(caption_path.relative_to(root)), "sha256": _digest(caption_path)}
        provenance = {
            "figure_id": result["figure_id"], "research_question_id": result["RQ"],
            "scientific_question": result["question"], "figure_class": "empirical ideal-circuit simulation results",
            "sources": [source_hashes[name] for name in result.pop("source_names")],
            "plot_data": result["plot_data"], "transformations": result["transformations"],
            "caption": result["caption"], "variants": result["variants"],
            "method_labels": {m: STYLES[m]["label"] for m in STYLES},
            "regeneration_script": {"path": str(script_path.relative_to(root)), "sha256": _digest(script_path)},
            "regeneration_command": "python figure_data/plot_figures.py --root .",
            "population_scope": "Prespecified finite ordered TU/weight cases; no random-population or asymptotic generalization",
            "publisher_profile": "Generic explicit print sizes; final venue artwork compliance not asserted",
            "uncertainty_policy": "Only recorded finite-shot frequencies have independently reconciled binomial confidence intervals",
            "software": {"python": sys.version.split()[0], "numpy": np.__version__,
                         "pandas": pd.__version__, "matplotlib": matplotlib.__version__},
            "automatic_QA": "PASS: schema, finiteness, pairing, actual-shot intervals, vector signatures, editable text, resolution and canvas bounds",
            "manual_visual_QA": "UNVERIFIED_PENDING_ACTUAL_RENDER_INSPECTION",
        }
        provenance_path = root / "figure_data" / f"{result['figure_id']}_provenance.json"
        _dump_json(provenance_path, provenance)
        result["provenance"] = {"path": str(provenance_path.relative_to(root)), "sha256": _digest(provenance_path)}
    manifest = {"status": "GENERATED_AUTO_QA_PASSED_VISUAL_REVIEW_REQUIRED",
                "figure_count": len(results), "figures": results,
                "source_tables": source_hashes,
                "clopper_pearson_max_absolute_reconciliation_error": data["clopper_pearson_max_absolute_reconciliation_error"],
                "manual_visual_QA": "UNVERIFIED_PENDING_ACTUAL_RENDER_INSPECTION"}
    _dump_json(root / "figure_manifest.json", manifest)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    arguments = parser.parse_args()
    result = generate_figures(arguments.root)
    print(json.dumps({"status": result["status"], "figure_count": result["figure_count"]}))
