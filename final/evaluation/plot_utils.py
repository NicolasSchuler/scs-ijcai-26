"""Shared visualization utilities for IJCAI-26 SCS paper figures.

This module provides:
- Publication-quality styling (IJCAI format)
- Colorblind-safe palettes (Okabe-Ito)
- Reusable figure generation functions
- Consistent save utilities

Design philosophy:
- Hero figures for main claims (1×3 FacetGrids)
- Supplementary grids for detailed analysis
- Seaborn-based for modern, clean aesthetics
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    import seaborn as sns
except ImportError:
    sns = None

# =============================================================================
# Color Palettes (Okabe-Ito colorblind-safe)
# =============================================================================

SCHEDULE_COLORS = {
    "exact": "#D55E00",  # vermillion - baseline
    "scs": "#0072B2",    # blue - proposed method
}

DOMAIN_COLORS = {
    "sat": "#4c78a8",     # steel blue
    "gc": "#59a14f",      # green
    "sudoku": "#f58518",  # orange
    "nqueens": "#e15759", # red
}

# Extended palette for ablation schedules (E3)
ABLATION_COLORS = {
    "exact": "#D55E00",
    "scs": "#0072B2",
    "always-k1": "#CC79A7",    # pink
    "beta-squared": "#009E73", # teal
    "const-5%": "#F0E442",     # yellow
    "const-10%": "#56B4E9",    # sky blue
    "const-avgk": "#E69F00",   # amber
    "scs-front": "#999999",    # gray
}

DOMAIN_ORDER = ["sat", "gc", "sudoku", "nqueens"]
DOMAIN_LABELS = {
    "sat": "SAT",
    "gc": "Graph Coloring",
    "sudoku": "Sudoku",
    "nqueens": "N-Queens",
}

# =============================================================================
# Publication Styling
# =============================================================================

# IJCAI column widths
SINGLE_COL_WIDTH = 3.35  # inches
DOUBLE_COL_WIDTH = 7.0   # inches

# Standard figure heights
STANDARD_HEIGHT = 2.5
COMPACT_HEIGHT = 2.0


def set_pub_style(
    font_size: int = 10,
    font_family: str = "serif",
    use_latex: bool = False,
) -> None:
    """Configure matplotlib for publication-quality figures.

    Args:
        font_size: Base font size (IJCAI recommends 10pt)
        font_family: Font family ("serif" for Times-like)
        use_latex: Whether to use LaTeX rendering (slower but higher quality)
    """
    style_params = {
        # Font settings
        "font.family": font_family,
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "font.size": font_size,
        "axes.labelsize": font_size,
        "axes.titlesize": font_size,
        "legend.fontsize": font_size - 1,
        "xtick.labelsize": font_size - 1,
        "ytick.labelsize": font_size - 1,

        # PDF/PS font embedding
        "pdf.fonttype": 42,  # TrueType (editable in Illustrator)
        "ps.fonttype": 42,

        # Figure aesthetics
        "axes.linewidth": 0.8,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "grid.linewidth": 0.5,

        # Legend
        "legend.frameon": True,
        "legend.framealpha": 0.9,
        "legend.edgecolor": "0.8",

        # Tight layout
        "figure.constrained_layout.use": True,

        # Savefig
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
    }

    if use_latex:
        style_params.update({
            "text.usetex": True,
            "text.latex.preamble": r"\usepackage{amsmath}\usepackage{amssymb}",
        })

    plt.rcParams.update(style_params)

    if sns is not None:
        sns.set_style("whitegrid", {
            "axes.edgecolor": "0.2",
            "grid.color": "0.9",
        })


def save_fig(
    fig: plt.Figure,
    path: str | Path,
    formats: tuple[str, ...] = ("pdf", "png"),
    dpi: int = 300,
) -> list[Path]:
    """Save figure in multiple formats.

    Args:
        fig: Matplotlib figure
        path: Output path (extension will be replaced)
        formats: Output formats
        dpi: DPI for raster formats

    Returns:
        List of saved file paths
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    saved = []
    for fmt in formats:
        out = path.with_suffix(f".{fmt}")
        fig.savefig(out, format=fmt, dpi=dpi if fmt in ("png", "jpg") else None)
        saved.append(out)

    return saved


# =============================================================================
# Data Preparation Utilities
# =============================================================================

def prepare_paired_data(
    df: pd.DataFrame,
    baseline_group: str = "E1",
    scs_group: str | None = None,
    merge_cols: list[str] | None = None,
) -> pd.DataFrame:
    """Prepare paired (Exact vs SCS) comparison data.

    Args:
        df: DataFrame with experiment results
        baseline_group: Experiment group for Exact baseline
        scs_group: Experiment group for SCS (None = same as baseline)
        merge_cols: Columns to merge on (default: instance_label, beta_max, seed)

    Returns:
        DataFrame with paired results (suffixes: _exact, _scs)
    """
    if merge_cols is None:
        merge_cols = ["instance_label", "beta_max", "seed"]
        if "instance_seed" in df.columns and df["instance_seed"].notna().any():
            merge_cols.insert(1, "instance_seed")

    exact = df[
        (df["experiment_group"] == baseline_group) &
        (df["schedule_type"] == "exact")
    ].copy()

    scs_grp = scs_group if scs_group else baseline_group
    scs = df[
        (df["experiment_group"] == scs_grp) &
        (df["schedule_type"] == "scs")
    ].copy()

    pairs = scs.merge(exact, on=merge_cols, suffixes=("_scs", "_exact"), how="inner")
    return pairs


def compute_quality_margin(
    pairs: pd.DataFrame,
    viol_col_scs: str = "final_violations_scs",
    viol_col_exact: str = "final_violations_exact",
    epsilon: float = 0.5,
) -> pd.Series:
    """Compute quality margin (Δ_Q = V_SCS - V_exact).

    For near-zero violations, uses epsilon smoothing to avoid division issues.

    Args:
        pairs: Paired data from prepare_paired_data
        viol_col_scs: Column name for SCS violations
        viol_col_exact: Column name for Exact violations
        epsilon: Smoothing constant for near-zero values

    Returns:
        Series with quality margin values
    """
    v_scs = pairs[viol_col_scs].values
    v_exact = pairs[viol_col_exact].values

    # Simple difference (negative = SCS better)
    margin = v_scs - v_exact
    return pd.Series(margin, index=pairs.index, name="quality_margin")


def compute_savings_pct(
    pairs: pd.DataFrame,
    metric_col_scs: str = "total_constraint_checks_scs",
    metric_col_exact: str = "total_constraint_checks_exact",
) -> pd.Series:
    """Compute savings percentage: 100 * (1 - SCS/Exact).

    Positive values indicate SCS uses less compute.
    """
    ratio = pairs[metric_col_scs] / pairs[metric_col_exact]
    savings = 100.0 * (1.0 - ratio)
    return pd.Series(savings, index=pairs.index, name="savings_pct")


# =============================================================================
# Hero Figure: Compute-Quality Tradeoff (Figure 1)
# =============================================================================

def plot_hero_savings_vs_success(
    df: pd.DataFrame,
    ax: plt.Axes | None = None,
    figsize: tuple[float, float] | None = None,
    title: str | None = None,
) -> plt.Figure:
    """Create hero figure showing savings vs success rate comparison.

    This is the recommended "Figure 1" showing the core claim:
    SCS achieves compute savings while maintaining quality parity.

    Args:
        df: DataFrame with domain, schedule_type, total_constraint_checks,
            final_violations_best, target_violations columns
        ax: Axes to plot on
        figsize: Figure size
        title: Figure title

    Returns:
        Figure object
    """
    if ax is None:
        figsize = figsize or (DOUBLE_COL_WIDTH, STANDARD_HEIGHT)
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.get_figure()

    # Compute per-domain summary
    domains = df["domain"].unique()
    domain_data = []

    for domain in domains:
        dom_df = df[df["domain"] == domain]

        for schedule in ["exact", "scs"]:
            sched_df = dom_df[dom_df["schedule_type"] == schedule]
            if sched_df.empty:
                continue

            # Success rate
            if "final_violations_best" in sched_df.columns:
                successes = (sched_df["final_violations_best"] <= sched_df["target_violations"]).sum()
            else:
                successes = (sched_df["final_violations"] <= sched_df.get("target_violations", 0)).sum()
            success_rate = successes / len(sched_df)

            # Mean checks
            mean_checks = sched_df["total_constraint_checks"].mean()

            domain_data.append({
                "domain": domain,
                "schedule_type": schedule,
                "success_rate": success_rate,
                "mean_checks": mean_checks,
                "n": len(sched_df),
            })

    summary = pd.DataFrame(domain_data)

    # Compute savings per domain
    for domain in domains:
        dom_summary = summary[summary["domain"] == domain]
        exact_checks = dom_summary[dom_summary["schedule_type"] == "exact"]["mean_checks"].iloc[0]
        scs_checks = dom_summary[dom_summary["schedule_type"] == "scs"]["mean_checks"].iloc[0]
        savings = 100 * (1 - scs_checks / exact_checks)
        summary.loc[(summary["domain"] == domain) & (summary["schedule_type"] == "scs"), "savings_pct"] = savings

    # Plot grouped bars with success rate
    x = np.arange(len(domains))
    width = 0.35

    for i, schedule in enumerate(["exact", "scs"]):
        sched_summary = summary[summary["schedule_type"] == schedule]
        rates = [sched_summary[sched_summary["domain"] == d]["success_rate"].iloc[0] for d in domains]
        offset = (i - 0.5) * width
        color = SCHEDULE_COLORS.get(schedule, "#999999")
        label = "Exact" if schedule == "exact" else "SCS"

        bars = ax.bar(x + offset, rates, width, color=color, label=label, alpha=0.85)

        # Add savings annotation for SCS bars
        if schedule == "scs":
            for j, (bar, domain) in enumerate(zip(bars, domains)):
                savings = summary[(summary["domain"] == domain) & (summary["schedule_type"] == "scs")]["savings_pct"].iloc[0]
                ax.annotate(
                    f"{savings:.0f}%\nsaved",
                    xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                    ha="center", va="bottom",
                    fontsize=8,
                    color=SCHEDULE_COLORS["scs"],
                )

    ax.set_xticks(x)
    ax.set_xticklabels([DOMAIN_LABELS.get(d, d) for d in domains])
    ax.set_ylabel("Success Rate")
    ax.set_ylim(0, 1)
    ax.legend(loc="upper right")

    if title:
        ax.set_title(title)

    return fig


def plot_compute_quality_tradeoff(
    pairs: pd.DataFrame,
    ax: plt.Axes | None = None,
    domain_col: str = "domain_scs",
    figsize: tuple[float, float] | None = None,
    show_parity_line: bool = True,
    show_parity_band: float | None = 0.05,
    title: str | None = None,
) -> plt.Figure:
    """Create hero compute-quality tradeoff scatter plot.

    Args:
        pairs: Paired data with savings_pct and quality_margin columns
        ax: Axes to plot on (creates new figure if None)
        domain_col: Column containing domain labels
        figsize: Figure size (default: double-column × standard height)
        show_parity_line: Show y=0 reference line
        show_parity_band: Show ±band around parity (None to disable)
        title: Figure title

    Returns:
        Figure object
    """
    if "savings_pct" not in pairs.columns:
        pairs = pairs.copy()
        pairs["savings_pct"] = compute_savings_pct(pairs)
    if "quality_margin" not in pairs.columns:
        pairs = pairs.copy()
        pairs["quality_margin"] = compute_quality_margin(pairs)

    if ax is None:
        figsize = figsize or (DOUBLE_COL_WIDTH, STANDARD_HEIGHT)
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.get_figure()

    # Plot by domain
    domains = pairs[domain_col].unique()
    for domain in sorted(domains, key=lambda d: DOMAIN_ORDER.index(d) if d in DOMAIN_ORDER else 99):
        mask = pairs[domain_col] == domain
        color = DOMAIN_COLORS.get(domain, "#999999")
        label = DOMAIN_LABELS.get(domain, domain)

        ax.scatter(
            pairs.loc[mask, "savings_pct"],
            pairs.loc[mask, "quality_margin"],
            c=color,
            label=label,
            s=30,
            alpha=0.6,
            edgecolors="white",
            linewidths=0.5,
        )

    # Reference lines
    if show_parity_line:
        ax.axhline(0, color="black", linewidth=1, linestyle="-", zorder=1)
    if show_parity_band:
        ax.axhspan(-show_parity_band, show_parity_band,
                   color="green", alpha=0.1, zorder=0, label="Quality parity (±5%)")
    ax.axvline(0, color="gray", linewidth=0.5, linestyle="--", alpha=0.5)

    ax.set_xlabel("Compute savings (%)")
    ax.set_ylabel("Quality margin (Δ violations)")
    if title:
        ax.set_title(title)

    ax.legend(loc="upper left", framealpha=0.9)

    return fig


def plot_compute_quality_facet(
    pairs: pd.DataFrame,
    domain_col: str = "domain_scs",
    figsize: tuple[float, float] | None = None,
    col_wrap: int | None = None,
) -> plt.Figure:
    """Create 1×3 FacetGrid for compute-quality tradeoff (one panel per domain).

    This is the recommended "Hero Figure 1" for the paper.

    Args:
        pairs: Paired data with required columns
        domain_col: Column containing domain labels
        figsize: Figure size (default: double-column width)
        col_wrap: Number of columns before wrapping

    Returns:
        Figure object
    """
    if sns is None:
        raise ImportError("seaborn required for FacetGrid plots")

    if "savings_pct" not in pairs.columns:
        pairs = pairs.copy()
        pairs["savings_pct"] = compute_savings_pct(pairs)
    if "quality_margin" not in pairs.columns:
        pairs = pairs.copy()
        pairs["quality_margin"] = compute_quality_margin(pairs)

    # Sort domains
    pairs = pairs.copy()
    pairs["_domain_order"] = pairs[domain_col].map(
        lambda d: DOMAIN_ORDER.index(d) if d in DOMAIN_ORDER else 99
    )
    pairs = pairs.sort_values("_domain_order")
    pairs["domain_label"] = pairs[domain_col].map(
        lambda d: DOMAIN_LABELS.get(d, d)
    )

    n_domains = pairs[domain_col].nunique()
    aspect = 1.0
    height = STANDARD_HEIGHT

    g = sns.FacetGrid(
        pairs,
        col="domain_label",
        col_wrap=col_wrap or n_domains,
        height=height,
        aspect=aspect,
        sharex=True,
        sharey=True,
    )

    def _scatter(data, **kwargs):
        ax = plt.gca()
        domain = data[domain_col].iloc[0] if len(data) > 0 else "unknown"
        color = DOMAIN_COLORS.get(domain, "#999999")

        ax.scatter(
            data["savings_pct"],
            data["quality_margin"],
            c=color,
            s=25,
            alpha=0.5,
            edgecolors="white",
            linewidths=0.3,
        )

        # Reference lines
        ax.axhline(0, color="black", linewidth=1, zorder=1)
        ax.axhspan(-0.5, 0.5, color="green", alpha=0.08, zorder=0)
        ax.axvline(0, color="gray", linewidth=0.5, linestyle="--", alpha=0.5)

    g.map_dataframe(_scatter)
    g.set_axis_labels("Compute savings (%)", "Quality margin (Δ violations)")
    g.set_titles("{col_name}")

    return g.figure


# =============================================================================
# Convergence Trajectories (Figure 2)
# =============================================================================

def plot_convergence_trajectories(
    cp_df: pd.DataFrame,
    domain: str,
    instance_label: str,
    beta_max: float,
    ax: plt.Axes | None = None,
    normalize_x: bool = True,
    log_y: bool = True,
    show_uncertainty: bool = True,
    figsize: tuple[float, float] | None = None,
) -> plt.Figure:
    """Plot convergence trajectories (violations vs normalized time).

    Args:
        cp_df: Checkpoint DataFrame with columns:
            - schedule_type, domain, instance_label, beta_max
            - t (normalized time), violations_mean, violations_std (optional)
        domain: Domain to plot
        instance_label: Instance to plot
        beta_max: Beta value to filter
        ax: Axes to plot on
        normalize_x: Whether x-axis is already normalized (0-1)
        log_y: Log scale for y-axis
        show_uncertainty: Show shaded uncertainty bands
        figsize: Figure size

    Returns:
        Figure object
    """
    if ax is None:
        figsize = figsize or (SINGLE_COL_WIDTH, STANDARD_HEIGHT)
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.get_figure()

    # Filter data
    mask = (
        (cp_df["domain"] == domain) &
        (cp_df["instance_label"] == instance_label) &
        (cp_df["beta_max"] == beta_max)
    )
    data = cp_df[mask].copy()

    if data.empty:
        ax.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes)
        return fig

    x_col = "t" if normalize_x else "checks_so_far"

    for schedule in ["exact", "scs"]:
        sched_data = data[data["schedule_type"] == schedule]
        if sched_data.empty:
            continue

        # Aggregate across seeds
        agg = sched_data.groupby(x_col).agg(
            mean=("violations_mean", "mean"),
            std=("violations_mean", "std"),
        ).reset_index()

        color = SCHEDULE_COLORS.get(schedule, "#999999")
        label = "Exact" if schedule == "exact" else "SCS"

        ax.plot(agg[x_col], agg["mean"], color=color, label=label, linewidth=1.5)

        if show_uncertainty and "std" in agg.columns:
            ax.fill_between(
                agg[x_col],
                agg["mean"] - agg["std"],
                agg["mean"] + agg["std"],
                color=color,
                alpha=0.2,
            )

    if log_y:
        ax.set_yscale("log")

    xlabel = "Normalized time $t$" if normalize_x else "Constraint checks"
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Mean violations")
    ax.legend(loc="upper right")

    return fig


def plot_convergence_facet(
    cp_df: pd.DataFrame,
    experiment_group: str = "E1",
    normalize_x: bool = True,
    log_y: bool = True,
    figsize: tuple[float, float] | None = None,
    n_bins: int = 20,
) -> plt.Figure:
    """Create 1×3 FacetGrid for convergence trajectories.

    This is the recommended "Figure 2" for the paper.
    Shows aggregated mean trajectories with uncertainty bands.

    Args:
        cp_df: Checkpoint DataFrame
        experiment_group: Which experiment group to plot
        normalize_x: Use normalized time (0-1) on x-axis
        log_y: Use log scale for y-axis
        figsize: Figure size
        n_bins: Number of bins for smoothing trajectories
    """
    if sns is None:
        raise ImportError("seaborn required for FacetGrid plots")

    # Filter to experiment group
    data = cp_df[cp_df["experiment_group"] == experiment_group].copy()

    if data.empty:
        fig, ax = plt.subplots(figsize=(DOUBLE_COL_WIDTH, STANDARD_HEIGHT))
        ax.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes)
        return fig

    x_col = "t" if normalize_x else "checks_so_far"

    # Bin the x values for smoother aggregation
    if normalize_x:
        data["t_bin"] = pd.cut(data[x_col], bins=n_bins, labels=False)
        data["t_bin_center"] = data["t_bin"] * (1.0 / n_bins) + (0.5 / n_bins)
        bin_col = "t_bin_center"
    else:
        data["t_bin"] = pd.qcut(data[x_col], q=n_bins, labels=False, duplicates="drop")
        bin_centers = data.groupby("t_bin")[x_col].mean()
        data["t_bin_center"] = data["t_bin"].map(bin_centers)
        bin_col = "t_bin_center"

    # Aggregate per (domain, schedule, bin)
    agg = data.groupby(["domain", "schedule_type", bin_col]).agg(
        violations_mean=("violations_mean", "mean"),
        violations_std=("violations_mean", "std"),
        violations_sem=("violations_mean", "sem"),
        n=("violations_mean", "count"),
    ).reset_index()

    # Fill NaN std with 0
    agg["violations_std"] = agg["violations_std"].fillna(0)
    agg["violations_sem"] = agg["violations_sem"].fillna(0)

    # Sort by domain order
    agg["_domain_order"] = agg["domain"].map(
        lambda d: DOMAIN_ORDER.index(d) if d in DOMAIN_ORDER else 99
    )
    agg = agg.sort_values(["_domain_order", bin_col])

    n_domains = agg["domain"].nunique()

    fig, axes = plt.subplots(
        1, n_domains,
        figsize=figsize or (DOUBLE_COL_WIDTH, COMPACT_HEIGHT),
        sharey=True,
    )
    if n_domains == 1:
        axes = [axes]

    domains = agg.sort_values("_domain_order")["domain"].unique()

    for ax, domain in zip(axes, domains):
        dom_data = agg[agg["domain"] == domain]

        for schedule in ["exact", "scs"]:
            sched_data = dom_data[dom_data["schedule_type"] == schedule].sort_values(bin_col)
            if sched_data.empty:
                continue

            color = SCHEDULE_COLORS.get(schedule, "#999999")
            label = "Exact" if schedule == "exact" else "SCS"

            x_vals = sched_data[bin_col].values
            y_vals = sched_data["violations_mean"].values
            y_std = sched_data["violations_std"].values

            ax.plot(x_vals, y_vals, color=color, label=label, linewidth=2)

            # Use ±1 std for uncertainty band (clamp to positive for log scale)
            y_lower = np.maximum(y_vals - y_std, 0.1 if log_y else 0)
            y_upper = y_vals + y_std

            ax.fill_between(x_vals, y_lower, y_upper, color=color, alpha=0.2)

        if log_y:
            ax.set_yscale("log")

        ax.set_title(DOMAIN_LABELS.get(domain, domain))
        ax.set_xlabel("Normalized time $t$" if normalize_x else "Checks")
        if ax == axes[0]:
            ax.set_ylabel("Mean violations")
            ax.legend(loc="upper right", fontsize=8)

        ax.grid(True, alpha=0.3)

    fig.tight_layout()
    return fig


# =============================================================================
# Success Rate Comparison (Figure 3)
# =============================================================================

def plot_success_rate_comparison(
    summary_df: pd.DataFrame,
    experiment_group: str = "E1",
    ax: plt.Axes | None = None,
    figsize: tuple[float, float] | None = None,
) -> plt.Figure:
    """Create grouped bar/point plot for success rate comparison.

    Args:
        summary_df: Summary DataFrame with columns:
            - domain, schedule_type, success_rate, success_ci_low, success_ci_high
        experiment_group: Which experiment group to plot
        ax: Axes to plot on
        figsize: Figure size

    Returns:
        Figure object
    """
    if ax is None:
        figsize = figsize or (SINGLE_COL_WIDTH, STANDARD_HEIGHT)
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.get_figure()

    data = summary_df[summary_df["experiment_group"] == experiment_group].copy()

    if data.empty:
        ax.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes)
        return fig

    # Get unique domains in order
    data["_domain_order"] = data["domain"].map(
        lambda d: DOMAIN_ORDER.index(d) if d in DOMAIN_ORDER else 99
    )
    data = data.sort_values("_domain_order")
    domains = data["domain"].unique()

    x = np.arange(len(domains))
    width = 0.35

    for i, schedule in enumerate(["exact", "scs"]):
        sched_data = data[data["schedule_type"] == schedule]
        if sched_data.empty:
            continue

        # Match order to domains
        rates = []
        ci_low = []
        ci_high = []
        for domain in domains:
            dom_row = sched_data[sched_data["domain"] == domain]
            if len(dom_row) > 0:
                rates.append(dom_row["success_rate"].iloc[0])
                ci_low.append(dom_row.get("success_ci_low", dom_row["success_rate"]).iloc[0])
                ci_high.append(dom_row.get("success_ci_high", dom_row["success_rate"]).iloc[0])
            else:
                rates.append(0)
                ci_low.append(0)
                ci_high.append(0)

        rates = np.array(rates)
        ci_low = np.array(ci_low)
        ci_high = np.array(ci_high)

        offset = (i - 0.5) * width
        color = SCHEDULE_COLORS.get(schedule, "#999999")
        label = "Exact" if schedule == "exact" else "SCS"

        ax.bar(
            x + offset, rates,
            width=width,
            color=color,
            label=label,
            alpha=0.85,
        )

        ax.errorbar(
            x + offset, rates,
            yerr=[rates - ci_low, ci_high - rates],
            fmt="none",
            ecolor="black",
            capsize=3,
            linewidth=1,
        )

    ax.set_xticks(x)
    ax.set_xticklabels([DOMAIN_LABELS.get(d, d) for d in domains])
    ax.set_ylabel("Success rate")
    ax.set_ylim(0, 1)
    ax.legend(loc="upper right")

    return fig


def plot_success_rate_facet(
    summary_df: pd.DataFrame,
    experiment_group: str = "E1",
    figsize: tuple[float, float] | None = None,
) -> plt.Figure:
    """Create 1×3 pointplot for success rates (one panel per domain)."""
    if sns is None:
        raise ImportError("seaborn required for this plot")

    data = summary_df[summary_df["experiment_group"] == experiment_group].copy()

    if data.empty:
        fig, ax = plt.subplots(figsize=(DOUBLE_COL_WIDTH, COMPACT_HEIGHT))
        ax.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes)
        return fig

    data["domain_label"] = data["domain"].map(lambda d: DOMAIN_LABELS.get(d, d))
    data["_domain_order"] = data["domain"].map(
        lambda d: DOMAIN_ORDER.index(d) if d in DOMAIN_ORDER else 99
    )
    data = data.sort_values("_domain_order")

    n_domains = data["domain"].nunique()
    figsize = figsize or (DOUBLE_COL_WIDTH, COMPACT_HEIGHT)

    fig, axes = plt.subplots(1, n_domains, figsize=figsize, sharey=True)
    if n_domains == 1:
        axes = [axes]

    for ax, (domain, dom_data) in zip(axes, data.groupby("domain", sort=False)):
        for schedule in ["exact", "scs"]:
            sched_row = dom_data[dom_data["schedule_type"] == schedule]
            if sched_row.empty:
                continue

            rate = sched_row["success_rate"].iloc[0]
            ci_low = sched_row.get("success_ci_low", pd.Series([rate])).iloc[0]
            ci_high = sched_row.get("success_ci_high", pd.Series([rate])).iloc[0]

            color = SCHEDULE_COLORS.get(schedule, "#999999")
            label = "Exact" if schedule == "exact" else "SCS"
            x_pos = 0 if schedule == "exact" else 1

            ax.errorbar(
                x_pos, rate,
                yerr=[[rate - ci_low], [ci_high - rate]],
                fmt="o",
                color=color,
                markersize=8,
                capsize=4,
                label=label,
            )

        ax.set_xlim(-0.5, 1.5)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Exact", "SCS"])
        ax.set_title(DOMAIN_LABELS.get(domain, domain))
        ax.set_ylim(0, 1)

        if ax == axes[0]:
            ax.set_ylabel("Success rate")

    fig.tight_layout()
    return fig


# =============================================================================
# Supplementary: Ablation Heatmaps (E3)
# =============================================================================

def plot_ablation_heatmap(
    summary_df: pd.DataFrame,
    metric: str = "success_rate",
    domain: str | None = None,
    ax: plt.Axes | None = None,
    figsize: tuple[float, float] | None = None,
    cmap: str = "RdYlGn",
    annot: bool = True,
) -> plt.Figure:
    """Create heatmap for ablation study results (E3).

    Args:
        summary_df: Summary with schedule_type, domain, and metric columns
        metric: Which metric to display (success_rate, auc_budget_median, etc.)
        domain: Filter to specific domain (None = all)
        ax: Axes to plot on
        figsize: Figure size
        cmap: Colormap
        annot: Show values in cells

    Returns:
        Figure object
    """
    if sns is None:
        raise ImportError("seaborn required for heatmap")

    data = summary_df[summary_df["experiment_group"] == "E3"].copy()
    if domain:
        data = data[data["domain"] == domain]

    if data.empty:
        if ax is None:
            fig, ax = plt.subplots(figsize=figsize or (6, 4))
        else:
            fig = ax.get_figure()
        ax.text(0.5, 0.5, "No E3 data", ha="center", va="center", transform=ax.transAxes)
        return fig

    # Pivot: rows = schedules, columns = domains (or instances)
    if domain:
        pivot = data.pivot_table(
            values=metric,
            index="schedule_type",
            columns="instance_label",
            aggfunc="mean",
        )
    else:
        pivot = data.pivot_table(
            values=metric,
            index="schedule_type",
            columns="domain",
            aggfunc="mean",
        )

    if ax is None:
        figsize = figsize or (max(6, pivot.shape[1] * 1.5), max(4, pivot.shape[0] * 0.5))
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.get_figure()

    # Determine vmin/vmax based on metric
    if metric == "success_rate":
        vmin, vmax = 0, 1
    elif "auc" in metric.lower():
        vmin, vmax = 0, 1
    else:
        vmin, vmax = None, None

    sns.heatmap(
        pivot,
        ax=ax,
        cmap=cmap,
        annot=annot,
        fmt=".2f",
        vmin=vmin,
        vmax=vmax,
        linewidths=0.5,
        cbar_kws={"label": metric},
    )

    title = f"E3 Ablation: {metric}"
    if domain:
        title += f" ({DOMAIN_LABELS.get(domain, domain)})"
    ax.set_title(title)
    ax.set_ylabel("Schedule")
    ax.set_xlabel("Domain" if not domain else "Instance")

    return fig


# =============================================================================
# Supplementary: Sensitivity Line Plots (E4)
# =============================================================================

def plot_sensitivity_curves(
    df: pd.DataFrame,
    metric: str = "success_rate",
    domain: str | None = None,
    ax: plt.Axes | None = None,
    figsize: tuple[float, float] | None = None,
    show_iqr: bool = True,
) -> plt.Figure:
    """Plot hyperparameter sensitivity curves (E4).

    Args:
        df: DataFrame with param_name, param_value, and metric columns
        metric: Which metric to plot
        domain: Filter to specific domain
        ax: Axes to plot on
        figsize: Figure size
        show_iqr: Show IQR bands

    Returns:
        Figure object
    """
    data = df[df["experiment_group"] == "E4"].copy()
    if domain:
        data = data[data["domain"] == domain]

    if data.empty or "param_name" not in data.columns:
        if ax is None:
            fig, ax = plt.subplots(figsize=figsize or (SINGLE_COL_WIDTH, STANDARD_HEIGHT))
        else:
            fig = ax.get_figure()
        ax.text(0.5, 0.5, "No E4 sensitivity data", ha="center", va="center", transform=ax.transAxes)
        return fig

    # Get unique parameters
    params = data["param_name"].dropna().unique()

    if ax is None:
        n_params = len(params)
        figsize = figsize or (DOUBLE_COL_WIDTH, STANDARD_HEIGHT)
        fig, axes = plt.subplots(1, max(1, n_params), figsize=figsize, sharey=True)
        if n_params <= 1:
            axes = [axes]
    else:
        fig = ax.get_figure()
        axes = [ax]
        params = params[:1] if len(params) > 0 else []

    for ax, param in zip(axes, params):
        param_data = data[data["param_name"] == param].copy()

        if domain:
            domains = [domain]
        else:
            domains = param_data["domain"].unique()

        for dom in domains:
            dom_data = param_data[param_data["domain"] == dom]
            if dom_data.empty:
                continue

            agg = dom_data.groupby("param_value")[metric].agg(["mean", "std", "median",
                                                               lambda x: x.quantile(0.25),
                                                               lambda x: x.quantile(0.75)])
            agg.columns = ["mean", "std", "median", "q25", "q75"]
            agg = agg.reset_index()

            color = DOMAIN_COLORS.get(dom, "#999999")
            label = DOMAIN_LABELS.get(dom, dom)

            ax.plot(agg["param_value"], agg["mean"], color=color, label=label, linewidth=1.5)

            if show_iqr:
                ax.fill_between(
                    agg["param_value"],
                    agg["q25"],
                    agg["q75"],
                    color=color,
                    alpha=0.2,
                )

        ax.set_xlabel(param)
        ax.set_title(f"Sensitivity: {param}")
        if ax == axes[0]:
            ax.set_ylabel(metric)
        ax.legend(loc="best", fontsize=8)

    fig.tight_layout()
    return fig


# =============================================================================
# Supplementary: TTT Distribution Plots
# =============================================================================

def plot_ttt_violin(
    df: pd.DataFrame,
    domain: str | None = None,
    experiment_group: str = "E1",
    ax: plt.Axes | None = None,
    figsize: tuple[float, float] | None = None,
    log_scale: bool = True,
) -> plt.Figure:
    """Create violin plot of TTT distributions.

    Args:
        df: DataFrame with ttt_checks column
        domain: Filter to specific domain
        experiment_group: Which experiment group
        ax: Axes to plot on
        figsize: Figure size
        log_scale: Use log scale for y-axis

    Returns:
        Figure object
    """
    if sns is None:
        raise ImportError("seaborn required for violin plot")

    data = df[df["experiment_group"] == experiment_group].copy()
    if domain:
        data = data[data["domain"] == domain]

    # Remove NaN TTT values
    data = data[data["ttt_checks"].notna()]

    if data.empty:
        if ax is None:
            fig, ax = plt.subplots(figsize=figsize or (SINGLE_COL_WIDTH, STANDARD_HEIGHT))
        else:
            fig = ax.get_figure()
        ax.text(0.5, 0.5, "No TTT data", ha="center", va="center", transform=ax.transAxes)
        return fig

    if ax is None:
        figsize = figsize or (DOUBLE_COL_WIDTH, STANDARD_HEIGHT)
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.get_figure()

    if log_scale:
        data = data.copy()
        data["ttt_log"] = np.log10(data["ttt_checks"])
        y_col = "ttt_log"
        ylabel = "log₁₀(TTT checks)"
    else:
        y_col = "ttt_checks"
        ylabel = "TTT (constraint checks)"

    palette = {s: SCHEDULE_COLORS.get(s, "#999999") for s in data["schedule_type"].unique()}

    sns.violinplot(
        data=data,
        x="domain" if not domain else "instance_label",
        y=y_col,
        hue="schedule_type",
        palette=palette,
        ax=ax,
        inner="box",
        cut=0,
    )

    # Overlay strip plot
    sns.stripplot(
        data=data,
        x="domain" if not domain else "instance_label",
        y=y_col,
        hue="schedule_type",
        palette=palette,
        ax=ax,
        dodge=True,
        alpha=0.3,
        size=3,
        legend=False,
    )

    ax.set_ylabel(ylabel)
    ax.set_xlabel("")
    ax.legend(title="Schedule", loc="upper right")

    return fig


def plot_ttt_ecdf(
    df: pd.DataFrame,
    domain: str | None = None,
    experiment_group: str = "E1",
    ax: plt.Axes | None = None,
    figsize: tuple[float, float] | None = None,
) -> plt.Figure:
    """Create ECDF plot for TTT distributions.

    Args:
        df: DataFrame with ttt_checks column
        domain: Filter to specific domain
        experiment_group: Which experiment group
        ax: Axes to plot on
        figsize: Figure size

    Returns:
        Figure object
    """
    if sns is None:
        raise ImportError("seaborn required for ECDF plot")

    data = df[df["experiment_group"] == experiment_group].copy()
    if domain:
        data = data[data["domain"] == domain]

    data = data[data["ttt_checks"].notna()]

    if data.empty:
        if ax is None:
            fig, ax = plt.subplots(figsize=figsize or (SINGLE_COL_WIDTH, STANDARD_HEIGHT))
        else:
            fig = ax.get_figure()
        ax.text(0.5, 0.5, "No TTT data", ha="center", va="center", transform=ax.transAxes)
        return fig

    if ax is None:
        figsize = figsize or (SINGLE_COL_WIDTH, STANDARD_HEIGHT)
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.get_figure()

    palette = {s: SCHEDULE_COLORS.get(s, "#999999") for s in data["schedule_type"].unique()}

    sns.ecdfplot(
        data=data,
        x="ttt_checks",
        hue="schedule_type",
        palette=palette,
        ax=ax,
    )

    ax.set_xlabel("TTT (constraint checks)")
    ax.set_ylabel("ECDF")
    ax.legend(title="Schedule", loc="lower right")

    return fig
