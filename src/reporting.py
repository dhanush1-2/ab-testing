import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots


def _ensure_dir(output_dir: str) -> None:
    os.makedirs(output_dir, exist_ok=True)


def plot_funnel(funnel_df: pd.DataFrame, output_dir: str = "./reports/") -> None:
    """Grouped bar chart: control vs treatment at each funnel stage."""
    _ensure_dir(output_dir)

    stages = ["page_views", "add_to_cart", "checkout_started", "checkout_completed"]
    stage_labels = ["Page View", "Add to Cart", "Checkout Started", "Checkout Completed"]

    ctrl = funnel_df[funnel_df["group_name"] == "control"].iloc[0]
    trt = funnel_df[funnel_df["group_name"] == "treatment"].iloc[0]

    ctrl_vals = [ctrl[s] for s in stages]
    trt_vals = [trt[s] for s in stages]

    x = np.arange(len(stages))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 6))
    bars1 = ax.bar(x - width / 2, ctrl_vals, width, label="Control", color="#4C72B0", alpha=0.85)
    bars2 = ax.bar(x + width / 2, trt_vals, width, label="Treatment", color="#DD8452", alpha=0.85)

    ax.set_xlabel("Funnel Stage", fontsize=12)
    ax.set_ylabel("Unique Users", fontsize=12)
    ax.set_title("Checkout Funnel: Control vs Treatment", fontsize=14)
    ax.set_xticks(x)
    ax.set_xticklabels(stage_labels, fontsize=10)
    ax.legend(fontsize=11)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{int(v):,}"))

    for bar in bars1:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 50,
                f"{int(bar.get_height()):,}", ha="center", va="bottom", fontsize=8)
    for bar in bars2:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 50,
                f"{int(bar.get_height()):,}", ha="center", va="bottom", fontsize=8)

    plt.tight_layout()
    path = os.path.join(output_dir, "funnel_comparison.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"[REPORT] Saved: {path}")


def plot_daily_conversions(daily_df: pd.DataFrame, output_dir: str = "./reports/") -> None:
    """Line chart: daily checkout conversion rate per group over 21 days."""
    _ensure_dir(output_dir)

    fig, ax = plt.subplots(figsize=(12, 5))

    for group, color, label in [
        ("control", "#4C72B0", "Control"),
        ("treatment", "#DD8452", "Treatment"),
    ]:
        sub = daily_df[daily_df["group_name"] == group].sort_values("day")
        ax.plot(
            sub["day"],
            sub["conversion_rate"] * 100,
            marker="o",
            markersize=4,
            color=color,
            label=label,
            linewidth=2,
        )

    ax.axhline(y=8.5, color="#4C72B0", linestyle="--", alpha=0.4, linewidth=1)
    ax.axhline(y=9.52, color="#DD8452", linestyle="--", alpha=0.4, linewidth=1)
    ax.set_xlabel("Experiment Day", fontsize=12)
    ax.set_ylabel("Checkout Conversion Rate (%)", fontsize=12)
    ax.set_title("Daily Checkout Conversion Rate: Control vs Treatment", fontsize=14)
    ax.legend(fontsize=11)
    ax.set_xlim(1, 21)
    ax.xaxis.set_major_locator(mticker.MultipleLocator(2))
    plt.tight_layout()

    path = os.path.join(output_dir, "daily_conversion_rate.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"[REPORT] Saved: {path}")


def plot_cumulative_pvalues(
    pvalue_list: list[tuple[int, float]],
    output_dir: str = "./reports/",
    alpha: float = 0.01,
) -> None:
    """Line chart: daily cumulative p-value with significance threshold."""
    _ensure_dir(output_dir)

    days = [t[0] for t in pvalue_list]
    pvals = [min(t[1], 1.0) for t in pvalue_list]

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(days, pvals, marker="o", markersize=4, color="#2ca02c", linewidth=2, label="Cumulative p-value")
    ax.axhline(y=alpha, color="red", linestyle="--", linewidth=1.5, label=f"α = {alpha}")
    ax.fill_between(days, pvals, alpha, where=[p < alpha for p in pvals],
                    alpha=0.15, color="green", label="Significant region")

    ax.set_xlabel("Experiment Day", fontsize=12)
    ax.set_ylabel("p-value", fontsize=12)
    ax.set_title("Sequential p-value: Cumulative Two-Proportion Z-Test", fontsize=14)
    ax.legend(fontsize=11)
    ax.set_xlim(1, 21)
    ax.set_ylim(-0.01, 1.01)
    ax.xaxis.set_major_locator(mticker.MultipleLocator(2))
    plt.tight_layout()

    path = os.path.join(output_dir, "cumulative_pvalue.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"[REPORT] Saved: {path}")


def plot_segmented_results(segment_df: pd.DataFrame, output_dir: str = "./reports/") -> None:
    """Grouped bar chart: lift by segment."""
    _ensure_dir(output_dir)

    if segment_df.empty:
        return

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    for ax, segment_col in zip(axes, ["device_type", "user_segment"]):
        sub = segment_df[segment_df["segment"] == segment_col].copy()
        colors = ["#2ca02c" if sig else "#d62728" for sig in sub["is_significant"]]

        bars = ax.bar(sub["segment_value"], sub["lift_pct"], color=colors, alpha=0.85)
        ax.axhline(y=0, color="black", linewidth=0.8)
        ax.axhline(y=12, color="gray", linestyle="--", linewidth=1, alpha=0.5, label="Overall lift (12%)")
        ax.set_xlabel(segment_col.replace("_", " ").title(), fontsize=11)
        ax.set_ylabel("Checkout Lift (%)", fontsize=11)
        ax.set_title(f"Lift by {segment_col.replace('_', ' ').title()}", fontsize=13)
        ax.legend(fontsize=9)

        for bar, (_, row) in zip(bars, sub.iterrows()):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.3,
                f"{row['lift_pct']:+.1f}%\np={row['p_value']:.3f}",
                ha="center", va="bottom", fontsize=8
            )

    plt.suptitle("Segmented A/B Test Results", fontsize=14, y=1.01)
    plt.tight_layout()
    path = os.path.join(output_dir, "segmented_results.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[REPORT] Saved: {path}")


def generate_html_report(
    primary_results: dict,
    funnel_df: pd.DataFrame,
    daily_df: pd.DataFrame,
    pvalue_list: list[tuple[int, float]],
    segment_df: pd.DataFrame,
    power: float,
    output_dir: str = "./reports/",
) -> None:
    """Generate an interactive Plotly HTML dashboard."""
    _ensure_dir(output_dir)

    fig = make_subplots(
        rows=3, cols=2,
        subplot_titles=(
            "Checkout Funnel",
            "Daily Conversion Rate",
            "Cumulative p-value",
            "Segmented Lift (Device)",
            "Results Summary",
            "Segmented Lift (Segment)",
        ),
        specs=[
            [{"type": "bar"}, {"type": "scatter"}],
            [{"type": "scatter"}, {"type": "bar"}],
            [{"type": "table", "colspan": 2}, None],
        ],
        vertical_spacing=0.12,
        horizontal_spacing=0.1,
    )

    # 1. Funnel chart
    for group, color in [("control", "#4C72B0"), ("treatment", "#DD8452")]:
        row = funnel_df[funnel_df["group_name"] == group].iloc[0]
        fig.add_trace(go.Bar(
            name=group.title(),
            x=["Page View", "Add to Cart", "Checkout Started", "Checkout Completed"],
            y=[row["page_views"], row["add_to_cart"], row["checkout_started"], row["checkout_completed"]],
            marker_color=color,
            showlegend=True,
        ), row=1, col=1)

    # 2. Daily conversion rate
    for group, color in [("control", "#4C72B0"), ("treatment", "#DD8452")]:
        sub = daily_df[daily_df["group_name"] == group].sort_values("day")
        fig.add_trace(go.Scatter(
            name=f"{group.title()} Rate",
            x=sub["day"],
            y=(sub["conversion_rate"] * 100).round(3),
            mode="lines+markers",
            marker=dict(size=5),
            line=dict(color=color, width=2),
            showlegend=True,
        ), row=1, col=2)

    # 3. Cumulative p-value
    days_pv = [t[0] for t in pvalue_list]
    pvals_pv = [round(min(t[1], 1.0), 5) for t in pvalue_list]
    fig.add_trace(go.Scatter(
        name="p-value",
        x=days_pv, y=pvals_pv,
        mode="lines+markers",
        marker=dict(size=5),
        line=dict(color="#2ca02c", width=2),
        showlegend=False,
    ), row=2, col=1)
    fig.add_hline(y=0.01, line_dash="dash", line_color="red", row=2, col=1)

    # 4. Segmented lift (device)
    dev_df = segment_df[segment_df["segment"] == "device_type"] if not segment_df.empty else pd.DataFrame()
    if not dev_df.empty:
        fig.add_trace(go.Bar(
            name="Lift by Device",
            x=dev_df["segment_value"].tolist(),
            y=dev_df["lift_pct"].round(2).tolist(),
            marker_color=["#2ca02c" if s else "#d62728" for s in dev_df["is_significant"]],
            showlegend=False,
        ), row=2, col=2)

    # 5. Results table
    sig_text = "YES ✓" if primary_results["is_significant"] else "NO ✗"
    table_data = {
        "Metric": ["Checkout Rate", "Lift", "p-value (z-test)", "Power", "95% CI"],
        "Control": [
            f"{primary_results['control_rate'] * 100:.2f}%", "—", "—", "—", "—"
        ],
        "Treatment": [
            f"{primary_results['treatment_rate'] * 100:.2f}%",
            f"{primary_results['lift_pct']:+.1f}%",
            f"{primary_results['p_value']:.4f} ({sig_text})",
            f"{power:.2f}",
            f"[{primary_results['ci_low'] * 100:+.2f}%, {primary_results['ci_high'] * 100:+.2f}%]",
        ],
    }
    fig.add_trace(go.Table(
        header=dict(values=list(table_data.keys()), fill_color="#4C72B0", font=dict(color="white", size=13)),
        cells=dict(
            values=list(table_data.values()),
            fill_color=[["#f0f4ff"] * 5],
            font=dict(size=12),
            height=28,
        ),
    ), row=3, col=1)

    fig.update_layout(
        title_text="E-commerce A/B Test — Weekly Experiment Dashboard",
        title_font_size=18,
        height=1100,
        barmode="group",
        template="plotly_white",
    )

    path = os.path.join(output_dir, "weekly_summary.html")
    fig.write_html(path)
    print(f"[REPORT] Saved interactive dashboard: {path}")
