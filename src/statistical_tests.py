import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.proportion import proportions_ztest, proportion_confint
from statsmodels.stats.power import NormalIndPower


def run_primary_test(
    control_conversions: int,
    control_total: int,
    treatment_conversions: int,
    treatment_total: int,
    alpha: float = 0.01,
) -> dict:
    """
    Two-proportion z-test for checkout conversion rate.

    Returns dict with: z_stat, p_value, ci_low, ci_high, lift_pct, is_significant
    """
    count = np.array([treatment_conversions, control_conversions])
    nobs = np.array([treatment_total, control_total])

    z_stat, p_value = proportions_ztest(count, nobs, alternative="larger")

    control_rate = control_conversions / control_total
    treatment_rate = treatment_conversions / treatment_total
    lift_pct = (treatment_rate - control_rate) / control_rate * 100

    # 95% CI for difference in proportions
    diff = treatment_rate - control_rate
    se = np.sqrt(
        control_rate * (1 - control_rate) / control_total
        + treatment_rate * (1 - treatment_rate) / treatment_total
    )
    z_95 = 1.96
    ci_low = diff - z_95 * se
    ci_high = diff + z_95 * se

    # Chi-square as secondary test
    contingency = np.array([
        [treatment_conversions, treatment_total - treatment_conversions],
        [control_conversions, control_total - control_conversions],
    ])
    chi2, chi2_p, _, _ = stats.chi2_contingency(contingency)

    return {
        "z_stat": float(z_stat),
        "p_value": float(p_value),
        "chi2_stat": float(chi2),
        "chi2_p_value": float(chi2_p),
        "control_rate": float(control_rate),
        "treatment_rate": float(treatment_rate),
        "lift_pct": float(lift_pct),
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "is_significant": bool(p_value < alpha),
        "alpha": alpha,
        "control_conversions": control_conversions,
        "control_total": control_total,
        "treatment_conversions": treatment_conversions,
        "treatment_total": treatment_total,
        "metric": "checkout_rate",
        "control_value": float(control_rate),
        "treatment_value": float(treatment_rate),
    }


def compute_power(
    n_control: int,
    n_treatment: int,
    effect_size: float,
    alpha: float = 0.01,
) -> float:
    """
    Compute achieved statistical power using NormalIndPower.

    Args:
        effect_size: Cohen's h or proportion difference / pooled std
    """
    power_analysis = NormalIndPower()
    nobs_ratio = n_treatment / n_control
    power = power_analysis.solve_power(
        effect_size=effect_size,
        nobs1=n_control,
        ratio=nobs_ratio,
        alpha=alpha,
        alternative="larger",
    )
    return float(power)


def run_segmented_tests(
    users_df: pd.DataFrame,
    events_df: pd.DataFrame,
    alpha: float = 0.01,
) -> pd.DataFrame:
    """
    Run two-proportion z-test for each device_type and user_segment combination.

    Returns DataFrame with segment, sub-segment, control/treatment rates, lift, p-value.
    """
    # Merge checkout_completed flag onto users
    cc_users = set(
        events_df[events_df["event_type"] == "checkout_completed"]["user_id"].unique()
    )
    users_df = users_df.copy()
    users_df["converted"] = users_df["user_id"].isin(cc_users).astype(int)

    rows = []

    for segment_col in ["device_type", "user_segment"]:
        for segment_val in users_df[segment_col].unique():
            sub = users_df[users_df[segment_col] == segment_val]
            ctrl = sub[sub["group"] == "control"]
            trt = sub[sub["group"] == "treatment"]

            if len(ctrl) < 30 or len(trt) < 30:
                continue

            ctrl_conv = int(ctrl["converted"].sum())
            trt_conv = int(trt["converted"].sum())
            ctrl_n = len(ctrl)
            trt_n = len(trt)

            try:
                count = np.array([trt_conv, ctrl_conv])
                nobs = np.array([trt_n, ctrl_n])
                z, p = proportions_ztest(count, nobs, alternative="larger")
                lift = (trt_conv / trt_n - ctrl_conv / ctrl_n) / (ctrl_conv / ctrl_n) * 100
            except Exception:
                z, p, lift = float("nan"), float("nan"), float("nan")

            rows.append({
                "segment": segment_col,
                "segment_value": segment_val,
                "control_n": ctrl_n,
                "control_conversions": ctrl_conv,
                "control_rate": ctrl_conv / ctrl_n,
                "treatment_n": trt_n,
                "treatment_conversions": trt_conv,
                "treatment_rate": trt_conv / trt_n,
                "lift_pct": lift,
                "z_stat": z,
                "p_value": p,
                "is_significant": p < alpha,
            })

    return pd.DataFrame(rows)


def compute_daily_pvalues(
    users_df: pd.DataFrame,
    events_df: pd.DataFrame,
) -> list[tuple[int, float]]:
    """
    Compute cumulative p-values day by day (sequential testing view).

    Returns list of (day, cumulative_p_value).
    """
    cc_events = events_df[events_df["event_type"] == "checkout_completed"].copy()
    # Track cumulative user-days
    cc_users_by_day = cc_events.groupby("day")["user_id"].apply(set)

    all_days = sorted(events_df["day"].unique())

    ctrl_users = set(users_df[users_df["group"] == "control"]["user_id"])
    trt_users = set(users_df[users_df["group"] == "treatment"]["user_id"])

    ctrl_total_cumul = 0
    trt_total_cumul = 0
    ctrl_conv_cumul = set()
    trt_conv_cumul = set()

    # Users seen by day
    pv_events = events_df[events_df["event_type"] == "page_view"]
    ctrl_users_by_day = pv_events[pv_events["user_id"].isin(ctrl_users)].groupby("day")["user_id"].apply(set)
    trt_users_by_day = pv_events[pv_events["user_id"].isin(trt_users)].groupby("day")["user_id"].apply(set)

    results = []
    for day in all_days:
        ctrl_total_cumul += len(ctrl_users_by_day.get(day, set()))
        trt_total_cumul += len(trt_users_by_day.get(day, set()))
        day_cc = cc_users_by_day.get(day, set())
        ctrl_conv_cumul |= day_cc & ctrl_users
        trt_conv_cumul |= day_cc & trt_users

        if ctrl_total_cumul < 100 or trt_total_cumul < 100:
            results.append((day, 1.0))
            continue

        try:
            count = np.array([len(trt_conv_cumul), len(ctrl_conv_cumul)])
            nobs = np.array([trt_total_cumul, ctrl_total_cumul])
            _, p = proportions_ztest(count, nobs, alternative="larger")
        except Exception:
            p = 1.0

        results.append((day, float(p)))

    return results


def print_results_summary(
    primary: dict,
    power: float,
    segment_df: pd.DataFrame,
) -> None:
    print("\n" + "=" * 60)
    print("A/B TEST RESULTS SUMMARY")
    print("=" * 60)
    print(f"{'Metric':<20} {'Control':>10} {'Treatment':>12} {'Lift':>8} {'p-value':>10} {'Sig?':>6}")
    print("-" * 70)
    sig = "YES ✓" if primary["is_significant"] else "NO ✗"
    print(
        f"{'Checkout Rate':<20} "
        f"{primary['control_rate'] * 100:>9.2f}% "
        f"{primary['treatment_rate'] * 100:>11.2f}% "
        f"{primary['lift_pct']:>+7.1f}% "
        f"{primary['p_value']:>10.4f} "
        f"{sig:>6}"
    )
    print("=" * 70)
    print(
        f"Power: {power:.2f} | "
        f"95% CI for diff: [{primary['ci_low'] * 100:+.2f}%, {primary['ci_high'] * 100:+.2f}%] | "
        f"z={primary['z_stat']:.3f}"
    )
    print(f"Chi-square p-value: {primary['chi2_p_value']:.4f}")

    if not segment_df.empty:
        print("\nSegmented Results:")
        print(f"{'Segment':<15} {'Value':<12} {'Control':>9} {'Treatment':>10} {'Lift':>7} {'p':>8} {'Sig?':>6}")
        print("-" * 72)
        for _, row in segment_df.iterrows():
            sig = "✓" if row["is_significant"] else "✗"
            print(
                f"{row['segment']:<15} {row['segment_value']:<12} "
                f"{row['control_rate'] * 100:>8.2f}% {row['treatment_rate'] * 100:>9.2f}% "
                f"{row['lift_pct']:>+6.1f}% {row['p_value']:>8.4f} {sig:>6}"
            )
    print("=" * 60)
