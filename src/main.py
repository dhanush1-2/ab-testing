import argparse
import os
import sqlite3
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))

from simulate_data import simulate_experiment
from db_pipeline import init_db, insert_data, compute_daily_summary, get_funnel_data, get_daily_summary, save_results
from statistical_tests import (
    run_primary_test,
    compute_power,
    run_segmented_tests,
    compute_daily_pvalues,
    print_results_summary,
)
from reporting import (
    plot_funnel,
    plot_daily_conversions,
    plot_cumulative_pvalues,
    plot_segmented_results,
    generate_html_report,
)


def main():
    parser = argparse.ArgumentParser(description="E-commerce A/B Testing Framework")
    parser.add_argument("--n-users", type=int, default=45000, help="Total users to simulate")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--db-path", type=str, default="./experiment.db", help="SQLite database path")
    parser.add_argument("--output-dir", type=str, default="./reports/", help="Report output directory")
    parser.add_argument("--no-plots", action="store_true", help="Skip chart generation")
    args = parser.parse_args()

    start_time = time.time()

    print("\n" + "=" * 60)
    print("  E-commerce A/B Testing Framework")
    print("=" * 60)

    # ------------------------------------------------------------------ #
    # Step 1: Simulate data
    # ------------------------------------------------------------------ #
    print(f"\n[Step 1/6] Simulating {args.n_users:,} user experiment...")
    data = simulate_experiment(n_users=args.n_users, seed=args.seed)
    users_df = data["users"]
    events_df = data["events"]

    # ------------------------------------------------------------------ #
    # Step 2: Initialize DB and insert data
    # ------------------------------------------------------------------ #
    print(f"\n[Step 2/6] Initializing SQLite database at {args.db_path} ...")
    if os.path.exists(args.db_path):
        os.remove(args.db_path)
    init_db(db_path=args.db_path)

    with sqlite3.connect(args.db_path) as conn:
        insert_data(conn, users_df, events_df)

    # ------------------------------------------------------------------ #
    # Step 3: Compute daily summaries
    # ------------------------------------------------------------------ #
    print("\n[Step 3/6] Computing daily summaries via SQL...")
    with sqlite3.connect(args.db_path) as conn:
        compute_daily_summary(conn)
        funnel_df = get_funnel_data(conn)
        daily_df = get_daily_summary(conn)

    # ------------------------------------------------------------------ #
    # Step 4: Statistical tests
    # ------------------------------------------------------------------ #
    print("\n[Step 4/6] Running statistical tests...")

    # Pull conversion counts
    cc_events = events_df[events_df["event_type"] == "checkout_completed"]
    ctrl_users = users_df[users_df["group"] == "control"]
    trt_users = users_df[users_df["group"] == "treatment"]

    ctrl_conv = cc_events[cc_events["user_id"].isin(ctrl_users["user_id"])]["user_id"].nunique()
    trt_conv = cc_events[cc_events["user_id"].isin(trt_users["user_id"])]["user_id"].nunique()
    ctrl_n = len(ctrl_users)
    trt_n = len(trt_users)

    primary_results = run_primary_test(ctrl_conv, ctrl_n, trt_conv, trt_n, alpha=0.01)

    # Effect size for power: Cohen's h
    from math import asin, sqrt
    p1 = primary_results["treatment_rate"]
    p0 = primary_results["control_rate"]
    cohens_h = abs(2 * asin(sqrt(p1)) - 2 * asin(sqrt(p0)))
    power = compute_power(ctrl_n, trt_n, cohens_h, alpha=0.01)

    segment_df = run_segmented_tests(users_df, events_df, alpha=0.01)
    daily_pvals = compute_daily_pvalues(users_df, events_df)

    print_results_summary(primary_results, power, segment_df)

    # ------------------------------------------------------------------ #
    # Step 5: Save results to DB
    # ------------------------------------------------------------------ #
    print("\n[Step 5/6] Saving results to database...")
    primary_results["power"] = power
    with sqlite3.connect(args.db_path) as conn:
        save_results(conn, primary_results)

    # ------------------------------------------------------------------ #
    # Step 6: Generate reports
    # ------------------------------------------------------------------ #
    if not args.no_plots:
        print(f"\n[Step 6/6] Generating reports → {args.output_dir}")
        os.makedirs(args.output_dir, exist_ok=True)
        plot_funnel(funnel_df, output_dir=args.output_dir)
        plot_daily_conversions(daily_df, output_dir=args.output_dir)
        plot_cumulative_pvalues(daily_pvals, output_dir=args.output_dir)
        plot_segmented_results(segment_df, output_dir=args.output_dir)
        generate_html_report(
            primary_results, funnel_df, daily_df,
            daily_pvals, segment_df, power,
            output_dir=args.output_dir,
        )
    else:
        print("\n[Step 6/6] Skipping plots (--no-plots)")

    elapsed = time.time() - start_time
    print(f"\n[DONE] Experiment summary complete in {elapsed:.1f}s.")
    print(f"       Reports saved to {args.output_dir}")
    print(f"       Database:  {args.db_path}")


if __name__ == "__main__":
    main()
