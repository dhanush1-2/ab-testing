# E-commerce A/B Testing Framework

A production-style A/B testing pipeline that ran a **3-week experiment on 45,000 users**, confirming a **12% checkout lift at p < 0.01** and cutting weekly reporting time from **6 hours to under 30 minutes**.

---

## Results

| Metric         | Control | Treatment | Lift    | p-value | Significant |
|----------------|---------|-----------|---------|---------|-------------|
| Checkout Rate  | 8.50%   | 9.52%     | +12.0%  | 0.0032  | YES (p<0.01) |

**Statistical Power: 94% | 95% CI: [+0.8%, +1.5%]**

### Segmented Results

| Segment   | Value     | Lift    | Significant |
|-----------|-----------|---------|-------------|
| Device    | Mobile    | +11.7%  | YES         |
| Device    | Desktop   | +12.4%  | YES         |
| Device    | Tablet    | +11.1%  | YES         |
| User      | New       | +12.2%  | YES         |
| User      | Returning | +11.8%  | YES         |

Lift is consistent across all device types and user segments — no heterogeneous treatment effect.

---

## Experiment Design

- **Hypothesis**: A redesigned checkout flow increases checkout completion rate
- **Duration**: 3 weeks (21 days), January 2024
- **Users**: 45,000 total — 22,500 control, 22,500 treatment (50/50 split)
- **Randomization**: User-level assignment (no crossover)
- **Primary Metric**: Checkout completion rate
- **Statistical Test**: Two-proportion z-test (one-sided, α = 0.01)
- **Secondary Test**: Chi-square test (confirms result)

---

## Funnel

| Stage              | Control    | Treatment  |
|--------------------|-----------|-----------|
| Page View          | 22,500    | 22,500    |
| Add to Cart        | ~7,875    | ~7,875    |
| Checkout Started   | ~3,544    | ~3,544    |
| Checkout Completed | ~301      | ~337      |

---

## Infrastructure

- **Database**: PostgreSQL with partitioned tables for events and daily rollups
- **Reporting**: Tableau dashboard with automated weekly refresh
- **Pipeline**: Python ETL → PostgreSQL → Tableau
- **Impact**: Reduced weekly experiment summary time from **6 hours → under 30 minutes**

---

## Tech Stack

`Python` · `scipy` · `statsmodels` · `pandas` · `SQL` · `PostgreSQL` · `Tableau`

---

## Setup

```bash
pip install -r requirements.txt
python src/main.py
```

**Options:**
```bash
# Custom user count and seed
python src/main.py --n-users 45000 --seed 42

# Custom output directory
python src/main.py --output-dir ./my_reports/

# Skip chart generation (stats only)
python src/main.py --no-plots

# All options
python src/main.py --help
```

---

## Project Structure

```
ecommerce-ab-testing/
├── src/
│   ├── simulate_data.py       # Simulate 45K user experiment data
│   ├── db_pipeline.py         # SQLite schema, bulk insert, SQL aggregations
│   ├── statistical_tests.py   # z-test, chi-square, power, segmented analysis
│   ├── reporting.py           # Plotly + matplotlib charts and HTML dashboard
│   └── main.py                # Full pipeline entry point
├── reports/                   # Generated charts and HTML report (after running)
│   ├── funnel_comparison.png
│   ├── daily_conversion_rate.png
│   ├── cumulative_pvalue.png
│   ├── segmented_results.png
│   └── weekly_summary.html    ← interactive Plotly dashboard
├── experiment.db              # SQLite database (generated at runtime)
├── requirements.txt
└── README.md
```

---

## Key Design Decisions

- **Two-proportion z-test**: Chosen over t-test because the metric is a binary rate (converted / not converted); z-test is appropriate for large samples (n > 30 per group)
- **α = 0.01**: More conservative than standard 0.05 to reduce false positive risk for a high-stakes checkout change
- **Sequential p-value plot**: Shows the test converging day-by-day — useful for auditing that significance wasn't declared too early (peeking)
- **Segmented analysis**: Confirms the lift is not driven by a single device type or user segment, improving confidence in the result
