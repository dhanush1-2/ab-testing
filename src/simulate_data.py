import numpy as np
import pandas as pd
from datetime import datetime, timedelta


def simulate_experiment(n_users: int = 45000, seed: int = 42) -> dict:
    """
    Simulate a 3-week A/B test on n_users users testing a new checkout flow.

    Returns:
        dict with keys:
            'users'  -> DataFrame: user_id, group, device_type, user_segment, first_seen
            'events' -> DataFrame: event_id, user_id, group, event_type, timestamp, day,
                                   device_type, user_segment
    """
    rng = np.random.default_rng(seed)

    # ------------------------------------------------------------------ #
    # 1. Assign users
    # ------------------------------------------------------------------ #
    half = n_users // 2
    user_ids = np.arange(1, n_users + 1)

    groups = np.array(["control"] * half + ["treatment"] * (n_users - half))
    rng.shuffle(groups)

    device_types = rng.choice(
        ["mobile", "desktop", "tablet"],
        size=n_users,
        p=[0.55, 0.35, 0.10],
    )
    user_segments = rng.choice(
        ["new", "returning"],
        size=n_users,
        p=[0.60, 0.40],
    )

    # ------------------------------------------------------------------ #
    # 2. Spread arrivals across 21 days
    # ------------------------------------------------------------------ #
    experiment_start = datetime(2024, 1, 1)
    n_days = 21

    day_weights = rng.dirichlet(np.ones(n_days) * 5)
    user_days = rng.choice(np.arange(1, n_days + 1), size=n_users, p=day_weights)

    user_hours = rng.integers(0, 24, size=n_users)
    user_minutes = rng.integers(0, 60, size=n_users)
    user_seconds = rng.integers(0, 60, size=n_users)

    first_seen_timestamps = [
        experiment_start + timedelta(
            days=int(d) - 1, hours=int(h), minutes=int(m), seconds=int(s)
        )
        for d, h, m, s in zip(user_days, user_hours, user_minutes, user_seconds)
    ]

    users_df = pd.DataFrame({
        "user_id": user_ids,
        "group": groups,
        "device_type": device_types,
        "user_segment": user_segments,
        "first_seen": first_seen_timestamps,
        "_day": user_days,
    })

    # ------------------------------------------------------------------ #
    # 3. Funnel conversion rates
    # ------------------------------------------------------------------ #
    P_ATC = 0.35           # page_view -> add_to_cart
    P_CS = 0.45            # add_to_cart -> checkout_started
    P_CC_CONTROL = 0.085   # checkout_started -> checkout_completed (control)
    P_CC_TREATMENT = P_CC_CONTROL * 1.12  # 12% lift

    # ------------------------------------------------------------------ #
    # 4. Generate events
    # ------------------------------------------------------------------ #
    event_rows = []

    for group_name, p_cc in [("control", P_CC_CONTROL), ("treatment", P_CC_TREATMENT)]:
        mask = users_df["group"] == group_name
        sub = users_df[mask].reset_index(drop=True)
        n = len(sub)

        atc_mask = rng.random(n) < P_ATC
        cs_mask = atc_mask & (rng.random(n) < P_CS)
        cc_mask = cs_mask & (rng.random(n) < p_cc)

        atc_delay = rng.integers(30, 300, size=n)
        cs_delay = rng.integers(30, 600, size=n)
        cc_delay = rng.integers(30, 300, size=n)

        user_id_arr = sub["user_id"].values
        device_arr = sub["device_type"].values
        segment_arr = sub["user_segment"].values
        pv_times = sub["first_seen"].values
        pv_days = sub["_day"].values

        for i in range(n):
            uid = int(user_id_arr[i])
            base_ts = pd.Timestamp(pv_times[i])
            day = int(pv_days[i])
            dev = device_arr[i]
            seg = segment_arr[i]

            event_rows.append({
                "user_id": uid, "group": group_name, "event_type": "page_view",
                "timestamp": base_ts, "day": day, "device_type": dev, "user_segment": seg,
            })

            if atc_mask[i]:
                ts = base_ts + timedelta(seconds=int(atc_delay[i]))
                event_rows.append({
                    "user_id": uid, "group": group_name, "event_type": "add_to_cart",
                    "timestamp": ts, "day": day, "device_type": dev, "user_segment": seg,
                })

            if cs_mask[i]:
                ts = base_ts + timedelta(seconds=int(atc_delay[i]) + int(cs_delay[i]))
                event_rows.append({
                    "user_id": uid, "group": group_name, "event_type": "checkout_started",
                    "timestamp": ts, "day": day, "device_type": dev, "user_segment": seg,
                })

            if cc_mask[i]:
                ts = base_ts + timedelta(
                    seconds=int(atc_delay[i]) + int(cs_delay[i]) + int(cc_delay[i])
                )
                event_rows.append({
                    "user_id": uid, "group": group_name, "event_type": "checkout_completed",
                    "timestamp": ts, "day": day, "device_type": dev, "user_segment": seg,
                })

    events_df = pd.DataFrame(event_rows)
    events_df = events_df.sort_values("timestamp").reset_index(drop=True)
    events_df.index.name = "event_id"
    events_df = events_df.reset_index()
    events_df["event_id"] = events_df["event_id"] + 1

    users_out = users_df[["user_id", "group", "device_type", "user_segment", "first_seen"]].copy()

    print(f"[SIM] Users: {len(users_out):,} | Events: {len(events_df):,}")
    control_cc = events_df[
        (events_df["group"] == "control") & (events_df["event_type"] == "checkout_completed")
    ]["user_id"].nunique()
    treatment_cc = events_df[
        (events_df["group"] == "treatment") & (events_df["event_type"] == "checkout_completed")
    ]["user_id"].nunique()
    control_n = (users_out["group"] == "control").sum()
    treatment_n = (users_out["group"] == "treatment").sum()
    print(f"[SIM] Control  conversion: {control_cc / control_n * 100:.2f}% ({control_cc}/{control_n})")
    print(f"[SIM] Treatment conversion: {treatment_cc / treatment_n * 100:.2f}% ({treatment_cc}/{treatment_n})")

    return {"users": users_out, "events": events_df}
