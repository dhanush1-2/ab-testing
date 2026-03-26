import sqlite3
import os
import pandas as pd
from datetime import datetime


def init_db(db_path: str = "./experiment.db") -> None:
    """Create all tables in the SQLite database."""
    with sqlite3.connect(db_path) as conn:
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS users (
                user_id       INTEGER PRIMARY KEY,
                group_name    TEXT NOT NULL,
                device_type   TEXT NOT NULL,
                user_segment  TEXT NOT NULL,
                first_seen    TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS events (
                event_id      INTEGER PRIMARY KEY,
                user_id       INTEGER NOT NULL,
                event_type    TEXT NOT NULL,
                timestamp     TEXT NOT NULL,
                day           INTEGER NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users(user_id)
            );

            CREATE TABLE IF NOT EXISTS daily_summary (
                day                 INTEGER NOT NULL,
                group_name          TEXT NOT NULL,
                page_views          INTEGER DEFAULT 0,
                add_to_cart         INTEGER DEFAULT 0,
                checkout_started    INTEGER DEFAULT 0,
                checkout_completed  INTEGER DEFAULT 0,
                conversion_rate     REAL DEFAULT 0.0,
                PRIMARY KEY (day, group_name)
            );

            CREATE TABLE IF NOT EXISTS experiment_results (
                run_id          INTEGER PRIMARY KEY AUTOINCREMENT,
                run_date        TEXT NOT NULL,
                metric          TEXT NOT NULL,
                control_value   REAL,
                treatment_value REAL,
                lift_pct        REAL,
                p_value         REAL,
                is_significant  INTEGER DEFAULT 0
            );
        """)
    print(f"[DB] Initialized database: {db_path}")


def insert_data(conn: sqlite3.Connection, users_df: pd.DataFrame, events_df: pd.DataFrame) -> None:
    """Bulk-insert users and events into the database."""
    # Users
    users_records = [
        (
            int(row.user_id),
            str(row.group),
            str(row.device_type),
            str(row.user_segment),
            str(row.first_seen),
        )
        for row in users_df.itertuples(index=False)
    ]
    conn.executemany(
        "INSERT OR REPLACE INTO users (user_id, group_name, device_type, user_segment, first_seen) "
        "VALUES (?, ?, ?, ?, ?)",
        users_records,
    )

    # Events
    events_records = [
        (
            int(row.event_id),
            int(row.user_id),
            str(row.event_type),
            str(row.timestamp),
            int(row.day),
        )
        for row in events_df.itertuples(index=False)
    ]
    conn.executemany(
        "INSERT OR REPLACE INTO events (event_id, user_id, event_type, timestamp, day) "
        "VALUES (?, ?, ?, ?, ?)",
        events_records,
    )
    conn.commit()
    print(f"[DB] Inserted {len(users_records):,} users and {len(events_records):,} events.")


def compute_daily_summary(conn: sqlite3.Connection) -> None:
    """Run SQL aggregations to fill the daily_summary table."""
    conn.execute("DELETE FROM daily_summary")

    sql = """
        INSERT INTO daily_summary (day, group_name, page_views, add_to_cart,
                                   checkout_started, checkout_completed, conversion_rate)
        SELECT
            e.day,
            u.group_name,
            SUM(CASE WHEN e.event_type = 'page_view'          THEN 1 ELSE 0 END) AS page_views,
            SUM(CASE WHEN e.event_type = 'add_to_cart'        THEN 1 ELSE 0 END) AS add_to_cart,
            SUM(CASE WHEN e.event_type = 'checkout_started'   THEN 1 ELSE 0 END) AS checkout_started,
            SUM(CASE WHEN e.event_type = 'checkout_completed' THEN 1 ELSE 0 END) AS checkout_completed,
            CAST(SUM(CASE WHEN e.event_type = 'checkout_completed' THEN 1 ELSE 0 END) AS REAL)
                / NULLIF(SUM(CASE WHEN e.event_type = 'page_view' THEN 1 ELSE 0 END), 0)
                AS conversion_rate
        FROM events e
        JOIN users u ON e.user_id = u.user_id
        GROUP BY e.day, u.group_name
        ORDER BY e.day, u.group_name
    """
    conn.execute(sql)
    conn.commit()
    print("[DB] Daily summary computed.")


def get_funnel_data(conn: sqlite3.Connection) -> pd.DataFrame:
    """Return funnel metrics per group."""
    sql = """
        SELECT
            u.group_name AS group_name,
            COUNT(DISTINCT CASE WHEN e.event_type = 'page_view'          THEN e.user_id END) AS page_views,
            COUNT(DISTINCT CASE WHEN e.event_type = 'add_to_cart'        THEN e.user_id END) AS add_to_cart,
            COUNT(DISTINCT CASE WHEN e.event_type = 'checkout_started'   THEN e.user_id END) AS checkout_started,
            COUNT(DISTINCT CASE WHEN e.event_type = 'checkout_completed' THEN e.user_id END) AS checkout_completed
        FROM events e
        JOIN users u ON e.user_id = u.user_id
        GROUP BY u.group_name
    """
    return pd.read_sql_query(sql, conn)


def get_daily_summary(conn: sqlite3.Connection) -> pd.DataFrame:
    return pd.read_sql_query(
        "SELECT * FROM daily_summary ORDER BY day, group_name", conn
    )


def save_results(conn: sqlite3.Connection, results_dict: dict) -> None:
    """Save test results to experiment_results table."""
    rows = [
        (
            datetime.now().isoformat(),
            results_dict.get("metric", "checkout_rate"),
            results_dict.get("control_value"),
            results_dict.get("treatment_value"),
            results_dict.get("lift_pct"),
            results_dict.get("p_value"),
            1 if results_dict.get("is_significant") else 0,
        )
    ]
    conn.executemany(
        "INSERT INTO experiment_results "
        "(run_date, metric, control_value, treatment_value, lift_pct, p_value, is_significant) "
        "VALUES (?, ?, ?, ?, ?, ?, ?)",
        rows,
    )
    conn.commit()
    print("[DB] Results saved to experiment_results table.")
