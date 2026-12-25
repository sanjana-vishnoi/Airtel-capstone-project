# SQL rounds a half away from zero while pandas rounds it to the even digit,
# so the two engines can differ by 0.01 on an exact half (e.g. S1861: -15.63 vs -15.62).
# Numeric columns are therefore compared with atol = 0.01 + 1e-9, which also allows
# for floating-point error.
import csv
import os
import re
import shutil
import sqlite3
import time
import duckdb
import numpy as np
import pandas as pd


def dataframes_match(df_sql, df_other, tol=0.01 + 1e-9):
    if list(df_sql.columns) != list(df_other.columns):
        return False
    if len(df_sql) != len(df_other):
        return False
    for col in df_sql.columns:
        if pd.api.types.is_numeric_dtype(df_sql[col]) or pd.api.types.is_numeric_dtype(df_other[col]):
            a = pd.to_numeric(df_sql[col], errors="coerce").to_numpy(dtype=float)
            b = pd.to_numeric(df_other[col], errors="coerce").to_numpy(dtype=float)
            if not np.allclose(a, b, atol=tol, rtol=0, equal_nan=True):
                return False
        else:
            if not (df_sql[col].astype(str).to_numpy() == df_other[col].astype(str).to_numpy()).all():
                return False
    return True


def main():
    os.makedirs("outputs", exist_ok=True)
    shutil.copyfile("outputs/sql_q09_features.csv", "outputs/subscriber_features.csv")

    conn = sqlite3.connect("data/care.db")
    conn.execute("PRAGMA foreign_keys = ON;")

    plans = pd.read_csv("data/plans.csv")
    subs = pd.read_csv("data/clean/subscribers.csv")
    tickets = pd.read_csv("data/clean/tickets.csv", keep_default_na=False)
    usage = pd.read_csv("data/clean/monthly_usage.csv")

    duck_con = duckdb.connect()
    duck_con.register("subs", subs)
    duck_con.register("usage", usage)

    unpaged_count = conn.execute(
        """
        SELECT COUNT(*) FROM subscribers
        WHERE city IN ('Delhi', 'Pune')
          AND monthly_charges_inr BETWEEN 600 AND 900
          AND name LIKE 'A%'
        """
    ).fetchone()[0]
    with open("outputs/q01_unpaged_rows.txt", "w", encoding="utf-8") as f:
        f.write(f"{unpaged_count}\n")

    merged_02 = plans.merge(subs, on="plan_id", how="inner")
    pd_q02 = (
        merged_02.groupby("plan_id", as_index=False)
        .agg(
            subscribers=("subscriber_id", "count"),
            avg_charges_inr=("monthly_charges_inr", "mean"),
            churn_sum=("churned", "sum"),
        )
        .sort_values("plan_id")
        .reset_index(drop=True)
    )
    pd_q02["avg_charges_inr"] = pd_q02["avg_charges_inr"].round(2)
    pd_q02["churn_rate_pct"] = (100.0 * pd_q02["churn_sum"] / pd_q02["subscribers"]).round(2)
    pd_q02 = pd_q02[["plan_id", "subscribers", "avg_charges_inr", "churn_rate_pct"]]

    merged_03 = plans.merge(subs, on="plan_id", how="left")
    pd_q03 = (
        merged_03.groupby(["plan_id", "plan_name"], as_index=False)
        .agg(subscribers=("subscriber_id", "count"))
        .sort_values("plan_id")
        .reset_index(drop=True)
    )

    billing_subs = set(tickets.loc[tickets["category"] == "billing", "subscriber_id"])
    router_subs = set(tickets.loc[tickets["category"] == "router", "subscriber_id"])
    pd_q05 = pd.DataFrame([{
        "n_union_all": len(billing_subs) + len(router_subs),
        "n_union": len(billing_subs | router_subs),
        "n_intersect": len(billing_subs & router_subs),
        "n_billing_only": len(billing_subs - router_subs),
    }])

    def run_pd_q07():
        df = subs[["city", "subscriber_id", "monthly_charges_inr"]].copy()
        df = df.sort_values(["city", "monthly_charges_inr", "subscriber_id"], ascending=[True, False, True])
        df["row_num"] = df.groupby("city").cumcount() + 1
        df["rnk"] = df.groupby("city")["monthly_charges_inr"].rank(method="min", ascending=False).astype(int)
        df["dense_rnk"] = df.groupby("city")["monthly_charges_inr"].rank(method="dense", ascending=False).astype(int)
        df["city_avg_charges_inr"] = df.groupby("city")["monthly_charges_inr"].transform("mean").round(2)
        out = df[df["row_num"] <= 3].sort_values(["city", "row_num"]).reset_index(drop=True)
        return out[["city", "subscriber_id", "monthly_charges_inr", "row_num", "rnk", "dense_rnk", "city_avg_charges_inr"]]

    def run_duck_q07():
        return duck_con.execute(
            """
            WITH ranked_subs AS (
                SELECT
                    city,
                    subscriber_id,
                    monthly_charges_inr,
                    ROW_NUMBER() OVER (PARTITION BY city ORDER BY monthly_charges_inr DESC, subscriber_id ASC) AS row_num,
                    RANK() OVER (PARTITION BY city ORDER BY monthly_charges_inr DESC) AS rnk,
                    DENSE_RANK() OVER (PARTITION BY city ORDER BY monthly_charges_inr DESC) AS dense_rnk,
                    ROUND(AVG(monthly_charges_inr) OVER (PARTITION BY city), 2) AS city_avg_charges_inr
                FROM subs
            )
            SELECT city, subscriber_id, monthly_charges_inr, row_num, rnk, dense_rnk, city_avg_charges_inr
            FROM ranked_subs
            WHERE row_num <= 3
            ORDER BY city ASC, row_num ASC
            """
        ).df()

    def run_pd_q08():
        u = usage.sort_values(["subscriber_id", "month"]).copy()
        u["usage_oct_gb"] = u["data_gb"]
        u["usage_sep_gb"] = u.groupby("subscriber_id")["data_gb"].shift(1)
        u["usage_change_pct"] = (100.0 * (u["usage_oct_gb"] - u["usage_sep_gb"]) / u["usage_sep_gb"]).round(2)
        u["usage_3m_avg_gb"] = (
            u.groupby("subscriber_id")["data_gb"]
            .rolling(window=3, min_periods=1)
            .mean()
            .reset_index(level=0, drop=True)
            .round(2)
        )
        out = u[u["month"] == "2026-10"].sort_values("subscriber_id").reset_index(drop=True)
        return out[["subscriber_id", "usage_oct_gb", "usage_sep_gb", "usage_change_pct", "usage_3m_avg_gb"]]

    def run_duck_q08():
        return duck_con.execute(
            """
            WITH usage_window AS (
                SELECT
                    subscriber_id,
                    month,
                    data_gb AS usage_oct_gb,
                    LAG(data_gb, 1) OVER (PARTITION BY subscriber_id ORDER BY month ASC) AS usage_sep_gb,
                    ROUND(
                        100.0 * (data_gb - LAG(data_gb, 1) OVER (PARTITION BY subscriber_id ORDER BY month ASC))
                        / LAG(data_gb, 1) OVER (PARTITION BY subscriber_id ORDER BY month ASC),
                        2
                    ) AS usage_change_pct,
                    ROUND(
                        AVG(data_gb) OVER (
                            PARTITION BY subscriber_id
                            ORDER BY month ASC
                            ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
                        ),
                        2
                    ) AS usage_3m_avg_gb
                FROM usage
            )
            SELECT subscriber_id, usage_oct_gb, usage_sep_gb, usage_change_pct, usage_3m_avg_gb
            FROM usage_window
            WHERE month = '2026-10'
            ORDER BY subscriber_id ASC
            """
        ).df()

    with open("queries.sql", "r", encoding="utf-8") as f:
        q_text = f.read()
    parts = re.split(r"^-- name: (\w+)\s*$", q_text, flags=re.M)
    q_map = {n: s.strip().rstrip(";") for n, s in zip(parts[1::2], parts[2::2])}

    timings = []

    t0 = time.perf_counter()
    pd.read_sql_query(q_map["q07_top_per_city"], conn)
    timings.append(("sqlite", "q07", round(time.perf_counter() - t0, 6)))

    t0 = time.perf_counter()
    pd_q07 = run_pd_q07()
    timings.append(("pandas", "q07", round(time.perf_counter() - t0, 6)))

    t0 = time.perf_counter()
    duck_q07 = run_duck_q07()
    timings.append(("duckdb", "q07", round(time.perf_counter() - t0, 6)))

    t0 = time.perf_counter()
    pd.read_sql_query(q_map["q08_usage_trend"], conn)
    timings.append(("sqlite", "q08", round(time.perf_counter() - t0, 6)))

    t0 = time.perf_counter()
    pd_q08 = run_pd_q08()
    timings.append(("pandas", "q08", round(time.perf_counter() - t0, 6)))

    t0 = time.perf_counter()
    _ = run_duck_q08()
    timings.append(("duckdb", "q08", round(time.perf_counter() - t0, 6)))

    with open("outputs/engine_comparison.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["engine", "query", "seconds"])
        writer.writerows(timings)

    rec_rows = []
    comparisons = [
        ("q02", "pandas", pd.read_csv("outputs/sql_q02_plan_summary.csv"), pd_q02),
        ("q03", "pandas", pd.read_csv("outputs/sql_q03_plan_leftjoin.csv"), pd_q03),
        ("q05", "pandas", pd.read_csv("outputs/sql_q05_set_operations.csv"), pd_q05),
        ("q07", "pandas", pd.read_csv("outputs/sql_q07_top_per_city.csv"), pd_q07),
        ("q08", "pandas", pd.read_csv("outputs/sql_q08_usage_trend.csv"), pd_q08),
        ("q07", "duckdb", pd.read_csv("outputs/sql_q07_top_per_city.csv"), duck_q07),
    ]
    for qname, eng, df_s, df_o in comparisons:
        matched = dataframes_match(df_s, df_o)
        rec_rows.append((qname, eng, len(df_s), len(df_o), matched))

    with open("outputs/sql_pandas_reconciliation.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["query", "engine", "rows_sql", "rows_other", "match"])
        writer.writerows(rec_rows)

    duck_con.close()
    conn.close()
    print("Reconciliation results:")
    for r in rec_rows:
        print(" ", r)
    assert all(r[4] for r in rec_rows), "One or more reconciliations failed!"


if __name__ == "__main__":
    main()

