import csv
import os
import sqlite3
import pandas as pd

def build_database(db_path="data/care.db", schema_path="schema.sql"):
    os.makedirs(os.path.dirname(db_path), exist_ok=True)
    os.makedirs("outputs", exist_ok=True)

    with open(schema_path, "r", encoding="utf-8") as f:
        schema_sql = f.read()

    conn = sqlite3.connect(db_path)
    try:
        conn.executescript(schema_sql)
        conn.execute("PRAGMA foreign_keys = ON;")

        plans = pd.read_csv("data/plans.csv")
        plans.to_sql("plans", conn, if_exists="append", index=False)

        agents = pd.read_csv("data/agents.csv")
        agents.to_sql("agents", conn, if_exists="append", index=False)

        subs = pd.read_csv("data/clean/subscribers.csv", keep_default_na=False)
        subs_db = pd.DataFrame({
            "subscriber_id": subs["subscriber_id"],
            "name": subs["name"],
            "phone": subs["phone"],
            "city": subs["city"],
            "country": "India",
            "plan_id": subs["plan_id"],
            "contract": subs["contract"],
            "tenure_months": subs["tenure_months"].astype(int),
            "monthly_charges_inr": subs["monthly_charges_inr"].astype(float),
            "support_calls_30d": subs["support_calls_30d"].astype(int),
            "autopay": subs["autopay"].map({"Yes": 1, "No": 0}).astype(int),
            "signup_date": subs["signup_date"].replace("", None),
            "cancellation_reason": subs["cancellation_reason"].replace("", None),
            "retention_offer_declined": subs["retention_offer_declined"].astype(int),
            "churned": subs["churned"].astype(int),
        })
        subs_db.to_sql("subscribers", conn, if_exists="append", index=False)

        usage = pd.read_csv("data/clean/monthly_usage.csv")
        usage.to_sql("monthly_usage", conn, if_exists="append", index=False)

        tickets = pd.read_csv("data/clean/tickets.csv", keep_default_na=False)
        tickets["resolution_hours"] = tickets["resolution_hours"].apply(
            lambda x: None if str(x).strip() == "" else float(x)
        )
        tickets.to_sql("tickets", conn, if_exists="append", index=False)

        conn.commit()

        # Task 2: Constraint tests (all rolled back via SAVEPOINT)
        existing_phone = conn.execute("SELECT phone FROM subscribers LIMIT 1").fetchone()[0]
        test_results = []

        def run_negative_test(test_name, sql, params):
            raised = False
            msg = ""
            conn.execute("SAVEPOINT sp_test")
            try:
                conn.execute(sql, params)
            except sqlite3.IntegrityError as e:
                raised = True
                msg = str(e)
            finally:
                conn.execute("ROLLBACK TO sp_test")
                conn.execute("RELEASE sp_test")
            test_results.append((test_name, raised, msg))

        sub_insert_sql = """
            INSERT INTO subscribers (
                subscriber_id, name, phone, city, plan_id, contract,
                tenure_months, monthly_charges_inr, support_calls_30d,
                autopay, retention_offer_declined, churned
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """

        run_negative_test(
            "fk_unknown_plan",
            sub_insert_sql,
            ("S9991", "Test User", "9000000001", "Delhi", "P99", "month-to-month", 12, 499.0, 0, 1, 0, 0),
        )
        run_negative_test(
            "pk_duplicate",
            sub_insert_sql,
            ("S0001", "Test User", "9000000002", "Delhi", "P01", "month-to-month", 12, 499.0, 0, 1, 0, 0),
        )
        run_negative_test(
            "unique_phone",
            sub_insert_sql,
            ("S9993", "Test User", existing_phone, "Delhi", "P01", "month-to-month", 12, 499.0, 0, 1, 0, 0),
        )
        run_negative_test(
            "not_null_name",
            sub_insert_sql,
            ("S9994", None, "9000000004", "Delhi", "P01", "month-to-month", 12, 499.0, 0, 1, 0, 0),
        )
        run_negative_test(
            "fk_unknown_subscriber",
            """
            INSERT INTO tickets (
                ticket_id, subscriber_id, created_at, category,
                channel, priority, city, agent_id, resolution_hours, text
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            ("T9999", "S9999", "2026-10-01T10:00:00", "billing", "app", "Low", "Delhi", "A01", 5.0, "test"),
        )

        # 6th row: defaults test
        conn.execute("SAVEPOINT sp_defaults")
        try:
            conn.execute(
                """
                INSERT INTO subscribers (
                    subscriber_id, name, phone, city, plan_id, contract,
                    tenure_months, monthly_charges_inr, autopay,
                    retention_offer_declined, churned
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                ("S9996", "Default User", "9000000006", "Delhi", "P01", "month-to-month", 6, 299.0, 0, 0, 0),
            )
            row_def = conn.execute(
                "SELECT country, support_calls_30d FROM subscribers WHERE subscriber_id = 'S9996'"
            ).fetchone()
            test_results.append(("defaults", False, f"country={row_def[0]};support_calls_30d={row_def[1]}"))
        finally:
            conn.execute("ROLLBACK TO sp_defaults")
            conn.execute("RELEASE sp_defaults")

        with open("outputs/constraint_tests.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["test", "raised", "message"])
            writer.writerows(test_results)

        # Write outputs/db_counts.csv
        tables = ["plans", "subscribers", "agents", "tickets", "monthly_usage"]
        with open("outputs/db_counts.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["table", "rows"])
            for t in tables:
                cnt = conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
                writer.writerow([t, cnt])

        print("Database built successfully. Constraint tests:", len(test_results))
    finally:
        conn.close()

if __name__ == "__main__":
    build_database()

