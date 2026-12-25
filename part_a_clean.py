import hashlib
import json
import os
import random
import re
import numpy as np
import pandas as pd

from mock_api import MockTicketAPI
from part_a_ingest import fetch_all
from schema_check import SCHEMA, validate_record

MISSING_TOKENS = {"", "NA", "null", "None"}


def is_missing(val):
    return str(val).strip() in MISSING_TOKENS


def audit_subscribers(raw_df, valid_plans):
    total_rows = len(raw_df)
    exact_dups = int(raw_df.duplicated(keep="first").sum())
    after_exact = raw_df.drop_duplicates(keep="first")
    key_dups = int(after_exact.duplicated(subset=["subscriber_id"], keep="first").sum())

    missing_tenure = int(raw_df["tenure_months"].apply(is_missing).sum())
    missing_charges = int(raw_df["monthly_charges_inr"].apply(is_missing).sum())
    missing_calls = int(raw_df["support_calls_30d"].apply(is_missing).sum())
    missing_plan = int(raw_df["plan_id"].apply(is_missing).sum())

    contract_distinct = int(raw_df["contract"].nunique())
    city_distinct = int(raw_df["city"].nunique())

    tenure_oor = 0
    charges_non_pos = 0
    billing_mismatch = 0
    unknown_plan = 0

    for _, row in raw_df.iterrows():
        t_str = row["tenure_months"].strip()
        c_str = row["monthly_charges_inr"].strip()
        b_str = row["total_billed_inr"].strip()
        p_str = row["plan_id"].strip()

        t_val = None
        if not is_missing(t_str):
            try:
                t_val = int(float(t_str))
                if t_val < 1 or t_val > 72:
                    tenure_oor += 1
                    t_val = None
            except ValueError:
                t_val = None

        c_val = None
        if not is_missing(c_str):
            try:
                c_val = float(c_str)
                if c_val <= 0:
                    charges_non_pos += 1
                    c_val = None
            except ValueError:
                c_val = None

        if t_val is not None and c_val is not None and not is_missing(b_str):
            try:
                b_val = float(b_str)
                if abs(b_val - (t_val * c_val)) > 1e-6:
                    billing_mismatch += 1
            except ValueError:
                pass

        if not is_missing(p_str) and p_str not in valid_plans:
            unknown_plan += 1

    parsed_dates = pd.to_datetime(raw_df["signup_date"].str.strip(), format="%Y-%m-%d", errors="coerce")
    unparseable_dates = int(parsed_dates.isna().sum())

    checks = [
        ("rows", total_rows),
        ("exact_duplicate_rows", exact_dups),
        ("key_duplicate_rows_after_exact", key_dups),
        ("missing_tenure_months", missing_tenure),
        ("missing_monthly_charges_inr", missing_charges),
        ("missing_support_calls_30d", missing_calls),
        ("missing_plan_id", missing_plan),
        ("contract_distinct_raw", contract_distinct),
        ("city_distinct_raw", city_distinct),
        ("tenure_out_of_range", tenure_oor),
        ("monthly_charges_not_positive", charges_non_pos),
        ("billing_total_mismatch", billing_mismatch),
        ("unparseable_signup_date", unparseable_dates),
        ("unknown_plan_id", unknown_plan),
    ]
    return pd.DataFrame(checks, columns=["check", "value"])


def run_validation(records, stage):
    counts = {}
    rows_with_any = 0
    for rec in records:
        v = validate_record(rec, SCHEMA)
        if v:
            rows_with_any += 1
            for field, rule in v:
                counts[(field, rule)] = counts.get((field, rule), 0) + 1

    out = []
    for (field, rule) in sorted(counts.keys()):
        out.append({"stage": stage, "field": field, "rule": rule, "violations": counts[(field, rule)]})
    out.append({"stage": stage, "field": "ALL", "rule": "rows_with_any_violation", "violations": rows_with_any})
    return out
def clean_subscribers_table(raw_df, valid_plans):
    df = raw_df.copy()
    rejected = []

    for col in df.columns:
        df[col] = df[col].apply(lambda x: " ".join(str(x).strip().split()))

    for col in df.columns:
        if col != "cancellation_reason":
            df[col] = df[col].apply(lambda x: np.nan if x in MISSING_TOKENS else x)

    df["name"] = df["name"].apply(lambda x: x.title() if pd.notna(x) else x)
    df["phone"] = df["phone"].apply(lambda x: re.sub(r"\D", "", str(x))[-10:] if pd.notna(x) else x)

    def fix_contract(c):
        if pd.isna(c):
            return c
        c_low = c.lower().replace(" ", "-")
        return "month-to-month" if c_low in("mnth-to-month","monthto-month") else c_low

    df["contract"] = df["contract"].apply(fix_contract)
    df["city"] = df["city"].apply(lambda x: x.title() if pd.notna(x) else x)

    before_exact = len(df)
    df = df.drop_duplicates(keep="first").copy()
    exact_dups_dropped = before_exact - len(df)

    df["_orig_order"] = range(len(df))
    df = df.sort_values(by=["subscriber_id", "last_updated", "_orig_order"], ascending=[True, True, True])
    before_key_dup = len(df)
    df = df.drop_duplicates(subset=["subscriber_id"], keep="last").copy()
    stale_key_dups_dropped = before_key_dup - len(df)
    df = df.sort_values(by="_orig_order").drop(columns=["_orig_order"]).reset_index(drop=True)

    keep_mask = []
    for _, row in df.iterrows():
        pid = row["plan_id"]
        if pd.isna(pid) or str(pid).strip() == "":
            rejected.append({"entity": "subscriber", "record_id": row["subscriber_id"], "reason": "missing_plan_id"})
            keep_mask.append(False)
        elif pid not in valid_plans:
            rejected.append({"entity": "subscriber", "record_id": row["subscriber_id"], "reason": "unknown_plan_id"})
            keep_mask.append(False)
        else:
            keep_mask.append(True)

    df = df[keep_mask].copy().reset_index(drop=True)

    def parse_tenure(val):
        if pd.isna(val):
            return np.nan
        try:
            v = float(val)
            return v if 1 <= v <= 72 else np.nan
        except ValueError:
            return np.nan

    def parse_charges(val):
        if pd.isna(val):
            return np.nan
        try:
            v = float(val)
            return v if v > 0 else np.nan
        except ValueError:
            return np.nan

    def parse_calls(val):
        if pd.isna(val):
            return np.nan
        try:
            return float(val)
        except ValueError:
            return np.nan

    df["tenure_months"] = df["tenure_months"].apply(parse_tenure)
    df["monthly_charges_inr"] = df["monthly_charges_inr"].apply(parse_charges)
    df["support_calls_30d"] = df["support_calls_30d"].apply(parse_calls)
    df["total_billed_inr"] = df["total_billed_inr"].apply(parse_calls)

    df["tenure_months_imputed"] = df["tenure_months"].isna()
    df["monthly_charges_inr_imputed"] = df["monthly_charges_inr"].isna()
    df["support_calls_30d_imputed"] = df["support_calls_30d"].isna()

    df["tenure_months"] = df["tenure_months"].fillna(df["tenure_months"].median())
    df["support_calls_30d"] = df["support_calls_30d"].fillna(df["support_calls_30d"].median())
    plan_medians = df.groupby("plan_id")["monthly_charges_inr"].transform("median")
    df["monthly_charges_inr"] = df["monthly_charges_inr"].fillna(plan_medians)

    parsed_sd = pd.to_datetime(df["signup_date"], format="%Y-%m-%d", errors="coerce")
    df["signup_date_invalid"] = parsed_sd.isna()
    df["signup_date"] = parsed_sd.dt.strftime("%Y-%m-%d").fillna("")

    neither_imputed = (~df["tenure_months_imputed"]) & (~df["monthly_charges_inr_imputed"])
    expected_bill = df["tenure_months"] * df["monthly_charges_inr"]
    df["billing_mismatch"] = neither_imputed & ((df["total_billed_inr"] - expected_bill).abs() > 1e-6)

    df = df.sort_values(by="subscriber_id").reset_index(drop=True)
    for int_col in ["tenure_months", "support_calls_30d", "retention_offer_declined", "churned"]:
        df[int_col] = df[int_col].astype(float).astype(int)

    final_cols = [
        "subscriber_id", "name", "phone", "city", "plan_id", "contract",
        "tenure_months", "monthly_charges_inr", "support_calls_30d", "autopay",
        "signup_date", "cancellation_reason", "retention_offer_declined", "churned",
        "tenure_months_imputed", "monthly_charges_inr_imputed", "support_calls_30d_imputed",
        "billing_mismatch", "signup_date_invalid",
    ]
    return df[final_cols].copy(), rejected, exact_dups_dropped, stale_key_dups_dropped
def clean_pipeline(raw_df, valid_plans):
    clean_subs, rejected, exact_dups_dropped, stale_key_dups_dropped = clean_subscribers_table(raw_df, valid_plans)
    rejected_subs_count = len(rejected)

    api = MockTicketAPI()
    tickets_raw, _ = fetch_all(api, per_page=50, sleep=lambda s: None)
    clean_sub_ids = set(clean_subs["subscriber_id"])

    valid_tickets = []
    rejected_tickets_count = 0
    for t in tickets_raw:
        if t["subscriber_id"] not in clean_sub_ids:
            rejected.append({"entity": "ticket", "record_id": t["ticket_id"], "reason": "orphan_subscriber"})
            rejected_tickets_count += 1
        else:
            t_copy = dict(t)
            t_copy["created_at"] = pd.to_datetime(t_copy["created_at"]).strftime("%Y-%m-%dT%H:%M:%S")
            if t_copy["resolution_hours"] is None:
                t_copy["resolution_hours"] = ""
            valid_tickets.append(t_copy)

    ticket_cols = [
        "ticket_id", "subscriber_id", "created_at", "category", "channel",
        "priority", "city", "agent_id", "resolution_hours", "text",
    ]
    clean_tickets = pd.DataFrame(valid_tickets)[ticket_cols].sort_values(by="ticket_id").reset_index(drop=True)

    usage_raw = pd.read_csv("data/monthly_usage.csv", dtype=str, keep_default_na=False)
    valid_usage_mask = []
    rejected_usage_count = 0
    for _, urow in usage_raw.iterrows():
        if urow["subscriber_id"] not in clean_sub_ids:
            rec_key = urow["subscriber_id"] + "|" + urow["month"]
            rejected.append({"entity": "monthly_usage", "record_id": rec_key, "reason": "orphan_subscriber"})
            rejected_usage_count += 1
            valid_usage_mask.append(False)
        else:
            valid_usage_mask.append(True)

    clean_usage = usage_raw[valid_usage_mask].copy().reset_index(drop=True)
    rejected_df = pd.DataFrame(rejected, columns=["entity", "record_id", "reason"])

    stats = {
        "exact_duplicates_dropped": int(exact_dups_dropped),
        "stale_key_duplicates_dropped": int(stale_key_dups_dropped),
        "rejected_subscribers": int(rejected_subs_count),
        "imputed_tenure_months": int(clean_subs["tenure_months_imputed"].sum()),
        "imputed_monthly_charges_inr": int(clean_subs["monthly_charges_inr_imputed"].sum()),
        "imputed_support_calls_30d": int(clean_subs["support_calls_30d_imputed"].sum()),
        "billing_mismatch_flagged": int(clean_subs["billing_mismatch"].sum()),
        "signup_date_invalid_flagged": int(clean_subs["signup_date_invalid"].sum()),
        "subscribers_out": int(len(clean_subs)),
        "tickets_out": int(len(clean_tickets)),
        "usage_rows_out": int(len(clean_usage)),
        "rejected_tickets": int(rejected_tickets_count),
        "rejected_usage_rows": int(rejected_usage_count),
    }
    return clean_subs, clean_tickets, clean_usage, rejected_df, stats


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        h.update(f.read())
    return h.hexdigest()


def imputation_experiment(clean_subs):
    eligible = clean_subs[~clean_subs["monthly_charges_inr_imputed"]].sort_values("subscriber_id").reset_index(drop=True)
    n = len(eligible)
    rng = random.Random(7)
    hidden_idx = set(rng.sample(range(n), 200))

    train_mask = [i not in hidden_idx for i in range(n)]
    test_mask = [i in hidden_idx for i in range(n)]

    train_df = eligible[train_mask]
    test_df = eligible[test_mask].copy()
    actual = test_df["monthly_charges_inr"].values

    g_mean = train_df["monthly_charges_inr"].mean()
    mae_mean = float(np.mean(np.abs(actual - g_mean)))

    g_med = train_df["monthly_charges_inr"].median()
    mae_med = float(np.mean(np.abs(actual - g_med)))

    plan_med_map = train_df.groupby("plan_id")["monthly_charges_inr"].median().to_dict()
    pred_plan = test_df["plan_id"].map(plan_med_map).values
    mae_plan = float(np.mean(np.abs(actual - pred_plan)))

    return pd.DataFrame([
        {"strategy": "global_mean", "mae_inr": round(mae_mean, 4)},
        {"strategy": "global_median", "mae_inr": round(mae_med, 4)},
        {"strategy": "plan_median", "mae_inr": round(mae_plan, 4)},
    ])


def main():
    os.makedirs("data/clean", exist_ok=True)
    os.makedirs("outputs", exist_ok=True)

    plans_df = pd.read_csv("data/plans.csv", dtype=str)
    valid_plans = set(plans_df["plan_id"].str.strip())
    raw_df = pd.read_csv("data/raw_subscribers.csv", dtype=str, keep_default_na=False)

    audit_df = audit_subscribers(raw_df, valid_plans)
    audit_df.to_csv("outputs/audit_report.csv", index=False)

    clean_subs1, _, _, _, _ = clean_pipeline(raw_df, valid_plans)
    clean_subs1.to_csv("data/clean/subscribers.csv", index=False)
    hash1 = sha256_file("data/clean/subscribers.csv")

    clean_subs, clean_tickets, clean_usage, rejected_df, stats = clean_pipeline(raw_df, valid_plans)
    clean_subs.to_csv("data/clean/subscribers.csv", index=False)
    hash2 = sha256_file("data/clean/subscribers.csv")

    clean_tickets.to_csv("data/clean/tickets.csv", index=False)
    clean_usage.to_csv("data/clean/monthly_usage.csv", index=False)
    rejected_df.to_csv("outputs/rejected_rows.csv", index=False)

    stats["sha256_run1"] = hash1
    stats["sha256_run2"] = hash2
    assert hash1 == hash2, "Cleaning is not reproducible: SHA-256 mismatch"
    with open("outputs/clean_log.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    raw_records = raw_df.to_dict(orient="records")
    clean_records = pd.read_csv("data/clean/subscribers.csv", dtype=str, keep_default_na=False).to_dict(orient="records")
    val_rows = run_validation(raw_records, "raw") + run_validation(clean_records, "clean")
    pd.DataFrame(val_rows).to_csv("outputs/validation_report.csv", index=False)

    imp_df = imputation_experiment(clean_subs)
    imp_df.to_csv("outputs/imputation_experiment.csv", index=False)

    print("Part A clean complete:", json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()


