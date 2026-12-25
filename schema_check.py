import os
import pandas as pd

SCHEMA = {
    "subscriber_id": {"type": "str", "required": True},
    "plan_id": {
        "type": "str",
        "required": True,
        "allowed": ["P01", "P02", "P03", "P04", "P05", "P06", "P07", "P08"],
    },
    "contract": {
        "type": "str",
        "required": True,
        "allowed": ["month-to-month", "one-year", "two-year"],
    },
    "tenure_months": {"type": "int", "required": True, "min": 1, "max": 72},
    "monthly_charges_inr": {"type": "float", "required": True, "min": 1, "max": 3000},
    "support_calls_30d": {"type": "int", "required": True, "min": 0, "max": 20},
    "autopay": {"type": "str", "required": True, "allowed": ["Yes", "No"]},
}

MISSING_TOKENS = {"", "NA", "null", "None"}


def safe_int(val):
    try:
        return int(str(val).strip())
    except (ValueError, TypeError):
        return None


def safe_float(val):
    try:
        return float(str(val).strip())
    except (ValueError, TypeError):
        return None


def validate_record(record, schema=SCHEMA):
    violations = []
    for field, rules in schema.items():
        raw_val = record.get(field, "")
        str_val = "" if raw_val is None else str(raw_val).strip()

        if str_val in MISSING_TOKENS:
            if rules.get("required"):
                violations.append((field, "required"))
            continue

        expected_type = rules.get("type")
        if expected_type == "int":
            val = safe_int(str_val)
            if val is None:
                violations.append((field, "type"))
                continue
        elif expected_type == "float":
            val = safe_float(str_val)
            if val is None:
                violations.append((field, "type"))
                continue
        else:
            val = str_val

        if "min" in rules and val < rules["min"]:
            violations.append((field, "min"))
        if "max" in rules and val > rules["max"]:
            violations.append((field, "max"))
        if "allowed" in rules and val not in rules["allowed"]:
            violations.append((field, "allowed"))

    return violations


def generate_validation_rows(records, stage):
    counts = {}
    rows_with_any = 0
    for rec in records:
        v = validate_record(rec, SCHEMA)
        if v:
            rows_with_any += 1
            for field, rule in v:
                counts[(field, rule)] = counts.get((field, rule), 0) + 1

    out = []
    for field, rule in sorted(counts.keys()):
        out.append(
            {
                "stage": stage,
                "field": field,
                "rule": rule,
                "violations": counts[(field, rule)],
            }
        )
    out.append(
        {
            "stage": stage,
            "field": "ALL",
            "rule": "rows_with_any_violation",
            "violations": rows_with_any,
        }
    )
    return out


def main():
    os.makedirs("outputs", exist_ok=True)
    raw_df = pd.read_csv("data/raw_subscribers.csv", dtype=str, keep_default_na=False)
    all_rows = generate_validation_rows(raw_df.to_dict(orient="records"), "raw")

    clean_path = "data/clean/subscribers.csv"
    if os.path.exists(clean_path):
        clean_df = pd.read_csv(clean_path, dtype=str, keep_default_na=False)
        all_rows.extend(generate_validation_rows(clean_df.to_dict(orient="records"), "clean"))

    report = pd.DataFrame(all_rows)
    report.to_csv("outputs/validation_report.csv", index=False)
    print(report.to_string(index=False))


if __name__ == "__main__":
    main()
