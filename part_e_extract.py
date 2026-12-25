import json
import os
import pandas as pd
from contract import build_prompt, check, clean_for_prompt, parse
from mock_llm import mock_extract

def extract(ticket_id: str, text: str, max_attempts: int = 2) -> dict:
    feedback = ""
    last_reason = ""
    total_chars = 0

    for attempt in range(1, max_attempts + 1):
        prompt = build_prompt(text, feedback=feedback)
        total_chars += len(prompt)
        raw = mock_extract(prompt, ticket_id, attempt)

        try:
            obj = parse(raw)
        except Exception as exc:
            last_reason = "parse"
            feedback = f"Your previous response was invalid: JSON parse error ({exc})."
            continue

        problems = check(obj)
        if problems:
            last_reason = "validation"
            feedback = "Your previous response was invalid: " + "; ".join(problems)
            continue

        return {
            "ticket_id": ticket_id,
            "status": "accepted",
            "attempts": attempt,
            "failure_reason": "",
            "issue_type": obj["issue_type"],
            "urgency": obj["urgency"],
            "prompt_chars": total_chars,
        }

    return {
        "ticket_id": ticket_id,
        "status": "rejected",
        "attempts": max_attempts,
        "failure_reason": last_reason,
        "issue_type": "",
        "urgency": "",
        "prompt_chars": total_chars,
    }

def main():
    os.makedirs("outputs", exist_ok=True)
    tickets = pd.read_csv("data/clean/tickets.csv").sort_values("ticket_id").head(300).copy()

    raw_texts = tickets["text"].astype(str).tolist()
    cleaned_texts = [clean_for_prompt(t) for t in raw_texts]

    chars_before = int(sum(len(t) for t in raw_texts))
    chars_after = int(sum(len(t) for t in cleaned_texts))
    reduction_pct = round(100.0 * (chars_before - chars_after) / chars_before, 2)

    with open("outputs/prompt_cleaning.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "chars_before": chars_before,
                "chars_after": chars_after,
                "reduction_pct": reduction_pct,
            },
            f,
            indent=2,
        )

    tradeoff_rows = list()
    results_m2 = None

    for m in (1, 2, 3):
        recs = [
            extract(tid, ctext, max_attempts=m)
            for tid, ctext in zip(tickets["ticket_id"].tolist(), cleaned_texts)
        ]
        res_df = pd.DataFrame(recs)
        accepted_cnt = int((res_df["status"] == "accepted").sum())
        rejected_cnt = int((res_df["status"] == "rejected").sum())
        mean_att = round(float(res_df["attempts"].sum()) / len(res_df), 4)
        tot_chars = int(res_df["prompt_chars"].sum())
        tradeoff_rows.append((m, accepted_cnt, rejected_cnt, mean_att, tot_chars))

        if m == 2:
            results_m2 = res_df.copy()

    pd.DataFrame(
        tradeoff_rows,
        columns=["max_attempts", "accepted", "rejected", "mean_attempts", "prompt_chars"],
    ).to_csv("outputs/extraction_tradeoff.csv", index=False)

    out_cols = ["ticket_id", "status", "attempts", "failure_reason", "issue_type", "urgency"]
    results_m2[out_cols].to_csv("outputs/extraction_results.csv", index=False)

    cat_map = {
        "billing": "billing",
        "router": "technical",
        "roaming": "technical",
        "sim": "technical",
        "cancellation": "cancellation",
        "other": "other",
    }
    merged = results_m2.merge(tickets[["ticket_id", "category"]], on="ticket_id", how="left")
    acc_df = merged[merged["status"] == "accepted"].copy()
    acc_df["expected_issue"] = acc_df["category"].map(cat_map)
    agreement = round(float((acc_df["issue_type"] == acc_df["expected_issue"]).mean()), 4)

    with open("outputs/extraction_quality.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "accepted": int(len(acc_df)),
                "issue_type_agreement": agreement,
            },
            f,
            indent=2,
        )

    print("Part E1 extraction files generated successfully.")

if __name__ == "__main__":
    main()

