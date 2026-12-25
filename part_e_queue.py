import json
import os
import pandas as pd

def main():
    os.makedirs("outputs", exist_ok=True)
    ext = pd.read_csv("outputs/extraction_results.csv", dtype=str, keep_default_na=False)
    tickets = pd.read_csv("data/clean/tickets.csv", dtype=str, keep_default_na=False)
    scores = pd.read_csv("outputs/churn_scores.csv")
    feats = pd.read_csv("outputs/subscriber_features.csv", usecols=["subscriber_id", "churned"])

    acc = ext[ext["status"] == "accepted"][["ticket_id", "issue_type", "urgency"]].copy()
    merged = (
        acc.merge(tickets[["ticket_id", "subscriber_id", "created_at"]], on="ticket_id", how="left")
        .merge(scores[["subscriber_id", "churn_probability", "risk_band"]], on="subscriber_id", how="left")
    )

    urg_order = {"urgent": 0, "normal": 1, "low": 2}
    band_order = {"High": 0, "Medium": 1, "Low": 2}
    merged["urg_rank"] = merged["urgency"].map(urg_order)
    merged["band_rank"] = merged["risk_band"].map(band_order)

    # Urgency-only queue (top 25): urgency, created_at, ticket_id
    u_top25 = (
        merged.sort_values(by=["urg_rank", "created_at", "ticket_id"], ascending=[True, True, True])
        .head(25)
        .reset_index(drop=True)
    )

    # Risk-aware queue (top 25): urgency, risk_band, created_at, ticket_id
    r_top25 = (
        merged.sort_values(
            by=["urg_rank", "band_rank", "created_at", "ticket_id"],
            ascending=[True, True, True, True],
        )
        .head(25)
        .reset_index(drop=True)
    )

    r_top25[["ticket_id", "subscriber_id", "urgency", "issue_type", "risk_band", "churn_probability"]].to_csv(
        "outputs/priority_queue.csv", index=False
    )

    base_churn = round(float(feats["churned"].mean()), 4)

    u_subs = u_top25[["subscriber_id"]].drop_duplicates().merge(feats, on="subscriber_id", how="left")
    u_distinct = int(len(u_subs))
    u_rate = round(float(u_subs["churned"].mean()), 4)

    r_subs = r_top25[["subscriber_id"]].drop_duplicates().merge(feats, on="subscriber_id", how="left")
    r_distinct = int(len(r_subs))
    r_rate = round(float(r_subs["churned"].mean()), 4)

    lift = round(r_rate / base_churn, 4)
    u_low_tickets = int((u_top25["risk_band"] == "Low").sum())

    summary = {
        "base_churn_rate": base_churn,
        "urgency_only_distinct_subscribers": u_distinct,
        "urgency_only_churn_rate": u_rate,
        "risk_aware_distinct_subscribers": r_distinct,
        "risk_aware_churn_rate": r_rate,
        "risk_aware_lift": lift,
        "urgency_only_low_band_tickets": u_low_tickets,
    }
    with open("outputs/queue_evaluation.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("Part E5 priority queue generated successfully.")

if __name__ == "__main__":
    main()

