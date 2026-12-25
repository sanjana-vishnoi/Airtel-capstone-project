import json
import os
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

def main():
    os.makedirs("outputs", exist_ok=True)

    # Load subscriber features in exact file order (do not sort or shuffle)
    df = pd.read_csv("outputs/subscriber_features.csv")

    # Fill empty ticket counts with 0 before encoding or splitting
    df["tickets_90d"] = df["tickets_90d"].fillna(0)
    df["high_priority_tickets"] = df["high_priority_tickets"].fillna(0)

    numeric_candidates = [
        "tenure_months",
        "monthly_charges_inr",
        "support_calls_30d",
        "autopay",
        "tickets_90d",
        "avg_resolution_hours",
        "high_priority_tickets",
        "usage_change_pct",
        "usage_3m_avg_gb",
    ]
    cat_candidates = ["line", "contract"]
    candidates = numeric_candidates + cat_candidates

    # One-hot encode categoricals before the split -> 12 numeric features
    X = pd.get_dummies(df[candidates], columns=cat_candidates, drop_first=True).astype(float)
    y = df["churned"].astype(int).to_numpy()

    # 1. Stratified 80/20 train-test split and lazy majority baseline
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    lazy_preds = np.zeros_like(y_test)
    lazy_acc = round(float(accuracy_score(y_test, lazy_preds)), 4)
    lazy_rec = round(float(recall_score(y_test, lazy_preds, zero_division=0)), 4)

    # 2. Hunt for data leakage (scan 11 columns & compare clean vs leaky LR)
    leak_cols = ["retention_offer_declined", "cancellation_reason"]
    scan_rows = []
    for col in numeric_candidates + leak_cols:
        if col == "cancellation_reason":
            s = (df[col].fillna("").astype(str).str.strip() != "").astype(float).to_numpy()
        else:
            s = pd.to_numeric(df[col], errors="coerce")
            if col == "avg_resolution_hours":
                s = s.fillna(s.median())
            s = s.to_numpy(dtype=float)
        raw_auc = float(roc_auc_score(y, s))
        dir_free_auc = max(raw_auc, 1.0 - raw_auc)
        scan_rows.append((col, round(dir_free_auc, 4), bool(dir_free_auc >= 0.90)))

    pd.DataFrame(scan_rows, columns=["feature", "single_feature_auc", "flagged"]).to_csv(
        "outputs/leakage_scan.csv", index=False
    )

    X_leaks = X.copy()
    X_leaks["retention_offer_declined"] = df["retention_offer_declined"].astype(float)
    X_leaks["cancellation_reason_nonempty"] = (
        df["cancellation_reason"].fillna("").astype(str).str.strip() != ""
    ).astype(float)

    Xl_train, Xl_test, _, _ = train_test_split(
        X_leaks, y, test_size=0.2, random_state=42, stratify=y
    )

    leak_comp_rows = []
    for variant, Xtr, Xte in [("clean", X_train, X_test), ("with_leaks", Xl_train, Xl_test)]:
        pipe = make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            LogisticRegression(random_state=42, max_iter=1000),
        )
        pipe.fit(Xtr, y_train)
        probs = pipe.predict_proba(Xte)[:, 1]
        test_auc = round(float(roc_auc_score(y_test, probs)), 4)
        coefs = np.abs(pipe.named_steps["logisticregression"].coef_[0])
        largest = float(np.max(coefs))
        others = np.delete(coefs, int(np.argmax(coefs)))
        med_other = float(np.median(others))
        leak_comp_rows.append((variant, test_auc, round(largest, 4), round(med_other, 4)))

    pd.DataFrame(
        leak_comp_rows,
        columns=["variant", "test_auc", "largest_abs_coefficient", "median_abs_other_coefficients"],
    ).to_csv("outputs/leakage_model_comparison.csv", index=False)

    # 3. Compare 16 models using 5-fold StratifiedKFold cross-validation
    cv = StratifiedKFold(5, shuffle=True, random_state=42)
    models = [
        ("lr", LogisticRegression(random_state=42, max_iter=1000)),
        ("knn_k3", KNeighborsClassifier(n_neighbors=3)),
        ("knn_k5", KNeighborsClassifier(n_neighbors=5)),
        ("knn_k7", KNeighborsClassifier(n_neighbors=7)),
        ("knn_k9", KNeighborsClassifier(n_neighbors=9)),
        ("knn_k11", KNeighborsClassifier(n_neighbors=11)),
        ("knn_k7_manhattan", KNeighborsClassifier(n_neighbors=7, p=1)),
        ("dt_entropy", DecisionTreeClassifier(criterion="entropy", random_state=42)),
        ("dt_gini", DecisionTreeClassifier(criterion="gini", random_state=42)),
        ("dt_entropy_d4", DecisionTreeClassifier(criterion="entropy", max_depth=4, random_state=42)),
        ("rf_10", RandomForestClassifier(n_estimators=10, random_state=42)),
        ("rf_20", RandomForestClassifier(n_estimators=20, random_state=42)),
        ("rf_50", RandomForestClassifier(n_estimators=50, random_state=42)),
        ("rf_100", RandomForestClassifier(n_estimators=100, random_state=42)),
        ("gb_lr0.1", GradientBoostingClassifier(learning_rate=0.1, max_depth=3, n_estimators=100, random_state=42)),
        ("gb_lr0.5", GradientBoostingClassifier(learning_rate=0.5, max_depth=3, n_estimators=100, random_state=42)),
    ]

    comp_rows = []
    for name, clf in models:
        pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), clf)
        res = cross_validate(
            pipe, X_train, y_train, cv=cv,
            scoring=["f1", "roc_auc", "accuracy"], return_train_score=True,
        )
        f1_mean = float(np.mean(res["test_f1"]))
        f1_std = float(np.std(res["test_f1"], ddof=1))
        auc_mean = float(np.mean(res["test_roc_auc"]))
        auc_std = float(np.std(res["test_roc_auc"], ddof=1))
        comp_rows.append((
            name,
            round(f1_mean, 4),
            round(f1_std, 4),
            round(auc_mean, 4),
            round(auc_std, 4),
            round(auc_mean - 2.0 * auc_std, 4),
            round(auc_mean + 2.0 * auc_std, 4),
            round(float(np.mean(res["test_accuracy"])), 4),
            round(float(np.mean(res["train_accuracy"])), 4),
            round(float(np.mean(res["fit_time"])), 6),
        ))

    pd.DataFrame(
        comp_rows,
        columns=[
            "model", "cv_f1_mean", "cv_f1_std", "cv_auc_mean", "cv_auc_std",
            "cv_auc_low", "cv_auc_high", "cv_accuracy_mean", "train_accuracy_mean", "fit_seconds_mean",
        ],
    ).to_csv("outputs/model_comparison.csv", index=False)
    
     # 4. Handle class imbalance three ways (none, class_weight_balanced, smote)
    imp = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(imp.fit_transform(X_train))
    X_test_scaled = scaler.transform(imp.transform(X_test))

    sm = SMOTE(random_state=42)
    X_train_sm, y_train_sm = sm.fit_resample(X_train_scaled, y_train)

    split_baseline = {
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "train_churners": int(np.sum(y_train)),
        "test_churners": int(np.sum(y_test)),
        "lazy_accuracy": lazy_acc,
        "lazy_recall": lazy_rec,
        "smote_train_rows": int(len(X_train_sm)),
        "smote_train_churners": int(np.sum(y_train_sm)),
    }
    with open("outputs/split_and_baseline.json", "w", encoding="utf-8") as f:
        json.dump(split_baseline, f, indent=2)

    imb_strategies = [
        ("none", LogisticRegression(random_state=42, max_iter=1000), X_train_scaled, y_train),
        ("class_weight_balanced", LogisticRegression(class_weight="balanced", random_state=42, max_iter=1000), X_train_scaled, y_train),
        ("smote", LogisticRegression(random_state=42, max_iter=1000), X_train_sm, y_train_sm),
    ]
    imb_rows = []
    for strat, clf, Xtr_s, ytr_s in imb_strategies:
        clf.fit(Xtr_s, ytr_s)
        preds = clf.predict(X_test_scaled)
        probs = clf.predict_proba(X_test_scaled)[:, 1]
        imb_rows.append((
            strat,
            round(float(accuracy_score(y_test, preds)), 4),
            round(float(precision_score(y_test, preds, zero_division=0)), 4),
            round(float(recall_score(y_test, preds, zero_division=0)), 4),
            round(float(f1_score(y_test, preds, zero_division=0)), 4),
            round(float(roc_auc_score(y_test, probs)), 4),
        ))

    pd.DataFrame(
        imb_rows, columns=["strategy", "accuracy", "precision", "recall", "f1", "roc_auc"]
    ).to_csv("outputs/imbalance_comparison.csv", index=False)

    # 5. Choose decision threshold by net monetary value (INR)
    plain_lr = LogisticRegression(random_state=42, max_iter=1000)
    plain_lr.fit(X_train_scaled, y_train)
    test_probs = plain_lr.predict_proba(X_test_scaled)[:, 1]

    thresholds = [round(0.10 + 0.05 * i, 2) for i in range(13)]
    thresh_rows = []
    for t in thresholds:
        preds = (test_probs >= t).astype(int)
        tp = int(np.sum((preds == 1) & (y_test == 1)))
        fp = int(np.sum((preds == 1) & (y_test == 0)))
        fn = int(np.sum((preds == 0) & (y_test == 1)))
        prec = round(float(precision_score(y_test, preds, zero_division=0)), 4)
        rec = round(float(recall_score(y_test, preds, zero_division=0)), 4)
        f1 = round(float(f1_score(y_test, preds, zero_division=0)), 4)
        net_val = round(float(tp * 0.35 * 4800.0 - (tp + fp) * 500.0), 2)
        thresh_rows.append((t, tp, fp, fn, prec, rec, f1, net_val))

    thresh_df = pd.DataFrame(
        thresh_rows,
        columns=["threshold", "tp", "fp", "fn", "precision", "recall", "f1", "net_value_inr"],
    )
    thresh_df.to_csv("outputs/threshold_table.csv", index=False)
    # D-4: same 13 thresholds with the contact cost doubled to INR 1,000
    dbl = thresh_df[["threshold", "tp", "fp"]].copy()
    dbl["net_value_inr_cost_1000"] = (
        dbl["tp"] * 0.35 * 4800.0 - (dbl["tp"] + dbl["fp"]) * 1000.0
    ).round(2)
    dbl[["threshold", "net_value_inr_cost_1000"]].to_csv(
        "outputs/threshold_table_cost_1000.csv", index=False
    )
    best = dbl.loc[dbl["net_value_inr_cost_1000"].idxmax()]
    with open("outputs/threshold_cost_1000.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "threshold": float(best["threshold"]),
                "net_value_inr": float(best["net_value_inr_cost_1000"]),
            },
            f,
            indent=2,
        )
    best_nv_idx = int(thresh_df["net_value_inr"].idxmax())
    chosen_t = float(thresh_df.loc[best_nv_idx, "threshold"])
    chosen_nv = float(thresh_df.loc[best_nv_idx, "net_value_inr"])

    best_f1_idx = int(thresh_df["f1"].idxmax())
    f1_opt_t = float(thresh_df.loc[best_f1_idx, "threshold"])
    nv_at_f1 = float(thresh_df.loc[best_f1_idx, "net_value_inr"])

    chosen_out = {
        "threshold": chosen_t,
        "net_value_inr": chosen_nv,
        "f1_optimal_threshold": f1_opt_t,
        "net_value_at_f1_optimal_inr": nv_at_f1,
    }
    with open("outputs/chosen_threshold.json", "w", encoding="utf-8") as f:
        json.dump(chosen_out, f, indent=2)

    # 6. Export LR coefficients and out-of-fold churn scores for all 2,388 subscribers
    coef_df = pd.DataFrame({
        "feature": list(X.columns),
        "coefficient": [round(float(c), 4) for c in plain_lr.coef_[0]],
    })
    coef_df.to_csv("outputs/lr_coefficients.csv", index=False)

    full_pipe = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(random_state=42, max_iter=1000),
    )
    oof_probs = cross_val_predict(
        full_pipe, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=42), method="predict_proba"
    )[:, 1]
    oof_probs_rounded = np.round(oof_probs, 4)

    def assign_band(p):
        if p >= chosen_t:
            return "High"
        elif p >= chosen_t / 2.0:
            return "Medium"
        return "Low"

    bands = [assign_band(p) for p in oof_probs_rounded]
    scores_df = pd.DataFrame({
        "subscriber_id": df["subscriber_id"],
        "churn_probability": oof_probs_rounded,
        "risk_band": bands,
    })
    scores_df.to_csv("outputs/churn_scores.csv", index=False)

    oof_auc = round(float(roc_auc_score(y, oof_probs)), 4)
    rows_per_band = {b: int(np.sum(np.array(bands) == b)) for b in ["High", "Medium", "Low"]}
    churn_rate_per_band = {
        b: (round(float(np.mean(y[np.array(bands) == b])), 4) if np.any(np.array(bands) == b) else 0.0)
        for b in ["High", "Medium", "Low"]
    }

    summary_out = {
        "oof_roc_auc": oof_auc,
        "threshold": chosen_t,
        "rows_per_band": rows_per_band,
        "churn_rate_per_band": churn_rate_per_band,
    }
    with open("outputs/churn_scores_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary_out, f, indent=2)

    print("Part D models, threshold, and churn scores generated successfully.")

if __name__ == "__main__":
    main()


