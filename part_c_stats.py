import json
import os
import numpy as np
import pandas as pd
from scipy import stats

def main():
    os.makedirs("outputs", exist_ok=True)

    tickets = pd.read_csv("data/clean/tickets.csv")
    agents = pd.read_csv("data/agents.csv")

    closed = tickets[tickets["resolution_hours"].notna()].copy()
    closed["resolution_hours"] = closed["resolution_hours"].astype(float)
    vals = closed["resolution_hours"].to_numpy(dtype=float)

    # 1. Describe and flag outliers
    n = int(len(vals))
    mean_val = float(np.mean(vals))
    median_val = float(np.median(vals))
    std_sample = float(np.std(vals, ddof=1))
    std_population = float(np.std(vals, ddof=0))
    skew_val = float(closed["resolution_hours"].skew())
    q1 = float(np.percentile(vals, 25))
    q3 = float(np.percentile(vals, 75))
    iqr = q3 - q1

    desc_rows = [
        ("n", n),
        ("mean", round(mean_val, 4)),
        ("median", round(median_val, 4)),
        ("std_sample", round(std_sample, 4)),
        ("std_population", round(std_population, 4)),
        ("skew", round(skew_val, 4)),
        ("q1", round(q1, 4)),
        ("q3", round(q3, 4)),
    ]
    pd.DataFrame(desc_rows, columns=["metric", "value"]).to_csv(
        "outputs/descriptives.csv", index=False
    )

    z_scores = np.abs((vals - mean_val) / std_population)
    outlier_rows = [
        ("iqr", 1.0, int(np.sum(vals > q3 + 1.0 * iqr))),
        ("iqr", 1.5, int(np.sum(vals > q3 + 1.5 * iqr))),
        ("iqr", 3.0, int(np.sum(vals > q3 + 3.0 * iqr))),
        ("zscore", 3, int(np.sum(z_scores > 3.0))),
    ]
    pd.DataFrame(outlier_rows, columns=["method", "parameter", "count"]).to_csv(
        "outputs/outliers.csv", index=False
    )

    # 2. Sampling and Central Limit Theorem
    pop_city_shares = closed["city"].value_counts(normalize=True)

    def sample_metrics(method_name, sample_df):
        s_mean = float(sample_df["resolution_hours"].mean())
        mean_err = abs(s_mean - mean_val)
        s_shares = sample_df["city"].value_counts(normalize=True).reindex(
            pop_city_shares.index, fill_value=0.0
        )
        tvd = 0.5 * float(np.abs(s_shares - pop_city_shares).sum())
        return (method_name, int(len(sample_df)), round(mean_err, 6), round(tvd, 6))

    srs = closed.sample(400, random_state=7)
    stratified = closed.groupby("city", group_keys=False).sample(
        frac=400 / len(closed), random_state=7
    )
    convenience = closed.sort_values(["city", "ticket_id"]).head(400)

    sampling_rows = [
        sample_metrics("srs", srs),
        sample_metrics("stratified", stratified),
        sample_metrics("convenience", convenience),
    ]
    pd.DataFrame(
        sampling_rows, columns=["method", "n", "mean_error", "city_tvd"]
    ).to_csv("outputs/sampling.csv", index=False)

    rng_clt = np.random.default_rng(42)
    sample_means = np.array(
        [rng_clt.choice(vals, size=50, replace=True).mean() for _ in range(500)],
        dtype=float,
    )
    emp_sd = float(np.std(sample_means, ddof=1))
    theo_se = float(std_population / np.sqrt(50))
    clt_out = {
        "empirical_sd_of_means": round(emp_sd, 4),
        "theoretical_se": round(theo_se, 4),
        "ratio": round(emp_sd / theo_se, 4),
        "skew_of_means": round(float(pd.Series(sample_means).skew()), 4),
        "skew_of_population": round(skew_val, 4),
    }
    with open("outputs/clt.json", "w", encoding="utf-8") as f:
        json.dump(clt_out, f, indent=2)

    # 3. Five hypothesis tests at alpha = 0.05
    alpha = 0.05
    tests_out = []

    # T1: one-sample H0 mean = 24
    df1 = n - 1
    t1_stat = float((mean_val - 24.0) / (std_sample / np.sqrt(n)))
    t1_p = float(2.0 * stats.t.sf(abs(t1_stat), df=df1))
    tests_out.append((
        "T1",
        "One-sample t-test: closed resolution_hours vs 24h",
        round(t1_stat, 4),
        df1,
        t1_p,
        "reject_H0" if t1_p < alpha else "fail_to_reject_H0",
    ))

    # T2: two-sample weekday vs weekend
    dt = pd.to_datetime(closed["created_at"])
    is_weekend = dt.dt.day_of_week >= 5
    wd = closed.loc[~is_weekend, "resolution_hours"].to_numpy(dtype=float)
    we = closed.loc[is_weekend, "resolution_hours"].to_numpy(dtype=float)
    n1, n2 = len(wd), len(we)
    s1_sq, s2_sq = float(np.var(wd, ddof=1)), float(np.var(we, ddof=1))
    t2_stat = float((np.mean(wd) - np.mean(we)) / np.sqrt(s1_sq / n1 + s2_sq / n2))
    df2 = n1 + n2 - 2
    t2_p = float(2.0 * stats.t.sf(abs(t2_stat), df=df2))
    tests_out.append((
        "T2",
        "Two-sample t-test: weekday vs weekend resolution_hours",
        round(t2_stat, 4),
        df2,
        t2_p,
        "reject_H0" if t2_p < alpha else "fail_to_reject_H0",
    ))

    # T3: paired hours_before - hours_after for 30 agents
    diffs = (agents["hours_before"] - agents["hours_after"]).to_numpy(dtype=float)
    n3 = len(diffs)
    df3 = n3 - 1
    t3_stat = float(np.mean(diffs) / (np.std(diffs, ddof=1) / np.sqrt(n3)))
    t3_p = float(2.0 * stats.t.sf(abs(t3_stat), df=df3))
    tests_out.append((
        "T3",
        "Paired t-test: agent hours_before minus hours_after",
        round(t3_stat, 4),
        df3,
        t3_p,
        "reject_H0" if t3_p < alpha else "fail_to_reject_H0",
    ))

    # T4: one-way ANOVA across 4 metro cities
    metros = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]
    metro_df = closed[closed["city"].isin(metros)].copy()
    groups = [
        metro_df.loc[metro_df["city"] == c, "resolution_hours"].to_numpy(dtype=float)
        for c in metros
    ]
    f_stat, p4 = stats.f_oneway(*groups)
    df4_between = len(metros) - 1
    tests_out.append((
        "T4",
        "One-way ANOVA: resolution_hours across 4 metro cities",
        round(float(f_stat), 4),
        df4_between,
        float(p4),
        "reject_H0" if float(p4) < alpha else "fail_to_reject_H0",
    ))

    # T5: chi-square test of independence (4 metro cities vs channel)
    ct = pd.crosstab(metro_df["city"], metro_df["channel"])
    chi2_stat, p5, dof5, _ = stats.chi2_contingency(ct)
    tests_out.append((
        "T5",
        "Chi-square test: 4 metro cities vs ticket channel",
        round(float(chi2_stat), 4),
        int(dof5),
        float(p5),
        "reject_H0" if float(p5) < alpha else "fail_to_reject_H0",
    ))

    pd.DataFrame(
        tests_out,
        columns=["test_id", "description", "statistic", "df", "p_value", "decision"],
    ).to_csv("outputs/hypothesis_tests.csv", index=False)

    # 4. Confidence intervals and simulated error rates
    ci_rows = []
    for c in metros:
        g = metro_df.loc[metro_df["city"] == c, "resolution_hours"].to_numpy(dtype=float)
        cn = len(g)
        cmean = float(np.mean(g))
        cs = float(np.std(g, ddof=1))
        t_crit = float(stats.t.ppf(0.975, df=cn - 1))
        margin = t_crit * cs / np.sqrt(cn)
        ci_rows.append((c, cn, round(cmean, 4), round(cmean - margin, 4), round(cmean + margin, 4)))

    pd.DataFrame(
        ci_rows, columns=["city", "n", "mean", "ci_low", "ci_high"]
    ).to_csv("outputs/confidence_intervals.csv", index=False)

    scenarios = [(24, 40), (28, 40), (24, 160), (28, 160)]
    err_rows = []
    for true_mean, sample_size in scenarios:
        shifted_pop = vals - mean_val + true_mean
        rng_err = np.random.default_rng(11)
        t_crit = float(stats.t.ppf(0.975, df=sample_size - 1))
        rejects = 0
        for _ in range(2000):
            s = rng_err.choice(shifted_pop, size=sample_size, replace=True)
            s_std = float(np.std(s, ddof=1))
            t_val = abs((float(np.mean(s)) - 24.0) / (s_std / np.sqrt(sample_size)))
            if t_val > t_crit:
                rejects += 1
        err_rows.append((true_mean, sample_size, round(rejects / 2000.0, 4)))

    pd.DataFrame(
        err_rows, columns=["true_mean", "sample_size", "rejection_rate"]
    ).to_csv("outputs/error_rates.csv", index=False)

    print("Part C statistics generated successfully.")
    feats = pd.read_csv("outputs/subscriber_features.csv")
    corr = feats.select_dtypes("number").corr()['churned'].drop("churned").round(4)
    corr.rename("corr_with_churned").to_csv("outputs/feature_churn_correlations.csv")

if __name__ == "__main__":
    main()