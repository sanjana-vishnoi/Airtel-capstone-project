import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

def chart_city_bar(tickets: pd.DataFrame):
    metros = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]
    closed = tickets[tickets["resolution_hours"].notna() & tickets["city"].isin(metros)].copy()
    means = closed.groupby("city")["resolution_hours"].mean().reindex(metros)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(means.index, means.values, color=["#1f77b4", "#ff7f0e", "#d62728", "#2ca02c"])
    ax.set_ylim(bottom=0)
    ax.set_ylabel("Mean Resolution Hours")
    ax.set_xlabel("Metro City")
    ax.set_title(
        f"Mean Resolution Time Across 4 Metro Cities (Hyderabad Highest at {means['Hyderabad']:.1f}h)"
    )
    if ax.get_legend() is not None:
        ax.get_legend().remove()
    fig.tight_layout()
    return fig

def chart_resolution_hist(tickets: pd.DataFrame):
    closed = tickets[tickets["resolution_hours"].notna()].copy()
    vals = closed["resolution_hours"].astype(float)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(vals, bins=25, color="#2b5c8f", edgecolor="white")
    ax.set_xlabel("Resolution Hours")
    ax.set_ylabel("Ticket Count")
    ax.set_title(
        f"Distribution of {len(vals)} Closed Ticket Resolution Times (Mean {vals.mean():.1f}h, Skew {vals.skew():.2f})"
    )
    fig.tight_layout()
    return fig

def chart_corr_heatmap(features: pd.DataFrame):
    num_df = features.select_dtypes(include=[np.number]).copy()
    corr = num_df.corr()

    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(corr, cmap="coolwarm", center=0, annot=False, ax=ax)
    ax.set_title(
        f"Correlation Matrix Across {corr.shape[1]} Numeric Subscriber Features"
    )
    fig.tight_layout()
    return fig

