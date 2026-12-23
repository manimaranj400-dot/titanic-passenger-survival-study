"""Exploratory Data Analysis (EDA) for Titanic Passenger Survival Study.

Outputs:
- `data/processed/analysis_summary.json`
- `docs/EDA_REPORT.md`
"""

from __future__ import annotations

import json
import os
import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLEAN_PATH = os.path.join(BASE_DIR, "data", "processed", "titanic_cleaned.csv")
SUMMARY_PATH = os.path.join(BASE_DIR, "data", "processed", "analysis_summary.json")
REPORT_MD_PATH = os.path.join(BASE_DIR, "docs", "EDA_REPORT.md")


def group_survival(df: pd.DataFrame, col: str, order: list | None = None) -> list[dict]:
    g = df.groupby(col)["Survived"].agg(["count", "sum", "mean"]).reset_index()
    g.columns = ["label", "total", "survived", "rate"]
    if order:
        g["_ord"] = g["label"].apply(lambda x: order.index(x) if x in order else 999)
        g = g.sort_values("_ord").drop(columns=["_ord"])
    return [
        {
            "label": str(r["label"]),
            "total": int(r["total"]),
            "survived": int(r["survived"]),
            "died": int(r["total"] - r["survived"]),
            "rate_pct": round(float(r["rate"] * 100), 1),
        }
        for _, r in g.iterrows()
    ]


def run_analysis(clean_path: str = CLEAN_PATH) -> dict:
    df = pd.read_csv(clean_path)

    total = int(len(df))
    survived = int(df["Survived"].sum())
    died = total - survived
    surv_rate = round(survived / total * 100, 1)

    by_sex = group_survival(df, "Sex", ["female", "male"])
    by_class = group_survival(df, "ClassLabel", ["1st Class", "2nd Class", "3rd Class"])
    by_age_group = group_survival(
        df, "AgeGroup",
        ["Child (0-11)", "Teen (12-17)", "Young Adult (18-29)", "Adult (30-54)", "Senior (55+)"],
    )
    by_embarked = group_survival(df, "EmbarkedPort", ["Cherbourg", "Queenstown", "Southampton"])
    by_family = group_survival(df, "FamilyCategory", ["Solo", "Small (2-4)", "Large (5+)"])
    by_fare_band = group_survival(
        df, "FareBand",
        ["Low (<£10)", "Medium (£10-25)", "High (£25-60)", "Luxury (£60+)"],
    )
    by_title = group_survival(df, "Title", ["Mrs", "Miss", "Master", "Rare", "Mr"])
    by_cabin = group_survival(df.assign(CabinStatus=df["HasCabin"].map({1: "Cabin Recorded", 0: "No Cabin"})), "CabinStatus", ["Cabin Recorded", "No Cabin"])

    # Sex x Pclass survival matrix (heatmap)
    classes = ["1st Class", "2nd Class", "3rd Class"]
    sexes = ["female", "male"]
    matrix_rates = []
    matrix_counts = []
    for sx in sexes:
        row_r, row_c = [], []
        for cl in classes:
            sub = df[(df["Sex"] == sx) & (df["ClassLabel"] == cl)]
            row_r.append(round(float(sub["Survived"].mean() * 100), 1) if len(sub) else 0.0)
            row_c.append(int(len(sub)))
        matrix_rates.append(row_r)
        matrix_counts.append(row_c)

    # Also build Pclass x AgeGroup heatmap
    age_order = ["Child (0-11)", "Teen (12-17)", "Young Adult (18-29)", "Adult (30-54)", "Senior (55+)"]
    pa_rates, pa_counts = [], []
    for cl in classes:
        rr, cc = [], []
        for ag in age_order:
            sub = df[(df["ClassLabel"] == cl) & (df["AgeGroup"] == ag)]
            rr.append(round(float(sub["Survived"].mean() * 100), 1) if len(sub) else 0.0)
            cc.append(int(len(sub)))
        pa_rates.append(rr)
        pa_counts.append(cc)

    # Age & Fare stats
    age_stats = {
        "mean": round(float(df["Age"].mean()), 1),
        "median": round(float(df["Age"].median()), 1),
        "min": round(float(df["Age"].min()), 1),
        "max": round(float(df["Age"].max()), 1),
        "survived_mean": round(float(df.loc[df["Survived"] == 1, "Age"].mean()), 1),
        "died_mean": round(float(df.loc[df["Survived"] == 0, "Age"].mean()), 1),
    }
    fare_stats = {
        "mean": round(float(df["Fare"].mean()), 2),
        "median": round(float(df["Fare"].median()), 2),
        "max": round(float(df["Fare"].max()), 2),
        "survived_mean": round(float(df.loc[df["Survived"] == 1, "Fare"].mean()), 2),
        "died_mean": round(float(df.loc[df["Survived"] == 0, "Fare"].mean()), 2),
    }

    # Correlation matrix
    corr_df = df.assign(IsFemale=(df["Sex"] == "female").astype(int))[
        ["Survived", "IsFemale", "Pclass", "Age", "SibSp", "Parch", "FamilySize", "Fare", "HasCabin"]
    ]
    cm = corr_df.corr().round(3)

    summary = {
        "total_passengers": total,
        "survived_count": survived,
        "died_count": died,
        "survival_rate_pct": surv_rate,
        "female_pct": round(float((df["Sex"] == "female").mean() * 100), 1),
        "male_pct": round(float((df["Sex"] == "male").mean() * 100), 1),
        "by_sex": by_sex,
        "by_class": by_class,
        "by_age_group": by_age_group,
        "by_embarked": by_embarked,
        "by_family": by_family,
        "by_fare_band": by_fare_band,
        "by_title": by_title,
        "by_cabin": by_cabin,
        "sex_class_heatmap": {
            "sexes": ["Female", "Male"],
            "classes": classes,
            "rates": matrix_rates,
            "counts": matrix_counts,
        },
        "class_age_heatmap": {
            "classes": classes,
            "age_groups": ["Child", "Teen", "Young Adult", "Adult", "Senior"],
            "rates": pa_rates,
            "counts": pa_counts,
        },
        "age_stats": age_stats,
        "fare_stats": fare_stats,
        "corr_matrix": {
            "columns": list(cm.columns),
            "values": [[float(v) for v in row] for row in cm.values],
        },
    }

    os.makedirs(os.path.dirname(SUMMARY_PATH), exist_ok=True)
    with open(SUMMARY_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    write_markdown_report(summary)
    return summary


def write_markdown_report(s: dict) -> None:
    os.makedirs(os.path.dirname(REPORT_MD_PATH), exist_ok=True)
    lines = [
        "# Titanic Passenger Survival Study — EDA Report",
        "",
        "## 1. Executive Summary",
        f"- **Total Cleaned Passengers:** {s['total_passengers']:,}",
        f"- **Survived vs. Did Not Survive:** {s['survived_count']:,} Survived (**{s['survival_rate_pct']}%**) vs. {s['died_count']:,} Did Not Survive (**{100 - s['survival_rate_pct']:.1f}%**)",
        f"- **Gender Breakdown:** {s['female_pct']}% Female • {s['male_pct']}% Male",
        f"- **Average Age:** **{s['age_stats']['mean']} yrs** (median **{s['age_stats']['median']}**; survivors avg **{s['age_stats']['survived_mean']}**, non-survivors **{s['age_stats']['died_mean']}**)",
        f"- **Average Fare:** **£{s['fare_stats']['mean']}** (survivors avg **£{s['fare_stats']['survived_mean']}** vs. non-survivors **£{s['fare_stats']['died_mean']}**)",
        "",
        "## 2. Survival by Gender",
        "| Gender | Total | Survived | Died | Survival Rate |",
        "|---|---:|---:|---:|---:|",
    ]
    for r in s["by_sex"]:
        lines.append(f"| {r['label'].title()} | {r['total']:,} | {r['survived']:,} | {r['died']:,} | **{r['rate_pct']}%** |")

    lines += [
        "",
        "## 3. Survival by Passenger Class",
        "| Class | Total | Survived | Died | Survival Rate |",
        "|---|---:|---:|---:|---:|",
    ]
    for r in s["by_class"]:
        lines.append(f"| {r['label']} | {r['total']:,} | {r['survived']:,} | {r['died']:,} | **{r['rate_pct']}%** |")

    lines += [
        "",
        "## 4. Survival by Age Group",
        "| Age Group | Total | Survived | Survival Rate |",
        "|---|---:|---:|---:|",
    ]
    for r in s["by_age_group"]:
        lines.append(f"| {r['label']} | {r['total']:,} | {r['survived']:,} | **{r['rate_pct']}%** |")

    lines += [
        "",
        "## 5. Survival by Embarkation Port",
        "| Port | Total | Survived | Survival Rate |",
        "|---|---:|---:|---:|",
    ]
    for r in s["by_embarked"]:
        lines.append(f"| {r['label']} | {r['total']:,} | {r['survived']:,} | **{r['rate_pct']}%** |")

    lines += [
        "",
        "## 6. Survival by Family Size",
        "| Family Category | Total | Survived | Survival Rate |",
        "|---|---:|---:|---:|",
    ]
    for r in s["by_family"]:
        lines.append(f"| {r['label']} | {r['total']:,} | {r['survived']:,} | **{r['rate_pct']}%** |")

    lines += [
        "",
        "## 7. Key Takeaways",
        "1. **Gender was the strongest predictor:** women survived at a dramatically higher rate than men across every ticket class.",
        "2. **Socioeconomic status mattered:** 1st Class passengers and those with higher fares or recorded cabins had much higher survival rates.",
        "3. **\"Women and children first\":** Children (0–11) achieved far higher survival odds than adults and seniors.",
        "4. **Optimal family size:** Small families (2–4) fared noticeably better than solo travelers and large families (5+).",
        "5. **Embarkation port effect:** Passengers embarking at Cherbourg had a higher survival rate, largely driven by a higher share of 1st Class travelers.",
        "",
    ]
    with open(REPORT_MD_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main() -> None:
    s = run_analysis()
    print("=== EXPLORATORY DATA ANALYSIS SUMMARY ===")
    print(f"Total passengers : {s['total_passengers']:,} ({s['survived_count']:,} survived, {s['survival_rate_pct']}%)")
    print(f"By sex           : " + " | ".join(f"{r['label']}={r['rate_pct']}%" for r in s["by_sex"]))
    print(f"By class         : " + " | ".join(f"{r['label']}={r['rate_pct']}%" for r in s["by_class"]))
    print(f"By embarked      : " + " | ".join(f"{r['label']}={r['rate_pct']}%" for r in s["by_embarked"]))
    print(f"Avg Age / Fare   : {s['age_stats']['mean']} yrs / £{s['fare_stats']['mean']}")
    print(f"Saved report to  : {REPORT_MD_PATH}")


if __name__ == "__main__":
    main()
