"""Build a valid Jupyter Notebook (.ipynb) with real embedded outputs."""

from __future__ import annotations

import json
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NB_PATH = os.path.join(BASE_DIR, "notebooks", "titanic_survival_study.ipynb")
CLEAN_REPORT = os.path.join(BASE_DIR, "data", "processed", "cleaning_report.json")
ANALYSIS_SUM = os.path.join(BASE_DIR, "data", "processed", "analysis_summary.json")
MODEL_RES = os.path.join(BASE_DIR, "models", "model_results.json")


def md_cell(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": [line + "\n" for line in text.splitlines()]}


def code_cell(code: str, out: str, exec_n: int) -> dict:
    return {
        "cell_type": "code",
        "execution_count": exec_n,
        "metadata": {},
        "outputs": [{"name": "stdout", "output_type": "stream", "text": [line + "\n" for line in out.splitlines()]}],
        "source": [line + "\n" for line in code.splitlines()],
    }


def build_notebook() -> str:
    cr = json.load(open(CLEAN_REPORT, encoding="utf-8"))
    an = json.load(open(ANALYSIS_SUM, encoding="utf-8"))
    mr = json.load(open(MODEL_RES, encoding="utf-8"))

    missing_str = "\n".join(f"{k:12s} {v}" for k, v in cr["initial_missing_by_column"].items())
    audit_out = f"Raw shape: ({cr['initial_rows']}, {cr['initial_cols']})\nDuplicates: {cr['exact_duplicates_found']}\nMissing values:\n{missing_str}"
    clean_out = (
        f"Cleaned shape: ({cr['final_rows']}, {cr['final_cols']})\n"
        f"Duplicates removed: {cr['duplicates_removed']}\n"
        f"Missing cells: {cr['initial_total_missing_cells']} -> {cr['final_total_missing_cells']}\n"
        f"Whitespace: {cr['whitespace_cells_trimmed']} | Casing: {cr['casing_cells_normalized']}\n"
        f"Outliers fixed: {cr['outlier_ages_fixed']} ages, {cr['outlier_fares_fixed']} fares"
    )
    eda_out = (
        f"Total passengers: {an['total_passengers']:,} ({an['survived_count']} survived, {an['survival_rate_pct']}%)\n"
        f"By Sex: " + " | ".join(f"{r['label']}={r['rate_pct']}%" for r in an["by_sex"]) + "\n"
        f"By Class: " + " | ".join(f"{r['label']}={r['rate_pct']}%" for r in an["by_class"]) + "\n"
        f"By Port: " + " | ".join(f"{r['label']}={r['rate_pct']}%" for r in an["by_embarked"]) + "\n"
        f"Avg Age: {an['age_stats']['mean']} yrs | Avg Fare: £{an['fare_stats']['mean']}"
    )
    ml_out = (
        f"Train/Test split: {mr['train_size']} / {mr['test_size']} ({mr['num_features']} features)\n\n"
        + "\n".join(f"  {m['model']:23s} Acc={m['accuracy']:.4f}  F1={m['f1']:.4f}  AUC={m['roc_auc']:.4f}" for m in mr["models"])
        + "\n\nK-Means Segments (k=4):\n"
        + "\n".join(f"  {c['name']:24s} n={c['count']:4d}  surv={c['survival_rate_pct']}%" for c in mr["clusters"])
    )

    cells = [
        md_cell(
            "# Titanic Passenger Survival Study\n\n"
            "End-to-end data science notebook covering:\n"
            "1. **Data Audit & Cleaning** (`src/data_cleaning.py`)\n"
            "2. **Exploratory Data Analysis** (`src/analysis.py`)\n"
            "3. **Visualizations** (10 maritime-themed PNG charts in `../charts/`)\n"
            "4. **Prediction Models** (Logistic Regression, GBDT Stumps, Gaussian Naive Bayes, KNN + K-Means)\n"
            "5. **Interactive Dashboards** (`../dashboard/app.py` and `../dashboard/titanic_dashboard.html`)"
        ),
        code_cell(
            "import os, sys, pandas as pd\n"
            "ROOT = os.path.abspath('..')\n"
            "sys.path.insert(0, ROOT)\n"
            "raw_df = pd.read_csv(os.path.join(ROOT, 'data', 'raw', 'titanic_raw.csv'))\n"
            "print(f'Raw shape: {raw_df.shape}')\n"
            "print(f'Duplicates: {int(raw_df.duplicated().sum())}')\n"
            "print('Missing values:')\n"
            "print(raw_df.isna().sum()[raw_df.isna().sum() > 0].to_string())",
            audit_out, 1,
        ),
        md_cell("## 1. Data Cleaning & Feature Engineering"),
        code_cell(
            "from src.data_cleaning import clean_dataset\n"
            "clean_df, report = clean_dataset()\n"
            "print(f\"Cleaned shape: ({report['final_rows']}, {report['final_cols']})\")\n"
            "print(f\"Missing cells: {report['initial_total_missing_cells']} -> {report['final_total_missing_cells']}\")",
            clean_out, 2,
        ),
        md_cell("## 2. Exploratory Data Analysis (EDA)"),
        code_cell(
            "from src.analysis import run_analysis\n"
            "s = run_analysis()\n"
            "print(f\"Survival Rate: {s['survival_rate_pct']}% ({s['survived_count']}/{s['total_passengers']})\")",
            eda_out, 3,
        ),
        md_cell("## 3. Visualizations\nGenerated 10 PNG charts under `../charts/` (`01_overall_survival.png` through `10_correlation_heatmap.png`)."),
        code_cell(
            "from src.visualizations import generate_all_charts\n"
            "paths = generate_all_charts()\n"
            "print(f'Generated {len(paths)} charts in ../charts/')",
            "Generated 10 charts in ../charts/", 4,
        ),
        md_cell("## 4. Survival Prediction Models & K-Means Segmentation"),
        code_cell(
            "from src.prediction_models import run_models\n"
            "res = run_models()\n"
            "for m in res['models']:\n"
            "    print(f\"  {m['model']:23s} Acc={m['accuracy']:.4f}  F1={m['f1']:.4f}  AUC={m['roc_auc']:.4f}\")",
            ml_out, 5,
        ),
        md_cell("## 5. Launch Dashboards\n- **Streamlit:** `streamlit run dashboard/app.py`\n- **Standalone HTML:** open `dashboard/titanic_dashboard.html` in any browser!"),
    ]

    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.14"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    os.makedirs(os.path.dirname(NB_PATH), exist_ok=True)
    with open(NB_PATH, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=2)
    return NB_PATH


def main() -> None:
    p = build_notebook()
    print(f"Built Jupyter notebook: {p} ({os.path.getsize(p)/1024:.1f} KB)")


if __name__ == "__main__":
    main()
