# Titanic Passenger Survival Study

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-Data%20Cleaning%20%26%20EDA-150458?logo=pandas)
![Streamlit](https://img.shields.io/badge/Streamlit-Interactive%20Dashboard-38BDF8?logo=streamlit)
![License](https://img.shields.io/badge/License-MIT-green)

An end-to-end, GitHub-ready **Data Science & Visualization project** analyzing Titanic passenger survival factors with:

- **Data Cleaning & Feature Engineering** — deduplication, Title- & Class-aware Age imputation, Fare/Cabin/Embarked handling, whitespace/casing normalization, outlier repair, and 11 engineered features
- **Exploratory Data Analysis (EDA)** — survival rates by gender, class, age group, fare band, family size, embarkation port, cabin record, and correlations
- **10 Publication-Quality Visualizations** — crisp maritime-themed PNG charts
- **Prediction Models** — Logistic Regression, Gradient Boosted Decision Stumps (GBDT), Gaussian Naive Bayes, KNN (`k=11`), ROC curves, and K-Means (`k=4`) passenger segmentation (pure NumPy + Pandas!)
- **Interactive Dashboards** — both a **Streamlit app** (`dashboard/app.py`) and a **standalone HTML dashboard** (`dashboard/titanic_dashboard.html`) with live Survival Probability Calculator

---

## Dashboard Preview

![Titanic Interactive Dashboard Overview](screenshots/02_dashboard_overview.png)

---

## Project Structure

```text
titanic-passenger-survival-study/
├── data/
│   ├── raw/
│   │   └── titanic_raw.csv                  # 1,224 raw rows (with injected dirty data)
│   ├── processed/
│   │   ├── titanic_cleaned.csv              # 1,200 clean rows x 23 columns
│   │   ├── cleaning_report.json             # Exact before/after audit metrics
│   │   └── analysis_summary.json            # Structured EDA metrics & matrices
│   └── DATASET_SOURCES.md                   # Kaggle, Stanford, OpenML & Data.gov sources
├── notebooks/
│   └── titanic_survival_study.ipynb         # Complete Jupyter notebook with outputs
├── src/
│   ├── generate_dataset.py                  # Reproducible manifest generator (seed=42)
│   ├── data_cleaning.py                     # Cleaning & feature engineering pipeline
│   ├── analysis.py                          # EDA computations & markdown report writer
│   ├── prediction_models.py                 # Logistic, GBDT, GNB, KNN, ROC & K-Means
│   ├── visualizations.py                    # Generates 10 high-res PNG charts
│   ├── build_dashboard_html.py              # Builds standalone HTML/SVG dashboard
│   ├── build_notebook.py                    # Generates notebook with live outputs
│   ├── capture_screenshots.py               # Captures dashboard & terminal screenshots
│   └── run_pipeline.py                      # One-command end-to-end runner
├── models/
│   ├── model_results.json                   # Evaluation metrics, ROC curves & clusters
│   ├── trained_weights.json                 # Weights powering live predictors
│   └── predictions_sample.csv               # Test-set predictions (240 passengers)
├── dashboard/
│   ├── app.py                               # Interactive Streamlit dashboard
│   └── titanic_dashboard.html               # Standalone HTML dashboard (GitHub Pages ready!)
├── charts/                                  # 10 maritime-themed PNG charts
├── screenshots/                             # Pipeline, audit, gallery & dashboard screenshots
├── docs/
│   ├── EDA_REPORT.md                        # Full exploratory analysis findings
│   ├── MODEL_CARD.md                        # ML methodology, metrics & limitations
│   └── GITHUB_UPLOAD_GUIDE.md               # Step-by-step GitHub & Pages guide
├── requirements.txt
├── .gitignore
├── LICENSE
└── README.md
```

---

## Key Results Summary

### 1. Data Cleaning Audit
![Data Cleaning Before vs After](screenshots/03_cleaning_before_after.png)

### 2. Exploratory Analysis Highlights
- **Overall Survival Rate:** **38.5%** (462 survived / 738 did not survive out of 1,200 passengers)
- **By Gender:** Female **76.8%** vs. Male **20.2%**
- **By Passenger Class:** 1st Class **69.5%** • 2nd Class **42.2%** • 3rd Class **22.8%**
- **By Embarkation Port:** Cherbourg **45.4%** • Southampton **37.4%** • Queenstown **31.7%**
- **Average Age / Fare:** **27.4 yrs** / **£37.16**

### 3. Prediction Models (80/20 Split • 17 Features)

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| **Boosted Stumps (GBDT)** | **0.8083** | **0.7526** | 0.7684 | **0.7604** | **0.8671** |
| **Logistic Regression** | 0.7708 | 0.7128 | 0.7053 | 0.7090 | 0.8615 |
| **KNN (`k=11`)** | 0.8042 | 0.7449 | 0.7684 | 0.7565 | 0.8521 |
| **Gaussian Naive Bayes** | 0.7542 | 0.6452 | **0.8421** | 0.7306 | 0.8406 |

See full details in [`docs/EDA_REPORT.md`](docs/EDA_REPORT.md) and [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md).

---

## Charts & Output Screenshots

![Charts Gallery](screenshots/04_charts_gallery.png)

<details>
<summary><b>View Terminal Pipeline Output Screenshot</b></summary>

![Pipeline Terminal Output](screenshots/01_pipeline_terminal_output.png)
</details>

All 10 individual charts are saved in [`charts/`](charts/):
1. `01_overall_survival.png`
2. `02_survival_by_sex.png`
3. `03_survival_by_class.png`
4. `04_survival_by_age_group.png`
5. `05_age_distribution_by_survival.png`
6. `06_fare_and_survival.png`
7. `07_sex_class_heatmap.png`
8. `08_family_and_port_survival.png`
9. `09_model_roc_and_metrics.png`
10. `10_correlation_heatmap.png`

---

## Quickstart

```bash
pip install -r requirements.txt
python src/run_pipeline.py
streamlit run dashboard/app.py
```

Or open `dashboard/titanic_dashboard.html` directly in any browser!

## Recommended Public Data Sources
- **Kaggle:** [Titanic: Machine Learning from Disaster (`train.csv`)](https://www.kaggle.com/competitions/titanic/data)
- **Stanford CS109:** [Public Titanic CSV](https://web.stanford.edu/class/archive/cs/cs109/cs109.1166/titanic.html)
- **OpenML:** [Titanic 1,309 Dataset](https://www.openml.org/d/40945)

## License
Released under the [MIT License](LICENSE).
