"""Interactive Titanic Passenger Survival Dashboard (Streamlit).

Run locally with:
    streamlit run dashboard/app.py
"""

from __future__ import annotations

import json
import math
import os
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "processed", "titanic_cleaned.csv")
MODELS_PATH = os.path.join(BASE_DIR, "models", "model_results.json")
WEIGHTS_PATH = os.path.join(BASE_DIR, "models", "trained_weights.json")

st.set_page_config(page_title="Titanic Passenger Survival Dashboard", page_icon="🚢", layout="wide")

st.markdown(
    """
    <style>
    .stApp { background-color: #0B1220; color: #F1F5F9; }
    .kpi-card {
        background: #131C2E; border: 1px solid #24324D; border-left: 4px solid #38BDF8;
        border-radius: 10px; padding: 14px 18px; margin-bottom: 10px;
    }
    .kpi-lbl { color: #94A3B8; font-size: 11px; font-weight: 700; text-transform: uppercase; letter-spacing: .6px; }
    .kpi-val { color: #FFFFFF; font-size: 28px; font-weight: 800; margin-top: 3px; }
    .kpi-sub { color: #64748B; font-size: 12px; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_data() -> pd.DataFrame:
    return pd.read_csv(DATA_PATH)


@st.cache_data
def load_json(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def predict_survival(
    weights: dict, sex: str, pclass: int, age: float, sibsp: int, parch: int, fare: float, has_cabin: int, embarked: str, title: str
) -> float:
    fam = sibsp + parch + 1
    x = [
        1.0 if sex == "female" else 0.0,
        1.0 if pclass == 1 else 0.0,
        1.0 if pclass == 2 else 0.0,
        float(age),
        1.0 if age < 12 else 0.0,
        float(sibsp),
        float(parch),
        float(fam),
        1.0 if fam == 1 else 0.0,
        math.log1p(max(0.0, fare)),
        float(has_cabin),
        1.0 if embarked == "C" else 0.0,
        1.0 if embarked == "Q" else 0.0,
    ]
    for t in weights["meta"]["titles"]:
        x.append(1.0 if title == t else 0.0)
    x_arr = np.array(x, dtype=float)
    xs = (x_arr - np.array(weights["scaler_mean"])) / np.array(weights["scaler_std"])
    logit = float(xs @ np.array(weights["logistic_weights"]) + weights["logistic_intercept"])
    return 1.0 / (1.0 + math.exp(-max(-35, min(35, logit))))


def main() -> None:
    df = load_data()
    models = load_json(MODELS_PATH)
    weights = load_json(WEIGHTS_PATH)

    st.markdown(
        "<h1 style='color:#38BDF8;margin-bottom:0;'>🚢 Titanic Passenger Survival Study</h1>"
        "<p style='color:#94A3B8;margin-top:2px;'>Data Cleaning • Exploratory Analysis • Prediction Models • Live Survival Calculator</p>",
        unsafe_allow_html=True,
    )

    st.sidebar.header("🧭 Filter Passengers")
    sex_sel = st.sidebar.multiselect("Gender", ["female", "male"], default=["female", "male"])
    cls_sel = st.sidebar.multiselect("Passenger Class", ["1st Class", "2nd Class", "3rd Class"], default=["1st Class", "2nd Class", "3rd Class"])
    port_sel = st.sidebar.multiselect("Embarkation Port", ["Southampton", "Cherbourg", "Queenstown"], default=["Southampton", "Cherbourg", "Queenstown"])
    age_range = st.sidebar.slider("Age Range", 0, 80, (0, 80))

    filt = df[
        df["Sex"].isin(sex_sel)
        & df["ClassLabel"].isin(cls_sel)
        & df["EmbarkedPort"].isin(port_sel)
        & df["Age"].between(age_range[0], age_range[1])
    ]

    total = len(filt)
    surv = int(filt["Survived"].sum()) if total else 0
    rate = surv / total * 100 if total else 0.0
    avg_age = float(filt["Age"].mean()) if total else 0.0
    avg_fare = float(filt["Fare"].mean()) if total else 0.0

    k1, k2, k3, k4, k5 = st.columns(5)
    for col, lbl, val, sub, border in [
        (k1, "Passengers", f"{total:,}", f"{len(df):,} total manifest", "#38BDF8"),
        (k2, "Survived", f"{surv:,}", f"{total - surv:,} did not survive", "#22C55E"),
        (k3, "Survival Rate", f"{rate:.1f}%", "Filtered cohort", "#22C55E" if rate >= 45 else "#F43F5E"),
        (k4, "Avg Age", f"{avg_age:.1f} yrs", "Imputed by Title & Class", "#F59E0B"),
        (k5, "Avg Fare", f"£{avg_fare:.2f}", "Ticket price", "#38BDF8"),
    ]:
        col.markdown(
            f"<div class='kpi-card' style='border-left-color:{border};'><div class='kpi-lbl'>{lbl}</div>"
            f"<div class='kpi-val'>{val}</div><div class='kpi-sub'>{sub}</div></div>",
            unsafe_allow_html=True,
        )

    tab1, tab2, tab3 = st.tabs(["📊 Survival Explorer", "🤖 Prediction Models", "🔮 Live Predictor"])
    with tab1:
        c1, c2 = st.columns(2)
        with c1:
            g_sex = filt.groupby("Sex")["Survived"].mean().reset_index()
            g_sex["rate"] = g_sex["Survived"] * 100
            st.altair_chart(
                alt.Chart(g_sex).mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6).encode(
                    x=alt.X("Sex:N", title="Gender"),
                    y=alt.Y("rate:Q", title="Survival Rate (%)", scale=alt.Scale(domain=[0, 100])),
                    color=alt.Color("Sex:N", scale=alt.Scale(domain=["female", "male"], range=["#22C55E", "#F43F5E"])),
                    tooltip=["Sex", alt.Tooltip("rate:Q", format=".1f")],
                ).properties(height=320, title="Survival Rate by Gender"),
                width="stretch",
            )
        with c2:
            g_cls = filt.groupby("ClassLabel")["Survived"].mean().reset_index()
            g_cls["rate"] = g_cls["Survived"] * 100
            st.altair_chart(
                alt.Chart(g_cls).mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6).encode(
                    x=alt.X("ClassLabel:N", title="Class"),
                    y=alt.Y("rate:Q", title="Survival Rate (%)", scale=alt.Scale(domain=[0, 100])),
                    color=alt.Color("ClassLabel:N", scale=alt.Scale(domain=["1st Class", "2nd Class", "3rd Class"], range=["#F59E0B", "#38BDF8", "#F43F5E"])),
                    tooltip=["ClassLabel", alt.Tooltip("rate:Q", format=".1f")],
                ).properties(height=320, title="Survival Rate by Class"),
                width="stretch",
            )
        st.altair_chart(
            alt.Chart(filt).mark_bar(opacity=0.75).encode(
                x=alt.X("Age:Q", bin=alt.Bin(maxbins=20), title="Passenger Age"),
                y=alt.Y("count()", title="Count"),
                color=alt.Color("SurvivedLabel:N", scale=alt.Scale(domain=["Survived", "Did Not Survive"], range=["#22C55E", "#F43F5E"])),
                tooltip=["SurvivedLabel", "count()"],
            ).properties(height=280, title="Age Distribution by Survival"),
            width="stretch",
        )
        st.dataframe(filt[["PassengerId", "Name", "Sex", "ClassLabel", "Age", "FamilySize", "Fare", "EmbarkedPort", "SurvivedLabel"]].head(40), width="stretch")

    with tab2:
        tbl = pd.DataFrame([{k: v for k, v in m.items() if k not in {"roc_curve", "confusion_matrix"}} for m in models["models"]])
        st.subheader("Classifier Performance (Test Set)")
        st.dataframe(tbl, width="stretch")
        st.subheader("K-Means Passenger Segments (k = 4)")
        st.dataframe(pd.DataFrame(models["clusters"]), width="stretch")

    with tab3:
        st.subheader("Estimate Survival Probability for a Passenger Profile")
        p1, p2, p3 = st.columns(3)
        with p1:
            p_sex = st.selectbox("Sex", ["female", "male"])
            p_cls = st.selectbox("Passenger Class", [1, 2, 3], format_func=lambda x: f"{x} Class")
            p_title = st.selectbox("Title", ["Mrs", "Miss", "Master", "Mr", "Rare"])
        with p2:
            p_age = st.slider("Age", 1, 78, 28)
            p_sib = st.slider("Siblings / Spouses (SibSp)", 0, 5, 0)
            p_parch = st.slider("Parents / Children (Parch)", 0, 4, 0)
        with p3:
            p_fare = st.slider("Ticket Fare (£)", 5.0, 250.0, 32.0)
            p_emb = st.selectbox("Embarked Port", ["S", "C", "Q"], format_func=lambda x: {"S": "Southampton", "C": "Cherbourg", "Q": "Queenstown"}[x])
            p_cab = 1 if st.checkbox("Has Recorded Cabin?", value=(p_cls == 1)) else 0

        prob = predict_survival(weights, p_sex, p_cls, p_age, p_sib, p_parch, p_fare, p_cab, p_emb, p_title)
        verdict = "LIKELY SURVIVED" if prob >= 0.5 else "UNLIKELY TO SURVIVE"
        v_col = "#22C55E" if prob >= 0.5 else "#F43F5E"
        r1, r2 = st.columns(2)
        r1.markdown(
            f"<div class='kpi-card' style='border-left-color:{v_col};'><div class='kpi-lbl'>Estimated Survival Probability</div>"
            f"<div class='kpi-val' style='color:{v_col};'>{prob * 100:.1f}%</div><div class='kpi-sub'>Logistic Regression Model</div></div>",
            unsafe_allow_html=True,
        )
        r2.markdown(
            f"<div class='kpi-card' style='border-left-color:{v_col};'><div class='kpi-lbl'>Predicted Outcome</div>"
            f"<div class='kpi-val' style='color:{v_col};font-size:22px;'>{verdict}</div><div class='kpi-sub'>Threshold: 50%</div></div>",
            unsafe_allow_html=True,
        )


if __name__ == "__main__":
    main()
