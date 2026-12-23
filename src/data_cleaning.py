"""Data Cleaning & Feature Engineering Pipeline for Titanic Dataset.

Works seamlessly with both the bundled sample CSV and the official Kaggle
Titanic `train.csv` dataset.

Steps:
1. Load raw CSV and record initial data quality audit.
2. Remove exact duplicates (and duplicate PassengerIds if present).
3. Trim whitespace and normalize casing across `Name`, `Sex`, `Embarked`, `Ticket`, `Cabin`.
4. Fix invalid/outlier `Age` (< 0 or > 100) and `Fare` (< 0 or > 550) values.
5. Extract passenger `Title` (`Mr`, `Mrs`, `Miss`, `Master`, `Rare`).
6. Impute missing `Age` using group median by (`Title`, `Pclass`), `Fare` by `Pclass` median,
   `Embarked` by mode, and `Cabin` -> `Unknown` + `Deck` + `HasCabin`.
7. Engineer analysis & ML features (`FamilySize`, `IsAlone`, `FamilyCategory`,
   `AgeGroup`, `FareBand`, `EmbarkedPort`, `ClassLabel`, `SurvivedLabel`).
8. Save cleaned CSV and JSON audit report.
"""

from __future__ import annotations

import json
import os
import re
import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_PATH = os.path.join(BASE_DIR, "data", "raw", "titanic_raw.csv")
CLEAN_PATH = os.path.join(BASE_DIR, "data", "processed", "titanic_cleaned.csv")
REPORT_PATH = os.path.join(BASE_DIR, "data", "processed", "cleaning_report.json")

PORT_MAP = {"S": "Southampton", "C": "Cherbourg", "Q": "Queenstown"}
CLASS_MAP = {1: "1st Class", 2: "2nd Class", 3: "3rd Class"}


def extract_title(name: str) -> str:
    m = re.search(r",\s*([A-Za-z]+)\.", str(name))
    if not m:
        return "Rare"
    raw = m.group(1).strip()
    if raw in {"Mlle", "Ms"}:
        return "Miss"
    if raw == "Mme":
        return "Mrs"
    if raw in {"Mr", "Mrs", "Miss", "Master"}:
        return raw
    return "Rare"


def age_group(age: float) -> str:
    if age < 12:
        return "Child (0-11)"
    if age < 18:
        return "Teen (12-17)"
    if age < 30:
        return "Young Adult (18-29)"
    if age < 55:
        return "Adult (30-54)"
    return "Senior (55+)"


def fare_band(fare: float) -> str:
    if fare < 10:
        return "Low (<£10)"
    if fare < 25:
        return "Medium (£10-25)"
    if fare < 60:
        return "High (£25-60)"
    return "Luxury (£60+)"


def family_category(fam: int) -> str:
    if fam == 1:
        return "Solo"
    if fam <= 4:
        return "Small (2-4)"
    return "Large (5+)"


def clean_dataset(raw_path: str = RAW_PATH, clean_path: str = CLEAN_PATH, report_path: str = REPORT_PATH) -> tuple[pd.DataFrame, dict]:
    df = pd.read_csv(raw_path, encoding="utf-8")

    initial_rows, initial_cols = df.shape
    initial_nulls = {c: int(v) for c, v in df.isna().sum().items() if v > 0}
    initial_total_nulls = int(df.isna().sum().sum())
    exact_duplicates = int(df.duplicated().sum())

    # Step 1: Drop exact & PassengerId duplicates
    df = df.drop_duplicates().copy()
    if "PassengerId" in df.columns:
        df = df.drop_duplicates(subset=["PassengerId"], keep="first").copy()
    duplicates_removed = initial_rows - len(df)

    # Step 2: Trim whitespace & normalize text casing
    whitespace_fixed = 0
    for col in ["Name", "Sex", "Ticket", "Cabin", "Embarked"]:
        if col in df.columns:
            mask = df[col].notna()
            orig = df.loc[mask, col].astype(str)
            cleaned = orig.str.strip().str.replace(r"\s+", " ", regex=True)
            whitespace_fixed += int((orig != cleaned).sum())
            df.loc[mask, col] = cleaned

    casing_fixed = 0
    before_sex = df["Sex"].astype(str)
    df["Sex"] = df["Sex"].astype(str).str.lower()
    casing_fixed += int((before_sex != df["Sex"]).sum())

    emb_mask = df["Embarked"].notna()
    before_emb = df.loc[emb_mask, "Embarked"].astype(str)
    df.loc[emb_mask, "Embarked"] = before_emb.str.upper()
    casing_fixed += int((before_emb != df.loc[emb_mask, "Embarked"]).sum())

    # Step 3: Repair outlier Age & Fare values
    df["Age"] = pd.to_numeric(df["Age"], errors="coerce")
    bad_age_mask = df["Age"].notna() & ((df["Age"] < 0) | (df["Age"] > 100))
    outlier_ages_fixed = int(bad_age_mask.sum())
    df.loc[bad_age_mask, "Age"] = np.nan

    df["Fare"] = pd.to_numeric(df["Fare"], errors="coerce")
    bad_fare_mask = df["Fare"].notna() & ((df["Fare"] < 0) | (df["Fare"] > 550))
    outlier_fares_fixed = int(bad_fare_mask.sum())
    df.loc[bad_fare_mask, "Fare"] = np.nan

    # Step 4: Extract Title before Age imputation
    df["Title"] = df["Name"].apply(extract_title)

    # Step 5: Domain-aware Missing Value Imputation
    # Age -> median by (Title, Pclass), fallback to Pclass median, then global median
    global_age_med = float(df["Age"].median())
    group_age_med = df.groupby(["Title", "Pclass"])["Age"].transform("median")
    pclass_age_med = df.groupby("Pclass")["Age"].transform("median")
    df["Age"] = df["Age"].fillna(group_age_med).fillna(pclass_age_med).fillna(global_age_med).round(1)

    # Fare -> median by Pclass
    global_fare_med = float(df["Fare"].median())
    pclass_fare_med = df.groupby("Pclass")["Fare"].transform("median")
    df["Fare"] = df["Fare"].fillna(pclass_fare_med).fillna(global_fare_med).round(2)

    # Embarked -> mode
    mode_emb = df["Embarked"].mode().iloc[0]
    df["Embarked"] = df["Embarked"].fillna(mode_emb)

    # Cabin -> Deck & HasCabin indicator
    df["HasCabin"] = df["Cabin"].notna().astype(int)
    df["Cabin"] = df["Cabin"].fillna("Unknown")
    df["Deck"] = df["Cabin"].apply(lambda x: "U" if x == "Unknown" else str(x)[0].upper())

    # Step 6: Engineer additional features
    df["FamilySize"] = (df["SibSp"].astype(int) + df["Parch"].astype(int) + 1).astype(int)
    df["IsAlone"] = (df["FamilySize"] == 1).astype(int)
    df["FamilyCategory"] = df["FamilySize"].apply(family_category)
    df["AgeGroup"] = df["Age"].apply(age_group)
    df["FareBand"] = df["Fare"].apply(fare_band)
    df["EmbarkedPort"] = df["Embarked"].map(PORT_MAP).fillna("Southampton")
    df["ClassLabel"] = df["Pclass"].map(CLASS_MAP)
    df["SurvivedLabel"] = df["Survived"].map({1: "Survived", 0: "Did Not Survive"})

    # Sort cleanly by PassengerId
    df = df.sort_values("PassengerId").reset_index(drop=True)

    final_rows, final_cols = df.shape
    final_total_nulls = int(df.isna().sum().sum())

    os.makedirs(os.path.dirname(clean_path), exist_ok=True)
    df.to_csv(clean_path, index=False, encoding="utf-8")

    report = {
        "raw_file": os.path.basename(raw_path),
        "cleaned_file": os.path.basename(clean_path),
        "initial_rows": int(initial_rows),
        "initial_cols": int(initial_cols),
        "final_rows": int(final_rows),
        "final_cols": int(final_cols),
        "exact_duplicates_found": exact_duplicates,
        "duplicates_removed": int(duplicates_removed),
        "initial_missing_by_column": initial_nulls,
        "initial_total_missing_cells": initial_total_nulls,
        "final_total_missing_cells": final_total_nulls,
        "whitespace_cells_trimmed": whitespace_fixed,
        "casing_cells_normalized": casing_fixed,
        "outlier_ages_fixed": outlier_ages_fixed,
        "outlier_fares_fixed": outlier_fares_fixed,
        "engineered_columns": [
            "Title", "HasCabin", "Deck", "FamilySize", "IsAlone",
            "FamilyCategory", "AgeGroup", "FareBand",
            "EmbarkedPort", "ClassLabel", "SurvivedLabel",
        ],
    }

    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    return df, report


def main() -> None:
    _, r = clean_dataset()
    print("=== DATA CLEANING SUMMARY ===")
    print(f"Input shape          : {r['initial_rows']} rows x {r['initial_cols']} cols")
    print(f"Output shape         : {r['final_rows']} rows x {r['final_cols']} cols")
    print(f"Duplicates removed   : {r['duplicates_removed']}")
    print(f"Missing cells fixed  : {r['initial_total_missing_cells']} -> {r['final_total_missing_cells']}")
    print(f"Whitespace trimmed   : {r['whitespace_cells_trimmed']} cells")
    print(f"Casing normalized    : {r['casing_cells_normalized']} cells")
    print(f"Outliers repaired    : {r['outlier_ages_fixed']} ages, {r['outlier_fares_fixed']} fares")
    print(f"New engineered cols  : {len(r['engineered_columns'])}")
    print(f"Saved cleaned CSV to : {CLEAN_PATH}")


if __name__ == "__main__":
    main()
