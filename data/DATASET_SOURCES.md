# Dataset Sources & Schema Guide

## 1. Included Dataset (Ready to Run Out of the Box)
This repository ships with a **synthetic sample dataset** modeled directly on the classic public **Kaggle Titanic (`train.csv`)** passenger manifest, preserving realistic historical survival patterns by sex, passenger class, age, family size, fare, and embarkation port.

| File | Rows | Columns | Purpose |
|---|---:|---:|---|
| `data/raw/titanic_raw.csv` | 1,224 | 12 | Raw dataset with intentional missing values, duplicates, casing/whitespace issues, and outliers |
| `data/processed/titanic_cleaned.csv` | 1,200 | 23 | Cleaned, deduplicated, imputed, and feature-engineered dataset ready for EDA and ML |

> **Why synthetic for GitHub?** It runs 100% offline, reproduces deterministically (`seed=42`), avoids external redistribution questions, and includes realistic dirty-data test cases for the cleaning pipeline.

---

## 2. Recommended Public Sources (Drop-in Replacements)

Replace `data/raw/titanic_raw.csv` with any of these public datasets and re-run `python src/run_pipeline.py`:

1. **Kaggle — Titanic: Machine Learning from Disaster**
   - URL: https://www.kaggle.com/competitions/titanic/data
   - File: `train.csv` (891 passengers, 12 columns)
2. **Stanford CS109 Public CSV**
   - URL: https://web.stanford.edu/class/archive/cs/cs109/cs109.1166/titanic.html
3. **OpenML / Public Archive (Titanic 1,309 passengers)**
   - URL: https://www.openml.org/d/40945
4. **Data.gov / Maritime & Historical Open Data**
   - URL: https://catalog.data.gov

---

## 3. Column Dictionary (`titanic_cleaned.csv`)

| Column | Type | Description |
|---|---|---|
| `PassengerId` | int | Unique passenger ID |
| `Survived` | int | Survival outcome (`1` = Survived, `0` = Did not survive) |
| `Pclass` | int | Ticket class (`1` = First, `2` = Second, `3` = Third) |
| `Name` | string | Passenger full name with title |
| `Sex` | string | Standardized `female` or `male` |
| `Age` | float | Passenger age in years (imputed by Title + Pclass median) |
| `SibSp` | int | Siblings / spouses aboard |
| `Parch` | int | Parents / children aboard |
| `Ticket` | string | Ticket reference number |
| `Fare` | float | Ticket fare (£, capped & imputed) |
| `Cabin` | string | Cabin code (`Unknown` if unrecorded) |
| `Embarked` | string | Port code (`S`, `C`, `Q`) |
| `EmbarkedPort` | string | Full port name (`Southampton`, `Cherbourg`, `Queenstown`) |
| `Deck` | string | First letter of Cabin (`A`–`G`, or `U` for Unknown) |
| `HasCabin` | int | Binary indicator (`1` if cabin recorded, else `0`) |
| `Title` | string | Extracted honorific (`Mr`, `Mrs`, `Miss`, `Master`, `Rare`) |
| `FamilySize` | int | `SibSp + Parch + 1` |
| `IsAlone` | int | `1` if travelling alone (`FamilySize == 1`), else `0` |
| `AgeGroup` | string | Bucket (`Child`, `Teen`, `Young Adult`, `Adult`, `Senior`) |
| `FareBand` | string | Fare tier (`Low`, `Medium`, `High`, `Luxury`) |
| `SurvivedLabel` | string | Human-readable label (`Survived` / `Did Not Survive`) |
| `ClassLabel` | string | `1st Class`, `2nd Class`, or `3rd Class` |
| `FamilyCategory` | string | `Solo`, `Small (2–4)`, or `Large (5+)` |
