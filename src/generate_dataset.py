"""Generate a realistic Titanic Passenger Survival raw dataset (CSV).

Mirrors the classic public Kaggle Titanic (`train.csv`, 891 passengers) schema:
`PassengerId, Survived, Pclass, Name, Sex, Age, SibSp, Parch, Ticket, Fare, Cabin, Embarked`

Realistic historical distributions are preserved:
- Overall survival rate ~38%
- Strong gender effect (females ~74%, males ~19%)
- Strong class effect (1st ~63%, 2nd ~47%, 3rd ~24%)
- Age effect ("women and children first")
- Port of embarkation & family size effects

Intentional data quality issues (missing Age, Cabin, Embarked, Fare, duplicates,
extra whitespace, inconsistent Sex/Embarked casing, and a few outlier Fares/Ages)
are injected so `src/data_cleaning.py` demonstrates thorough cleaning.
"""

from __future__ import annotations

import os
import random
import numpy as np
import pandas as pd

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_PATH = os.path.join(BASE_DIR, "data", "raw", "titanic_raw.csv")

SURNAMES = [
    "Braund", "Cumings", "Heikkinen", "Futrelle", "Allen", "Moran", "McCarthy",
    "Palsson", "Johnson", "Nasser", "Sandstrom", "Bonnell", "Saundercock", "Andersson",
    "Vestrom", "Hewlett", "Rice", "Williams", "Vander Planke", "Masselmani", "Fynney",
    "Beesley", "McGowan", "Sloper", "Asplund", "Emir", "Fortune", "O'Dwyer", "Todoroff",
    "Uruchurtu", "Spencer", "Glynn", "Wheadon", "Meyer", "Holverson", "Mamee", "Cann",
    "Nicola-Yarred", "Ahlin", "Turpin", "Kraeff", "Laroche", "Devaney", "Rogers",
    "Lennon", "Samaan", "Arnold-Franchi", "Panula", "Nosworthy", "Harper", "Faunthorpe",
    "Ostby", "Woolner", "Rugg", "Novel", "West", "Goodwin", "Sirayanian", "Icard",
    "Harris", "Skoog", "Stewart", "Moubarek", "Nye", "Crease", "Kink", "Jenkin",
    "Hood", "Chronopoulos", "Bing", "Moen", "Staneff", "Moutal", "Caldwell", "Dowdell",
    "Waelens", "Sheerlinck", "McDermott", "Carrau", "Ilett", "Backstrom", "Ford",
    "Slocovski", "Celotti", "Christmann", "Andreasson", "Chaffee", "Dean", "Coxon",
]

MALE_FIRST = [
    "Owen", "William", "James", "John", "Thomas", "Henry", "Charles", "Arthur",
    "Edward", "George", "Albert", "Frederick", "Joseph", "Robert", "Frank", "Walter",
    "Alfred", "Harold", "Samuel", "Richard", "Patrick", "Daniel", "Martin", "Johan",
    "Anders", "Karl", "Victor", "Oscar", "Hugh", "Edgar", "Ernest", "Peter",
]

FEMALE_FIRST = [
    "Florence", "Laina", "Lily", "Elisabeth", "Marguerite", "Elizabeth", "Emily",
    "Margaret", "Mary", "Anna", "Helen", "Ethel", "Alice", "Bertha", "Clara", "Grace",
    "Edith", "Ellen", "Mabel", "Catherine", "Rose", "Sarah", "Martha", "Julia",
    "Sofia", "Marie", "Louise", "Hilda", "Elsie", "Nora", "Jane", "Violet",
]

CABIN_DECKS = {
    1: ["A", "B", "C", "D", "E"],
    2: ["D", "E", "F"],
    3: ["E", "F", "G"],
}

TICKET_PREFIXES = ["", "", "", "PC ", "A/5 ", "STON/O2. ", "CA ", "SC/Paris ", "S.O./P.P. ", "SOTON/OQ ", "W./C. "]


def sigmoid(x: float) -> float:
    return float(1.0 / (1.0 + np.exp(-x)))


def build_dataset(n_unique: int = 1200, n_duplicates: int = 24) -> pd.DataFrame:
    rows = []

    for pid in range(1, n_unique + 1):
        # Class shares modeled on historical Titanic manifest (slightly heavier 3rd class)
        pclass = int(np.random.choice([1, 2, 3], p=[0.24, 0.21, 0.55]))

        # Sex distribution varies by class
        female_prob = {1: 0.44, 2: 0.41, 3: 0.29}[pclass]
        sex = "female" if random.random() < female_prob else "male"

        # Embarkation port (Southampton ~72%, Cherbourg ~19%, Queenstown ~9%)
        if pclass == 1:
            emb_probs = [0.58, 0.39, 0.03]
        elif pclass == 2:
            emb_probs = [0.85, 0.12, 0.03]
        else:
            emb_probs = [0.73, 0.13, 0.14]
        embarked = str(np.random.choice(["S", "C", "Q"], p=emb_probs))

        # Age distribution by class
        mean_age, sd_age = {1: (38.0, 14.2), 2: (29.8, 13.5), 3: (25.2, 12.2)}[pclass]
        if random.random() < 0.08:
            age = round(float(np.random.uniform(0.5, 11.0)), 1)
        else:
            age = round(float(np.clip(np.random.normal(mean_age, sd_age), 12.0, 78.0)), 1)

        # SibSp & Parch (family travel)
        if age < 14:
            sibsp = int(np.random.choice([0, 1, 2, 3, 4], p=[0.18, 0.32, 0.25, 0.15, 0.10]))
            parch = int(np.random.choice([1, 2], p=[0.42, 0.58]))
        else:
            if pclass == 3:
                sibsp = int(np.random.choice([0, 1, 2, 3, 4, 5], p=[0.66, 0.20, 0.06, 0.04, 0.03, 0.01]))
                parch = int(np.random.choice([0, 1, 2, 3, 4], p=[0.74, 0.12, 0.09, 0.03, 0.02]))
            else:
                sibsp = int(np.random.choice([0, 1, 2, 3], p=[0.64, 0.29, 0.05, 0.02]))
                parch = int(np.random.choice([0, 1, 2], p=[0.78, 0.14, 0.08]))

        # Realistic Name & Title
        surname = random.choice(SURNAMES)
        if sex == "male":
            fname = random.choice(MALE_FIRST)
            if age < 13:
                title = "Master"
            elif pclass == 1 and random.random() < 0.08:
                title = random.choice(["Dr", "Col", "Major", "Sir"])
            elif random.random() < 0.02:
                title = "Rev"
            else:
                title = "Mr"
        else:
            fname = random.choice(FEMALE_FIRST)
            if age < 22 and parch >= 0 and random.random() < 0.85:
                title = "Miss"
            elif random.random() < 0.45:
                title = "Mrs"
            else:
                title = random.choice(["Miss", "Miss", "Lady", "Mlle", "Countess"]) if pclass == 1 else "Miss"
        name = f"{surname}, {title}. {fname}"

        # Ticket number
        prefix = random.choice(TICKET_PREFIXES) if pclass != 3 or random.random() < 0.4 else ""
        ticket = f"{prefix}{random.randint(10000, 399999)}"

        # Fare driven by class, embarkation, and family size
        base_fare = {
            1: np.random.lognormal(mean=4.15, sigma=0.58),
            2: np.random.lognormal(mean=2.92, sigma=0.38),
            3: np.random.lognormal(mean=2.35, sigma=0.45),
        }[pclass]
        emb_mult = {"C": 1.28, "S": 1.0, "Q": 0.82}[embarked]
        fam_mult = 1.0 + 0.12 * min(sibsp + parch, 5)
        fare = round(float(np.clip(base_fare * emb_mult * fam_mult, 4.5, 512.33)), 2)

        # Cabin (mostly recorded for 1st class)
        cabin_prob = {1: 0.78, 2: 0.16, 3: 0.04}[pclass]
        if random.random() < cabin_prob:
            deck = random.choice(CABIN_DECKS[pclass])
            cabin = f"{deck}{random.randint(1, 140)}"
        else:
            cabin = np.nan

        # Realistic historical survival probability (~38% overall) via logistic model
        logit = -2.15
        if sex == "female":
            logit += 2.75
        logit += {1: 1.45, 2: 0.45, 3: -0.65}[pclass]
        if age < 12:
            logit += 1.45
        elif age < 18:
            logit += 0.35
        elif age >= 55:
            logit -= 0.45
        if embarked == "C":
            logit += 0.35
        elif embarked == "Q":
            logit += 0.05
        fam_size = sibsp + parch + 1
        if fam_size in (2, 3, 4):
            logit += 0.30
        elif fam_size >= 6:
            logit -= 0.95
        logit += 0.004 * min(fare, 150)

        surv_prob = sigmoid(logit)
        survived = int(random.random() < surv_prob)

        rows.append({
            "PassengerId": pid,
            "Survived": survived,
            "Pclass": pclass,
            "Name": name,
            "Sex": sex,
            "Age": age,
            "SibSp": sibsp,
            "Parch": parch,
            "Ticket": ticket,
            "Fare": fare,
            "Cabin": cabin,
            "Embarked": embarked,
        })

    df = pd.DataFrame(rows)

    # Inject realistic data quality issues for Data Cleaning demonstration
    # 1. Missing values mirroring real Kaggle Titanic proportions
    df.loc[df.sample(frac=0.19, random_state=1).index, "Age"] = np.nan
    df.loc[df.sample(frac=0.012, random_state=2).index, "Embarked"] = np.nan
    df.loc[df.sample(frac=0.008, random_state=3).index, "Fare"] = np.nan

    # 2. Extra whitespace & inconsistent casing
    name_ws = df.sample(n=28, random_state=4).index
    df.loc[name_ws, "Name"] = "  " + df.loc[name_ws, "Name"].astype(str) + "  "

    sex_case = df.sample(n=22, random_state=5).index
    df.loc[sex_case, "Sex"] = df.loc[sex_case, "Sex"].str.upper()

    emb_ws = df.sample(n=18, random_state=6).index
    mask_e = df.loc[emb_ws, "Embarked"].notna()
    df.loc[emb_ws[mask_e], "Embarked"] = " " + df.loc[emb_ws[mask_e], "Embarked"].str.lower() + " "

    # 3. Outlier ages (e.g., negative or > 110) and negative fare glitches
    out_idx = df.sample(n=4, random_state=7).index
    df.loc[out_idx[0], "Age"] = -3.0
    df.loc[out_idx[1], "Age"] = 142.0
    df.loc[out_idx[2], "Fare"] = -12.5
    df.loc[out_idx[3], "Fare"] = 999.0

    # 4. Append duplicate passenger rows
    dups = df.sample(n=n_duplicates, random_state=8).copy()
    df = pd.concat([df, dups], ignore_index=True)
    df = df.sample(frac=1.0, random_state=SEED).reset_index(drop=True)
    return df


def main() -> None:
    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    df = build_dataset(n_unique=1200, n_duplicates=24)
    df.to_csv(OUTPUT_PATH, index=False, encoding="utf-8")
    print(f"Generated raw dataset: {OUTPUT_PATH}")
    print(f"Shape: {df.shape[0]} rows x {df.shape[1]} columns")
    print(f"Duplicate rows: {int(df.duplicated().sum())}")
    print(f"Survival rate: {df['Survived'].mean() * 100:.1f}%")
    print("Missing values per column:")
    print(df.isna().sum()[df.isna().sum() > 0].to_string())


if __name__ == "__main__":
    main()
