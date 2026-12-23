"""Prediction Models & Passenger Segmentation for Titanic Survival Study.

Pure NumPy + Pandas implementation (zero heavy binary dependencies):
1. Binary Classification — Predict `Survived` (1/0)
   - Logistic Regression (L2-regularized gradient descent)
   - Gradient Boosted Decision Stumps (custom NumPy ensemble classifier)
   - Gaussian Naive Bayes
   - K-Nearest Neighbors (KNN, k=11)
2. ROC Curve & AUC calculation for model comparison
3. Unsupervised Clustering — K-Means (k=4) passenger profiles

Outputs:
- `models/model_results.json`
- `models/trained_weights.json` (powers live Survival Predictor in both dashboards!)
- `models/predictions_sample.csv`
- `docs/MODEL_CARD.md`
"""

from __future__ import annotations

import json
import os
import numpy as np
import pandas as pd

SEED = 42
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLEAN_PATH = os.path.join(BASE_DIR, "data", "processed", "titanic_cleaned.csv")
MODELS_DIR = os.path.join(BASE_DIR, "models")
MODEL_CARD_PATH = os.path.join(BASE_DIR, "docs", "MODEL_CARD.md")


def build_feature_matrix(df: pd.DataFrame) -> tuple[np.ndarray, list[str], dict]:
    work = df.copy()
    work["IsFemale"] = (work["Sex"] == "female").astype(float)
    work["LogFare"] = np.log1p(work["Fare"].clip(lower=0))
    work["IsChild"] = (work["Age"] < 12).astype(float)
    work["IsPclass1"] = (work["Pclass"] == 1).astype(float)
    work["IsPclass2"] = (work["Pclass"] == 2).astype(float)
    work["IsEmbC"] = (work["Embarked"] == "C").astype(float)
    work["IsEmbQ"] = (work["Embarked"] == "Q").astype(float)

    titles = ["Mrs", "Miss", "Master", "Rare"]
    for t in titles:
        work[f"Title_{t}"] = (work["Title"] == t).astype(float)

    feature_names = [
        "IsFemale", "IsPclass1", "IsPclass2", "Age", "IsChild",
        "SibSp", "Parch", "FamilySize", "IsAlone", "LogFare",
        "HasCabin", "IsEmbC", "IsEmbQ",
    ] + [f"Title_{t}" for t in titles]

    X = work[feature_names].values.astype(float)
    meta = {"feature_names": feature_names, "titles": titles}
    return X, feature_names, meta


def train_test_split(X: np.ndarray, y: np.ndarray, test_size: float = 0.2, seed: int = SEED):
    rng = np.random.default_rng(seed)
    idx = np.arange(len(X))
    rng.shuffle(idx)
    split = int(len(X) * (1 - test_size))
    return X[idx[:split]], X[idx[split:]], y[idx[:split]], y[idx[split:]], idx[:split], idx[split:]


def standardize(X_tr: np.ndarray, X_te: np.ndarray):
    mean = X_tr.mean(axis=0)
    std = np.where(X_tr.std(axis=0) < 1e-8, 1.0, X_tr.std(axis=0))
    return (X_tr - mean) / std, (X_te - mean) / std, mean, std


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -35, 35)))


def fit_logistic(X: np.ndarray, y: np.ndarray, lr: float = 0.25, epochs: int = 800, reg: float = 0.03):
    n, d = X.shape
    w = np.zeros(d, dtype=float)
    b = 0.0
    for _ in range(epochs):
        p = sigmoid(X @ w + b)
        diff = p - y
        w -= lr * ((X.T @ diff) / n + reg * w)
        b -= lr * float(np.mean(diff))
    return w, float(b)


def fit_gbdt_classifier(X: np.ndarray, y: np.ndarray, n_estimators: int = 65, lr: float = 0.18):
    p0 = float(np.clip(y.mean(), 1e-4, 1 - 1e-4))
    init_logit = float(np.log(p0 / (1.0 - p0)))
    logits = np.full(len(y), init_logit, dtype=float)
    stumps: list[dict] = []
    n, d = X.shape

    for _ in range(n_estimators):
        probs = sigmoid(logits)
        resid = y - probs
        best_sse = float("inf")
        best_stump = None
        for j in range(d):
            col = X[:, j]
            uniq = np.unique(col)
            if len(uniq) <= 1:
                continue
            ths = np.quantile(col, [0.15, 0.35, 0.5, 0.65, 0.85]) if len(uniq) > 6 else (uniq[:-1] + uniq[1:]) / 2.0
            for th in np.unique(ths):
                lm = col <= th
                rm = ~lm
                if lm.sum() < 12 or rm.sum() < 12:
                    continue
                vl = float(resid[lm].mean())
                vr = float(resid[rm].mean())
                sse = float(np.sum((resid[lm] - vl) ** 2) + np.sum((resid[rm] - vr) ** 2))
                if sse < best_sse:
                    best_sse = sse
                    best_stump = {"feature": int(j), "threshold": float(th), "left": vl, "right": vr, "lr": lr}
        if best_stump is None:
            break
        col = X[:, best_stump["feature"]]
        # Newton-style approximate step scaling
        logits += lr * np.where(col <= best_stump["threshold"], best_stump["left"], best_stump["right"]) * 4.0
        stumps.append(best_stump)
    return init_logit, stumps


def predict_gbdt_probs(X: np.ndarray, init_logit: float, stumps: list[dict]) -> np.ndarray:
    logits = np.full(X.shape[0], init_logit, dtype=float)
    for st in stumps:
        col = X[:, st["feature"]]
        logits += st["lr"] * np.where(col <= st["threshold"], st["left"], st["right"]) * 4.0
    return sigmoid(logits)


def fit_gaussian_nb(X: np.ndarray, y: np.ndarray) -> dict:
    params = {}
    for cls in [0, 1]:
        Xc = X[y == cls]
        params[cls] = {"mean": Xc.mean(axis=0), "var": np.var(Xc, axis=0) + 1e-2, "prior": float(len(Xc) / len(X))}
    return params


def predict_gnb_probs(X: np.ndarray, params: dict) -> np.ndarray:
    lps = []
    for cls in [0, 1]:
        p = params[cls]
        lp = np.log(p["prior"] + 1e-12) - 0.5 * np.sum(
            np.log(2 * np.pi * p["var"]) + ((X - p["mean"]) ** 2) / p["var"], axis=1
        )
        lps.append(lp)
    diff = np.clip(lps[1] - lps[0], -35, 35)
    return sigmoid(diff)


def predict_knn_probs(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, k: int = 11) -> np.ndarray:
    probs = np.zeros(len(X_te), dtype=float)
    for i in range(len(X_te)):
        dists = np.sum((X_tr - X_te[i]) ** 2, axis=1)
        nn = np.argpartition(dists, k)[:k]
        probs[i] = float(y_tr[nn].mean())
    return probs


def roc_auc_and_curve(y_true: np.ndarray, probs: np.ndarray, n_pts: int = 26) -> tuple[float, list[dict]]:
    # Trapezoidal AUC over sorted thresholds
    thresholds = np.linspace(1.0, 0.0, 201)
    fprs, tprs = [], []
    pos = max(int(np.sum(y_true == 1)), 1)
    neg = max(int(np.sum(y_true == 0)), 1)
    for th in thresholds:
        pred = (probs >= th).astype(int)
        tp = int(np.sum((y_true == 1) & (pred == 1)))
        fp = int(np.sum((y_true == 0) & (pred == 1)))
        tprs.append(tp / pos)
        fprs.append(fp / neg)
    auc = float(np.trapezoid(tprs, fprs))
    idxs = np.linspace(0, len(thresholds) - 1, n_pts).astype(int)
    curve = [{"fpr": round(float(fprs[i]), 3), "tpr": round(float(tprs[i]), 3)} for i in idxs]
    return round(auc, 4), curve


def cls_metrics(y_true: np.ndarray, probs: np.ndarray, thresh: float = 0.5) -> dict:
    pred = (probs >= thresh).astype(int)
    tp = int(np.sum((y_true == 1) & (pred == 1)))
    tn = int(np.sum((y_true == 0) & (pred == 0)))
    fp = int(np.sum((y_true == 0) & (pred == 1)))
    fn = int(np.sum((y_true == 1) & (pred == 0)))
    acc = (tp + tn) / max(len(y_true), 1)
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-12)
    auc, curve = roc_auc_and_curve(y_true, probs)
    return {
        "accuracy": round(float(acc), 4),
        "precision": round(float(prec), 4),
        "recall": round(float(rec), 4),
        "f1": round(float(f1), 4),
        "roc_auc": auc,
        "roc_curve": curve,
        "confusion_matrix": {"tp": tp, "tn": tn, "fp": fp, "fn": fn},
    }


def run_kmeans(df: pd.DataFrame, k: int = 4, seed: int = SEED) -> list[dict]:
    work = df.copy()
    work["IsFemale"] = (work["Sex"] == "female").astype(float)
    work["LogFare"] = np.log1p(work["Fare"].clip(lower=0))
    cols = ["Pclass", "Age", "FamilySize", "LogFare", "IsFemale"]
    X = work[cols].values.astype(float)
    Xs = (X - X.mean(axis=0)) / np.where(X.std(axis=0) < 1e-8, 1.0, X.std(axis=0))

    rng = np.random.default_rng(seed)
    centers = Xs[rng.choice(len(Xs), size=k, replace=False)]
    labels = np.zeros(len(Xs), dtype=int)
    for _ in range(40):
        dists = np.linalg.norm(Xs[:, None, :] - centers[None, :, :], axis=2)
        nl = np.argmin(dists, axis=1)
        if np.array_equal(nl, labels):
            break
        labels = nl
        for c in range(k):
            if np.any(labels == c):
                centers[c] = Xs[labels == c].mean(axis=0)

    work["Cluster"] = labels
    profiles = []
    for c in range(k):
        sub = work[work["Cluster"] == c]
        avg_cls = float(sub["Pclass"].mean())
        avg_age = float(sub["Age"].mean())
        avg_fam = float(sub["FamilySize"].mean())
        fem_pct = float((sub["Sex"] == "female").mean() * 100)
        surv_pct = float(sub["Survived"].mean() * 100)
        profiles.append({
            "cluster_id": int(c),
            "count": int(len(sub)),
            "survival_rate_pct": round(surv_pct, 1),
            "avg_pclass": round(avg_cls, 2),
            "avg_age": round(avg_age, 1),
            "avg_fare": round(float(sub["Fare"].mean()), 2),
            "avg_family": round(avg_fam, 2),
            "female_pct": round(fem_pct, 1),
        })

    # Assign descriptive distinct names
    profiles.sort(key=lambda p: p["survival_rate_pct"], reverse=True)
    used = set()
    for p in profiles:
        if p["avg_pclass"] < 1.8 and "First-Class Elite" not in used:
            name = "First-Class Elite"
        elif p["avg_family"] >= 2.8 and "Travelling Families" not in used:
            name = "Travelling Families"
        elif p["female_pct"] >= 60 and "Female Priority Group" not in used:
            name = "Female Priority Group"
        elif p["avg_pclass"] >= 2.5 and "Solo Steerage Men" not in used:
            name = "Solo Steerage Men"
        else:
            for fb in ["Second-Class Mix", "Working-Class Travelers", "Independent Voyagers"]:
                if fb not in used:
                    name = fb
                    break
        p["name"] = name
        used.add(name)
    return profiles


def run_models(clean_path: str = CLEAN_PATH) -> dict:
    os.makedirs(MODELS_DIR, exist_ok=True)
    df = pd.read_csv(clean_path)

    X, feature_names, meta = build_feature_matrix(df)
    y = df["Survived"].values.astype(int)

    X_tr, X_te, y_tr, y_te, _, idx_te = train_test_split(X, y, test_size=0.2, seed=SEED)
    X_tr_s, X_te_s, mean, std = standardize(X_tr, X_te)

    # 1. Logistic Regression
    w_log, b_log = fit_logistic(X_tr_s, y_tr.astype(float))
    log_probs = sigmoid(X_te_s @ w_log + b_log)
    log_m = cls_metrics(y_te, log_probs)

    # 2. Boosted Stumps (GBDT)
    gbdt_init, gbdt_stumps = fit_gbdt_classifier(X_tr, y_tr.astype(float))
    gbdt_probs = predict_gbdt_probs(X_te, gbdt_init, gbdt_stumps)
    gbdt_m = cls_metrics(y_te, gbdt_probs)

    # 3. Gaussian Naive Bayes
    gnb_params = fit_gaussian_nb(X_tr_s, y_tr)
    gnb_probs = predict_gnb_probs(X_te_s, gnb_params)
    gnb_m = cls_metrics(y_te, gnb_probs)

    # 4. K-Nearest Neighbors
    knn_probs = predict_knn_probs(X_tr_s, y_tr, X_te_s, k=11)
    knn_m = cls_metrics(y_te, knn_probs)

    # Feature importance from standardized Logistic Regression weights
    feat_imp = sorted(
        [{"feature": f, "weight": round(float(w), 4), "abs_weight": round(float(abs(w)), 4)} for f, w in zip(feature_names, w_log)],
        key=lambda x: x["abs_weight"],
        reverse=True,
    )

    # Clusters
    clusters = run_kmeans(df, k=4, seed=SEED)

    # Sample test predictions CSV
    sample = df.iloc[idx_te][["PassengerId", "Name", "Sex", "ClassLabel", "Age", "FamilySize", "Fare", "EmbarkedPort", "Survived"]].copy()
    sample["Pred_Prob_Logistic"] = np.round(log_probs, 3)
    sample["Pred_Label_Logistic"] = (log_probs >= 0.5).astype(int)
    sample["Pred_Prob_GBDT"] = np.round(gbdt_probs, 3)
    sample.to_csv(os.path.join(MODELS_DIR, "predictions_sample.csv"), index=False, encoding="utf-8")

    # Save weights for live Survival Predictor
    weights_payload = {
        "meta": meta,
        "scaler_mean": [round(float(v), 6) for v in mean],
        "scaler_std": [round(float(v), 6) for v in std],
        "logistic_weights": [round(float(v), 6) for v in w_log],
        "logistic_intercept": round(float(b_log), 6),
    }
    with open(os.path.join(MODELS_DIR, "trained_weights.json"), "w", encoding="utf-8") as f:
        json.dump(weights_payload, f, indent=2)

    results = {
        "train_size": int(len(X_tr)),
        "test_size": int(len(X_te)),
        "num_features": int(X.shape[1]),
        "positive_rate_pct": round(float(y.mean() * 100), 1),
        "models": [
            {"model": "Logistic Regression", **log_m},
            {"model": "Boosted Stumps (GBDT)", **gbdt_m},
            {"model": "Gaussian Naive Bayes", **gnb_m},
            {"model": "KNN (k=11)", **knn_m},
        ],
        "top_features": feat_imp,
        "clusters": clusters,
    }
    with open(os.path.join(MODELS_DIR, "model_results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    write_model_card(results)
    return results


def write_model_card(r: dict) -> None:
    os.makedirs(os.path.dirname(MODEL_CARD_PATH), exist_ok=True)
    best = max(r["models"], key=lambda m: m["roc_auc"])
    cm = r["models"][0]["confusion_matrix"]
    lines = [
        "# Titanic Survival Prediction — Model Card",
        "",
        "## Overview",
        f"- **Dataset Split:** 80% Train ({r['train_size']:,} passengers) / 20% Test ({r['test_size']:,} passengers), seed `42`",
        f"- **Features Used:** {r['num_features']} standardized demographic, class, family, fare, cabin, title & port features",
        f"- **Positive Class (`Survived = 1`):** **{r['positive_rate_pct']}%**",
        "- **Implementation:** Pure NumPy + Pandas (zero external ML binary dependencies)",
        "",
        "## Model Comparison (Test Set)",
        "| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for m in r["models"]:
        lines.append(f"| {m['model']} | {m['accuracy']} | {m['precision']} | {m['recall']} | {m['f1']} | **{m['roc_auc']}** |")

    lines += [
        "",
        f"**Top Model by ROC-AUC:** **{best['model']}** (AUC = **{best['roc_auc']}**, Accuracy = **{best['accuracy']}**)",
        "",
        "### Logistic Regression Confusion Matrix",
        "| | Predicted Died (0) | Predicted Survived (1) |",
        "|---|---:|---:|",
        f"| **Actual Died (0)** | {cm['tn']} (TN) | {cm['fp']} (FP) |",
        f"| **Actual Survived (1)** | {cm['fn']} (FN) | {cm['tp']} (TP) |",
        "",
        "## Top Predictive Features (Standardized Weights)",
        "| Rank | Feature | Weight | Effect |",
        "|---:|---|---:|---|",
    ]
    for i, f in enumerate(r["top_features"][:10], 1):
        eff = "Increases survival odds" if f["weight"] > 0 else "Decreases survival odds"
        lines.append(f"| {i} | `{f['feature']}` | {f['weight']:+.4f} | {eff} |")

    lines += [
        "",
        "## K-Means Passenger Segments (k = 4)",
        "| Segment | Count | Survival Rate | Avg Class | Avg Age | Avg Fare | Female % |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for c in r["clusters"]:
        lines.append(f"| {c['name']} | {c['count']:,} | {c['survival_rate_pct']}% | {c['avg_pclass']} | {c['avg_age']} | £{c['avg_fare']} | {c['female_pct']}% |")
    lines += [
        "",
        "## Limitations",
        "- The bundled manifest is synthetic and modeled after the classic Kaggle Titanic dataset.",
        "- Historical survival reflects emergency evacuation policies and class inequities; models are strictly educational.",
        "",
    ]
    with open(MODEL_CARD_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main() -> None:
    r = run_models()
    print("=== SURVIVAL PREDICTION MODELS SUMMARY ===")
    print(f"Train / Test split : {r['train_size']:,} / {r['test_size']:,} ({r['num_features']} features)")
    for m in r["models"]:
        print(f"  - {m['model']:23s} Acc={m['accuracy']:.4f}  Prec={m['precision']:.4f}  Rec={m['recall']:.4f}  F1={m['f1']:.4f}  AUC={m['roc_auc']:.4f}")
    print("\nK-Means Passenger Segments (k=4):")
    for c in r["clusters"]:
        print(f"  - {c['name']:24s} n={c['count']:4d}  surv={c['survival_rate_pct']}%")
    print(f"\nSaved artifacts to : {MODELS_DIR}")


if __name__ == "__main__":
    main()
