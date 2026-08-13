"""
Customer churn prediction with a leak-free scikit-learn Pipeline.

Everything that learns from data (imputation, scaling, encoding) lives inside
the Pipeline, so cross-validation folds never see information from the test set.

Run:  python src/train.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "customers.csv"
RANDOM_STATE = 42

NUMERIC = ["tenure_months", "monthly_charges", "support_tickets", "avg_session_min"]
CATEGORICAL = ["contract_type", "payment_method", "region"]


def make_dataset(n: int = 2000, seed: int = RANDOM_STATE) -> pd.DataFrame:
    """Synthetic churn data with a realistic class imbalance (~27% churn)."""
    rng = np.random.default_rng(seed)

    tenure = rng.integers(1, 72, n)
    charges = np.round(rng.normal(70, 22, n).clip(18, 140), 2)
    tickets = rng.poisson(1.4, n)
    session = np.round(rng.normal(24, 9, n).clip(2, 70), 1)
    contract = rng.choice(["month-to-month", "one-year", "two-year"], n, p=[0.55, 0.28, 0.17])
    payment = rng.choice(["card", "bank-transfer", "e-check"], n, p=[0.45, 0.3, 0.25])
    region = rng.choice(["north", "south", "east", "west"], n)

    # Log-odds of churn: short tenure, high charges, many tickets, month-to-month
    logit = (
        -1.1
        - 0.045 * tenure
        + 0.020 * charges
        + 0.38 * tickets
        - 0.030 * session
        + np.where(contract == "month-to-month", 1.15, 0.0)
        + np.where(contract == "two-year", -0.75, 0.0)
        + np.where(payment == "e-check", 0.45, 0.0)
    )
    churn = rng.binomial(1, 1 / (1 + np.exp(-logit)))

    df = pd.DataFrame(
        {
            "tenure_months": tenure,
            "monthly_charges": charges,
            "support_tickets": tickets,
            "avg_session_min": session,
            "contract_type": contract,
            "payment_method": payment,
            "region": region,
            "churned": churn,
        }
    )
    # Inject realistic missingness so the imputer earns its place
    missing_idx = rng.choice(n, size=int(0.04 * n), replace=False)
    df.loc[missing_idx, "avg_session_min"] = np.nan
    return df


def load_data() -> pd.DataFrame:
    if DATA.exists():
        return pd.read_csv(DATA)
    df = make_dataset()
    DATA.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(DATA, index=False)
    print(f"Generated dataset -> data/customers.csv")
    return df


def build_pipeline(classifier) -> Pipeline:
    numeric_steps = Pipeline(
        [("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]
    )
    categorical_steps = Pipeline(
        [
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("encode", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    preprocess = ColumnTransformer(
        [("num", numeric_steps, NUMERIC), ("cat", categorical_steps, CATEGORICAL)]
    )
    return Pipeline([("preprocess", preprocess), ("model", classifier)])


def main() -> None:
    df = load_data()
    X = df.drop(columns="churned")
    y = df["churned"]

    print(f"\nRows: {len(df)}   Churn rate: {y.mean():.1%}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )

    candidates = {
        "logistic_regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "random_forest": RandomForestClassifier(
            n_estimators=300,
            min_samples_leaf=3,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    scores = {}

    print("\n--- 5-fold cross-validated ROC AUC (training data only) ---")
    for name, clf in candidates.items():
        pipe = build_pipeline(clf)
        cv_scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc")
        scores[name] = cv_scores.mean()
        print(f"{name:22s} {cv_scores.mean():.3f}  (+/- {cv_scores.std():.3f})")

    best_name = max(scores, key=scores.get)
    print(f"\nSelected: {best_name}")

    best = build_pipeline(candidates[best_name]).fit(X_train, y_train)
    proba = best.predict_proba(X_test)[:, 1]
    preds = (proba >= 0.5).astype(int)

    print("\n--- Held-out test set ---")
    print(f"ROC AUC: {roc_auc_score(y_test, proba):.3f}\n")
    print(classification_report(y_test, preds, target_names=["retained", "churned"]))
    print("Confusion matrix (rows = actual):")
    print(pd.DataFrame(
        confusion_matrix(y_test, preds),
        index=["actual_retained", "actual_churned"],
        columns=["pred_retained", "pred_churned"],
    ).to_string())


if __name__ == "__main__":
    main()
