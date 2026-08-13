"""Tests for the churn pipeline. Run: pytest -q"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
from sklearn.linear_model import LogisticRegression

from train import CATEGORICAL, NUMERIC, build_pipeline, make_dataset


def test_dataset_schema():
    df = make_dataset(n=200)
    assert set(NUMERIC + CATEGORICAL + ["churned"]) == set(df.columns)
    assert df["churned"].isin([0, 1]).all()


def test_class_balance_is_realistic():
    df = make_dataset(n=2000)
    rate = df["churned"].mean()
    assert 0.10 < rate < 0.50, f"churn rate {rate:.2%} outside plausible range"


def test_pipeline_handles_missing_values():
    df = make_dataset(n=400)
    assert df["avg_session_min"].isna().any(), "fixture should contain NaNs"

    pipe = build_pipeline(LogisticRegression(max_iter=1000))
    pipe.fit(df.drop(columns="churned"), df["churned"])
    proba = pipe.predict_proba(df.drop(columns="churned"))[:, 1]

    assert not np.isnan(proba).any()
    assert ((proba >= 0) & (proba <= 1)).all()


def test_pipeline_beats_random():
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import train_test_split

    df = make_dataset(n=1500)
    X, y = df.drop(columns="churned"), df["churned"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, stratify=y, random_state=0)

    pipe = build_pipeline(LogisticRegression(max_iter=1000, class_weight="balanced"))
    pipe.fit(X_tr, y_tr)
    auc = roc_auc_score(y_te, pipe.predict_proba(X_te)[:, 1])

    assert auc > 0.65, f"AUC {auc:.3f} is no better than a coin flip"


def test_unseen_category_does_not_crash():
    df = make_dataset(n=300)
    pipe = build_pipeline(LogisticRegression(max_iter=1000))
    pipe.fit(df.drop(columns="churned"), df["churned"])

    novel = df.drop(columns="churned").head(5).copy()
    novel["region"] = "antarctica"  # never seen during fit
    assert pipe.predict(novel).shape == (5,)
