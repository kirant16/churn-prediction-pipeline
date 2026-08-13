# Customer Churn Prediction — A Leak-Free Pipeline

Binary classification on imbalanced data, built the way it should be built: every fitted transformation lives inside a `scikit-learn` `Pipeline`, so cross-validation folds never leak information.

## Why the Pipeline matters

Imputing or scaling *before* splitting is the most common beginner mistake — the test set's mean quietly ends up in the training data and the reported score is inflated. Here, `SimpleImputer`, `StandardScaler` and `OneHotEncoder` are all pipeline steps, so `cross_val_score` refits them on each fold independently.

## Run it

```bash
pip install -r requirements.txt
python src/train.py
pytest -q          # 5 tests
```

## Approach

1. Generate/load data with class imbalance (~35% churn) and 4% missing values
2. Stratified 80/20 split — the test set is touched exactly once
3. Compare logistic regression vs. random forest by 5-fold stratified CV on ROC AUC
4. Refit the winner on the full training set, report on held-out data

## Results

| Model | CV ROC AUC |
|---|---|
| Logistic regression | 0.805 (± 0.019) |
| Random forest | 0.783 (± 0.020) |

Held-out ROC AUC **0.822**, recall on churners **0.79**. Reported with a full classification report and confusion matrix, because accuracy alone is misleading here — always predicting "retained" already scores 65%, and the model's 74% accuracy looks unimpressive next to it while catching 111 of 141 actual churners.

## Model card (short version)

- **Intended use:** ranking customers by churn risk for a retention team, not automated action
- **Known limitation:** trained on synthetic data with a known generating process; real churn has drift and unobserved causes
- **Threshold:** 0.5 is a placeholder. In production this should be tuned to the cost ratio of a false alarm vs. a missed churner.

## Structure

```
├── src/train.py             # pipeline, CV, evaluation
├── tests/test_pipeline.py   # schema, leakage, and sanity tests
├── data/customers.csv       # generated on first run
└── requirements.txt
```
