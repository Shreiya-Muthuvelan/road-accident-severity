"""Tune XGBoost with RandomizedSearchCV and score an untouched holdout.

The 20% stratified holdout is split off before tuning. RandomizedSearchCV runs
on the remaining 80%, with preprocessing and location target encoding inside
the estimator pipeline so each CV fold learns them from its training rows only.
The search selects parameters by mean cross-validated balanced accuracy.
"""
import argparse
import json
import logging
from pathlib import Path

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier

from train_logreg_imbalance import CATEGORICAL_COLS, NUMERIC_COLS, engineer_features
from location_features import LocationEncoder, LOC_RAW, LOC_TE

NUM_ALL = NUMERIC_COLS + LOC_RAW + LOC_TE
LOG = logging.getLogger(__name__)

# Discrete ranges keep the candidates interpretable while RandomizedSearchCV
# samples configurations without replacement from their Cartesian product.
PARAM_DISTRIBUTIONS = {
    "model__n_estimators": [200, 300, 450, 600, 800, 1000],
    "model__learning_rate": [0.01, 0.02, 0.035, 0.05, 0.075, 0.1],
    "model__max_depth": [3, 4, 5, 6, 7, 8, 10],
    "model__min_child_weight": [1, 3, 5, 7, 10, 20],
    "model__gamma": [0.0, 0.1, 0.5, 1.0, 2.0],
    "model__subsample": [0.6, 0.7, 0.8, 0.85, 0.9, 1.0],
    "model__colsample_bytree": [0.5, 0.6, 0.7, 0.85, 1.0],
    "model__reg_lambda": [0.5, 1.0, 2.0, 4.0, 8.0, 16.0],
    "model__reg_alpha": [0.0, 0.1, 0.5, 1.0, 2.0, 5.0],
    "model__scale_pos_weight": [1.0, 1.5, 2.0, 3.0],
}


class LocationFeatureTransformer(BaseEstimator, TransformerMixin):
    """Add location features, using out-of-fold target rates for fit rows."""

    def __init__(self, seed=42):
        self.seed = seed

    def fit(self, X, y):
        self.encoder_ = LocationEncoder(seed=self.seed)
        self.encoder_.fit_transform(X, y)
        return self

    def fit_transform(self, X, y=None, **fit_params):
        self.encoder_ = LocationEncoder(seed=self.seed)
        return self.encoder_.fit_transform(X, y)

    def transform(self, X):
        return self.encoder_.transform(X)


def make_pipeline(seed):
    prep = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_COLS),
        ("num", SimpleImputer(strategy="median", keep_empty_features=True), NUM_ALL),
    ])
    return Pipeline([
        ("location", LocationFeatureTransformer(seed=seed)),
        ("preprocess", prep),
        ("model", XGBClassifier(
            objective="binary:logistic", eval_metric="logloss", tree_method="hist",
            random_state=seed, n_jobs=-1,
        )),
    ])


def main():
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--in", dest="input_path", default=str(root / "data" / "collisions_clean.parquet"))
    parser.add_argument("--target", choices=["target_severe_fatal", "target_fatal_only"], default="target_severe_fatal")
    parser.add_argument("--out", default=str(root / "reports_uk_stats19" / "xgboost_tuning_results" / "xgb_tuning"),
                        help="Output base path; writes CV results, holdout CSV, and best-params JSON")
    parser.add_argument("--n-iter", type=int, default=60, help="Number of parameter combinations to sample")
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.n_iter < 1 or args.n_splits < 2:
        parser.error("--n-iter must be positive and --n-splits must be at least 2")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    raw = pd.read_parquet(args.input_path)
    df = engineer_features(raw)
    df[LOC_RAW] = raw.loc[df.index, LOC_RAW]
    X = df[CATEGORICAL_COLS + NUMERIC_COLS + LOC_RAW]
    y = df[args.target].astype(int)
    X_dev, X_test, y_dev, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42,
    )
    LOG.info("Dev rows: %d | untouched holdout rows: %d", len(y_dev), len(y_test))

    cv = StratifiedKFold(n_splits=args.n_splits, shuffle=True, random_state=args.seed)
    search = RandomizedSearchCV(
        estimator=make_pipeline(args.seed),
        param_distributions=PARAM_DISTRIBUTIONS,
        n_iter=args.n_iter,
        scoring="balanced_accuracy",
        cv=cv,
        refit=True,
        random_state=args.seed,
        n_jobs=1,
        verbose=1,
        return_train_score=True,
        error_score="raise",
    )
    search.fit(X_dev, y_dev)

    holdout_pred = search.best_estimator_.predict(X_test)
    holdout_prob = search.best_estimator_.predict_proba(X_test)[:, 1]
    holdout_bal_acc = balanced_accuracy_score(y_test, holdout_pred)
    holdout_auc = roc_auc_score(y_test, holdout_prob)
    LOG.info("Best CV balanced accuracy: %.4f", search.best_score_)
    LOG.info("Holdout balanced accuracy: %.4f | ROC-AUC: %.4f", holdout_bal_acc, holdout_auc)

    out_base = Path(args.out)
    out_base.parent.mkdir(parents=True, exist_ok=True)
    results = pd.DataFrame(search.cv_results_).sort_values("rank_test_score")
    results.to_csv(out_base.with_name(out_base.name + "_cv_results.csv"), index=False)
    holdout = pd.DataFrame([{
        "model": "xgboost_randomized_search",
        "cv_balanced_acc": search.best_score_,
        "holdout_balanced_acc": holdout_bal_acc,
        "holdout_roc_auc": holdout_auc,
        **{k.removeprefix("model__"): v for k, v in search.best_params_.items()},
    }])
    holdout_path = out_base.with_name(out_base.name + "_holdout.csv")
    holdout.to_csv(holdout_path, index=False)
    best_path = out_base.with_name(out_base.name + "_best_params.json")
    with best_path.open("w") as f:
        json.dump({
            "params": {k.removeprefix("model__"): v for k, v in search.best_params_.items()},
            "cv_balanced_acc": float(search.best_score_),
            "holdout_balanced_acc": float(holdout_bal_acc),
            "holdout_roc_auc": float(holdout_auc),
            "selected_by": "balanced_acc",
        }, f, indent=2)
    print("\nBest parameters:")
    print(json.dumps(search.best_params_, indent=2))
    print(f"\nSaved search results to {holdout_path.parent}")


if __name__ == "__main__":
    main()
