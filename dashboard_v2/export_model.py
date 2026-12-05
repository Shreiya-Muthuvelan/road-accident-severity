"""Fit the FINAL XGBoost with the project's own fit_model, then export it for the dashboard.

Run from the repository root (needs data/collisions_clean.parquet):
    python dashboard/export_model.py                      # strategy + threshold read from reports/FINAL_all_model_results_holdout.csv
    python dashboard/export_model.py --strategy S1 --threshold 0.55   # or override

Follows the same protocol as the training scripts: stratified 80/20 split (random_state=42),
model fitted on the 80% development set with seed=42. Re-run once the final experiment finishes.
"""
import argparse
import json
from datetime import datetime
from pathlib import Path

import cloudpickle
import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, balanced_accuracy_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split

from utils import ARTIFACT_PATH, META_PATH, REPO_ROOT  # also puts train/ and src/ on sys.path
from utils.preprocessing import FEATURE_COLUMNS, prepare_features
from train import fit_model
from train_logreg_imbalance import CATEGORICAL_COLS
from clean_dataset import DRIVER_AGE_BOUNDS, VEHICLE_AGE_MAX

TARGET = "target_severe_fatal"


def pick_config(args):
    strategy, threshold = args.strategy, args.threshold
    if strategy is None or threshold is None:
        h = pd.read_csv(args.holdout_csv)
        row = h[h["model"] == "xgboost"].iloc[0]
        strategy = strategy or row["strategy"]
        threshold = float(row["threshold"]) if threshold is None else threshold
    return strategy, float(threshold)


def build_meta(raw, y, strategy, threshold, holdout):
    cats = {}
    for c in CATEGORICAL_COLS:
        vc = raw[c].astype(str).value_counts()
        vc = vc[vc >= 30]
        cats[c] = [{"value": k, "count": int(v)} for k, v in vc.items()]
    centres = raw.groupby(raw["police_force"].astype(str))[["latitude", "longitude"]].median()
    med = lambda c: float(raw[c].median())
    return {
        "categories": cats,
        "defaults": {c: cats[c][0]["value"] for c in CATEGORICAL_COLS},
        "force_centres": {k: [float(r.latitude), float(r.longitude)] for k, r in centres.iterrows()},
        "classified_rate": {
            "first": raw.groupby(raw["first_road_class"].astype(str))["is_classified_road"].mean().to_dict(),
            "second": raw.groupby(raw["second_road_class"].astype(str))["is_classified_second_road"].mean().to_dict(),
        },
        "numeric_defaults": {
            "n_vehicles": int(raw["number_of_vehicles"].mode().iloc[0]),
            "min_driver_age": med("min_driver_age"), "max_driver_age": med("max_driver_age"),
            "share_male": 100 * med("share_male_drivers"), "max_vehicle_age": med("max_vehicle_age"),
        },
        "driver_age_bounds": list(DRIVER_AGE_BOUNDS),
        "vehicle_age_max": VEHICLE_AGE_MAX,
        "n_rows": int(len(raw)),
        "years": sorted(int(v) for v in raw["collision_year"].unique()),
        "base_rate": float(y.mean()),
        "n_features": len(FEATURE_COLUMNS),
        "strategy": strategy, "threshold": threshold, "holdout": holdout,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default=str(REPO_ROOT / "data" / "collisions_clean.parquet"))
    p.add_argument("--holdout-csv", default=str(REPO_ROOT / "reports" / "final_results" / "FINAL_all_model_results_holdout.csv"))
    p.add_argument("--strategy", choices=["S0", "S1", "S2", "S3", "S4"])
    p.add_argument("--threshold", type=float)
    args = p.parse_args()
    strategy, threshold = pick_config(args)
    print(f"Final config: xgboost / {strategy} / threshold {threshold:.3f}")

    raw = pd.read_parquet(args.data)
    X = prepare_features(raw)
    y = raw.loc[X.index, TARGET].astype(int)
    X_dev, X_test, y_dev, y_test = train_test_split(X, y, test_size=0.20, stratify=y, random_state=42)

    clf, transform = fit_model("xgboost", strategy, X_dev, y_dev, seed=42)
    pos = list(clf.classes_).index(1)
    probs = clf.predict_proba(transform(X_test))[:, pos]
    pred = (probs >= threshold).astype(int)
    holdout = {
        "roc_auc": float(roc_auc_score(y_test, probs)), "pr_auc": float(average_precision_score(y_test, probs)),
        "precision": float(precision_score(y_test, pred, zero_division=0)),
        "recall": float(recall_score(y_test, pred, zero_division=0)),
        "balanced_acc": float(balanced_accuracy_score(y_test, pred)),
    }
    print("Holdout (compare with the holdout CSV):", {k: round(v, 4) for k, v in holdout.items()})

    # Parity check: raw rows through the dashboard's path must match the training path exactly.
    idx = X_test.sample(min(300, len(X_test)), random_state=0).index
    a = clf.predict_proba(transform(X_test.loc[idx]))[:, pos]
    b = clf.predict_proba(transform(prepare_features(raw.loc[idx])))[:, pos]
    assert np.allclose(a, b), "Dashboard feature path differs from training path"
    print("Parity check passed on", len(idx), "rows")

    ARTIFACT_PATH.parent.mkdir(parents=True, exist_ok=True)
    artifact = {"clf": clf, "transform": transform, "threshold": threshold, "strategy": strategy,
                "model_name": "xgboost", "feature_columns": FEATURE_COLUMNS,
                "exported_at": datetime.now().isoformat(timespec="seconds")}
    with open(ARTIFACT_PATH, "wb") as f:
        cloudpickle.dump(artifact, f)
    META_PATH.write_text(json.dumps(build_meta(raw, y, strategy, threshold, holdout), indent=2))
    print("Wrote", ARTIFACT_PATH, "and", META_PATH)


if __name__ == "__main__":
    main()
