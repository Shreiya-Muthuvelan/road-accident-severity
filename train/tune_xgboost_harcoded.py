"""XGBoost hyperparameter tuning (random search + stratified CV + untouched holdout).

Protocol (matches train_combination.py)
---------------------------------------
1. Stratified 20% holdout split off first (random_state=42), untouched until the end.
2. On the 80% development set, stratified 5-fold CV is run for N randomly sampled
   hyperparameter configurations. The LocationEncoder / OneHot / imputer are fitted
   on each fold's training slice only. Because preprocessing does not depend on the
   hyperparameters, it is computed ONCE per fold and reused for every configuration
   (this makes the search much faster).
3. For each config, every threshold is scored; the (config, threshold) pair with the
   best mean CV score (default: balanced accuracy) is selected.
4. The winner is refit on the full 80% and scored once on the 20% holdout.

Imbalance handling is part of the search:
  - `scale_pos_weight` (1.0 = S0 / no handling; >1 = S1-style class weighting)
  - `smote_ratio` (0.0 = no resampling; 0.5/0.75/1.0 = SMOTENC minority:majority ratio)
When smote_ratio > 0, scale_pos_weight is forced to 1.0 (resampling and weighting are
not stacked). SMOTENC is fitted on each training fold only; it never touches validation
or holdout rows.

Place in train/ beside train_logreg_imbalance.py and location_features.py.

Example (from repo root):
    python train/tune_xgboost.py --n-iter 60 --out reports_uk_stats19/xgboost_tuning_results/xgb_tuning.csv
    python train/tune_xgboost.py --n-iter 5 --quick      # smoke test
"""
import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score,
    confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder
from imblearn.over_sampling import SMOTENC
from xgboost import XGBClassifier

from train_logreg_imbalance import CATEGORICAL_COLS, NUMERIC_COLS, engineer_features
from location_features import LocationEncoder, LOC_RAW, LOC_TE

NUM_ALL = NUMERIC_COLS + LOC_RAW + LOC_TE
LOG = logging.getLogger(__name__)
METRIC_COLS = ["precision", "recall", "accuracy", "balanced_acc", "f1_score",
               "roc_auc", "pr_auc", "tp", "tn", "fp", "fn"]

# ---------------------------------------------------------------------------
# Search space (sampled randomly; edit freely)
# ---------------------------------------------------------------------------
SEARCH_SPACE = {
    "n_estimators":     [200, 300, 450, 600, 800, 1000],
    "learning_rate":    [0.01, 0.02, 0.035, 0.05, 0.075, 0.1],
    "max_depth":        [3, 4, 5, 6, 7, 8, 10],
    "min_child_weight": [1, 3, 5, 7, 10, 20],
    "gamma":            [0.0, 0.1, 0.5, 1.0, 2.0],
    "subsample":        [0.6, 0.7, 0.8, 0.85, 0.9, 1.0],
    "colsample_bytree": [0.5, 0.6, 0.7, 0.85, 1.0],
    "reg_lambda":       [0.5, 1.0, 2.0, 4.0, 8.0, 16.0],
    "reg_alpha":        [0.0, 0.1, 0.5, 1.0, 2.0, 5.0],
    #"scale_pos_weight": [1.0, 1.5, 2.0, 3.0],   # 1.0 = no class weighting
    #"smote_ratio":      [0.0, 0.5, 0.75, 1.0],  # SMOTENC minority:majority ratio; 0.0 = no SMOTENC
}

# Always include the current hand-picked config as a reference point.
BASELINE_CONFIG = {
    "n_estimators": 450, "learning_rate": 0.035, "max_depth": 5,
    "min_child_weight": 5, "gamma": 0.0, "subsample": 0.85,
    "colsample_bytree": 0.85, "reg_lambda": 4.0, "reg_alpha": 0.5,
    "scale_pos_weight": 1.0, "smote_ratio": 0.0,
}


def sample_configs(n_iter, seed):
    rng = np.random.default_rng(seed)
    configs, seen = [dict(BASELINE_CONFIG)], {json.dumps(BASELINE_CONFIG, sort_keys=True)}
    attempts = 0
    while len(configs) < n_iter and attempts < n_iter * 50:
        attempts += 1
        cfg = {k: v[rng.integers(len(v))] for k, v in SEARCH_SPACE.items()}
        # Cheap guard: very low learning rate with few trees underfits badly
        if cfg["learning_rate"] <= 0.02 and cfg["n_estimators"] < 400:
            continue
        # SMOTENC already rebalances the training set; stacking class weights on top
        # double-counts (S3 collapsed into S2 for the same reason), so keep them separate.
        if cfg["smote_ratio"] > 0:
            cfg["scale_pos_weight"] = 1.0
        key = json.dumps(cfg, sort_keys=True, default=float)
        if key not in seen:
            seen.add(key)
            configs.append(cfg)
    return configs


INT_PARAMS = {"n_estimators", "max_depth"}


def to_native(cfg):
    out = {}
    for k, v in cfg.items():
        out[k] = int(v) if k in INT_PARAMS else float(v) if isinstance(v, (np.integer, np.floating)) else v
    return out


def make_xgb(cfg, seed):
    params = {k: v for k, v in to_native(cfg).items() if k != "smote_ratio"}  # not an XGB param
    return XGBClassifier(
        objective="binary:logistic", eval_metric="logloss", tree_method="hist",
        random_state=seed, n_jobs=-1, **params,
    )


# ---------------------------------------------------------------------------
# Preprocessing (fit on training slice only)
# ---------------------------------------------------------------------------
def preprocess(X_fit, y_fit, X_eval_list, seed, ratios):
    """Fit location encoder + ordinal/imputer on X_fit once, then for each SMOTENC ratio
    resample the training slice (ratio 0.0 = no resampling) and fit the one-hot stage.

    Returns {ratio: (A_train, y_train, [A_eval, ...])}. Resampling only ever touches the
    training slice; eval frames are transformed, never resampled.
    """
    n_cat = len(CATEGORICAL_COLS)
    loc = LocationEncoder(seed=seed)
    X_fit_loc = loc.fit_transform(X_fit, y_fit)
    pre = ColumnTransformer([
        ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), CATEGORICAL_COLS),
        ("num", SimpleImputer(strategy="median", keep_empty_features=True), NUM_ALL),
    ])
    X_ord = pre.fit_transform(X_fit_loc)
    E_ord = [pre.transform(loc.transform(X)) for X in X_eval_list]

    out = {}
    for r in ratios:
        if r > 0:
            sampler = SMOTENC(categorical_features=list(range(n_cat)),
                              sampling_strategy=float(r), random_state=seed)
            X_res, y_res = sampler.fit_resample(X_ord, y_fit)
        else:
            X_res, y_res = X_ord, y_fit
        post = ColumnTransformer([
            ("cat", OneHotEncoder(handle_unknown="ignore"), list(range(n_cat))),
            ("num", "passthrough", list(range(n_cat, n_cat + len(NUM_ALL)))),
        ])
        A_res = post.fit_transform(X_res)
        out[float(r)] = (A_res, np.asarray(y_res), [post.transform(E) for E in E_ord])
    return out


def compute_metrics(y_true, probs, threshold):
    probs = np.asarray(probs)
    pred = (probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred, zero_division=0),
        "accuracy": accuracy_score(y_true, pred),
        "balanced_acc": balanced_accuracy_score(y_true, pred),
        "f1_score": f1_score(y_true, pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, probs),
        "pr_auc": average_precision_score(y_true, probs),
        "tp": int(tp), "tn": int(tn), "fp": int(fp), "fn": int(fn),
    }


def main():
    root = Path(__file__).resolve().parent.parent
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--in", dest="input_path", default=str(root / "data" / "collisions_clean.parquet"))
    p.add_argument("--target", choices=["target_severe_fatal", "target_fatal_only"], default="target_severe_fatal")
    p.add_argument("--out", default=str(root / "reports_uk_stats19" / "xgboost_tuning_results" / "xgb_tuning.csv"),
                   help="Base path; writes <stem>.csv (per fold), <stem>_cv_summary.csv, "
                        "<stem>_holdout.csv, <stem>_best_params.json")
    p.add_argument("--n-iter", type=int, default=50, help="Number of hyperparameter configs to try")
    p.add_argument("--n-splits", type=int, default=5)
    p.add_argument("--thresholds", nargs="+", type=float,
                   default=[0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60])
    p.add_argument("--select-by", choices=["balanced_acc", "f1_score", "pr_auc", "roc_auc"],
                   default="balanced_acc",
                   help="Metric for choosing the winner (pr_auc/roc_auc ignore the threshold)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--quick", action="store_true", help="3 folds; debugging only, NOT reportable")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    if args.quick:
        args.n_splits = 3
        LOG.warning("Quick mode is for debugging, not reporting")
    if any(not (0 < t < 1) for t in args.thresholds):
        p.error("All thresholds must be strictly between 0 and 1")
    thresholds = sorted(set(args.thresholds))

    # ---- data (same recipe as train_combination.py) ----
    raw = pd.read_parquet(args.input_path)
    df = engineer_features(raw)
    df[LOC_RAW] = raw.loc[df.index, LOC_RAW]
    X = df[CATEGORICAL_COLS + NUMERIC_COLS + LOC_RAW]
    y = df[args.target].astype(int)
    X_dev, X_test, y_dev, y_test = train_test_split(X, y, test_size=0.20, stratify=y, random_state=42)
    LOG.info("Dev rows: %d | holdout rows: %d | positive share %.4f", len(y_dev), len(y_test), y.mean())

    # ---- sample configs, then preprocess/resample each fold once per SMOTENC ratio ----
    configs = sample_configs(args.n_iter, args.seed)
    ratios = sorted({float(c["smote_ratio"]) for c in configs})
    LOG.info("SMOTENC ratios in play: %s", ratios)

    cv = StratifiedKFold(n_splits=args.n_splits, shuffle=True, random_state=42)
    folds = []
    for fold, (tr, va) in enumerate(cv.split(X_dev, y_dev), start=1):
        per_ratio = preprocess(X_dev.iloc[tr], y_dev.iloc[tr], [X_dev.iloc[va]], seed=999 + fold, ratios=ratios)
        folds.append((fold, per_ratio, y_dev.iloc[va].to_numpy()))
        LOG.info("Preprocessed fold %d/%d (%d features)", fold, args.n_splits,
                 per_ratio[ratios[0]][0].shape[1])

    # ---- random search ----
    LOG.info("Evaluating %d configurations x %d folds", len(configs), args.n_splits)
    rows, t0 = [], time.time()
    for ci, cfg in enumerate(configs):
        for fold, per_ratio, y_val in folds:
            A_fit, y_fit, (A_val,) = per_ratio[float(cfg["smote_ratio"])]
            clf = make_xgb(cfg, seed=999 + fold)
            clf.fit(A_fit, y_fit)
            probs = clf.predict_proba(A_val)[:, list(clf.classes_).index(1)]
            for t in thresholds:
                rows.append({"config_id": ci, "fold": fold, "threshold": t,
                             **to_native(cfg), **compute_metrics(y_val, probs, t)})
        done = ci + 1
        eta = (time.time() - t0) / done * (len(configs) - done) / 60
        last = pd.DataFrame(rows[-len(thresholds) * len(folds):])
        LOG.info("[%d/%d] mean PR-AUC %.4f | ROC-AUC %.4f | ETA %.1f min",
                 done, len(configs), last["pr_auc"].mean(), last["roc_auc"].mean(), eta)

    cv_results = pd.DataFrame(rows)
    param_cols = list(SEARCH_SPACE)
    cv_summary = (cv_results.groupby(["config_id"] + param_cols + ["threshold"], as_index=False)[METRIC_COLS]
                  .mean())

    # ---- selection (development CV only) ----
    ranked = cv_summary.sort_values(
        [args.select_by, "pr_auc", "f1_score", "recall", "threshold"],
        ascending=[False, False, False, False, True], kind="stable")
    best = ranked.iloc[0]
    best_cfg = {k: best[k] for k in param_cols}
    best_threshold = float(best["threshold"])

    # Best threshold per config (one row per config) for a readable leaderboard
    leaderboard = ranked.drop_duplicates("config_id").head(15)
    base_rows = cv_summary[cv_summary["config_id"] == 0].sort_values(args.select_by, ascending=False).iloc[0]

    print(f"\nTOP 15 CONFIGS (by CV {args.select_by}, each at its best threshold):")
    show = ["config_id", "threshold", "balanced_acc", "f1_score", "recall", "precision", "roc_auc", "pr_auc"] + param_cols
    print(leaderboard[show].round(4).to_string(index=False))
    print(f"\nBASELINE (your current params) CV {args.select_by}: {base_rows[args.select_by]:.4f} "
          f"(ROC-AUC {base_rows['roc_auc']:.4f}, PR-AUC {base_rows['pr_auc']:.4f})")
    print(f"BEST CONFIG   CV {args.select_by}: {best[args.select_by]:.4f} "
          f"(ROC-AUC {best['roc_auc']:.4f}, PR-AUC {best['pr_auc']:.4f}) @ threshold {best_threshold}")

    # ---- refit on full dev, score holdout once ----
    best_ratio = float(best_cfg["smote_ratio"])
    dev = preprocess(X_dev, y_dev, [X_test], seed=42, ratios=sorted({best_ratio, 0.0}))
    A_dev, y_dev_res, (A_test,) = dev[best_ratio]
    clf = make_xgb(best_cfg, seed=42)
    clf.fit(A_dev, y_dev_res)
    probs = clf.predict_proba(A_test)[:, list(clf.classes_).index(1)]
    holdout = pd.DataFrame([{
        "model": "xgboost_tuned", "threshold": best_threshold,
        f"cv_{args.select_by}": best[args.select_by],
        **to_native(best_cfg), **compute_metrics(y_test, probs, best_threshold),
    }])
    # Also score the untuned baseline on holdout for a like-for-like comparison
    A_dev_b, y_dev_b, (A_test_b,) = dev[0.0]   # baseline = no SMOTENC
    clf_b = make_xgb(BASELINE_CONFIG, seed=42)
    clf_b.fit(A_dev_b, y_dev_b)
    probs_b = clf_b.predict_proba(A_test_b)[:, list(clf_b.classes_).index(1)]
    b_thr = float(base_rows["threshold"])
    holdout_b = pd.DataFrame([{
        "model": "xgboost_baseline", "threshold": b_thr,
        f"cv_{args.select_by}": base_rows[args.select_by],
        **BASELINE_CONFIG, **compute_metrics(y_test, probs_b, b_thr),
    }])
    holdout = pd.concat([holdout, holdout_b], ignore_index=True)

    print("\nFINAL UNTOUCHED 20% HOLDOUT (scored once):")
    print(holdout.drop(columns=param_cols).round(4).to_string(index=False))

    # ---- save ----
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv_results.to_csv(out, index=False)
    cv_summary.to_csv(out.with_name(out.stem + "_cv_summary.csv"), index=False)
    holdout.to_csv(out.with_name(out.stem + "_holdout.csv"), index=False)
    with open(out.with_name(out.stem + "_best_params.json"), "w") as f:
        json.dump({"params": to_native(best_cfg), "threshold": best_threshold,
                   "selected_by": args.select_by}, f, indent=2)
    print(f"\nSaved results to {out.parent}")


if __name__ == "__main__":
    main()
