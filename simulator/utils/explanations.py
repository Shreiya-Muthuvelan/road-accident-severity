"""Read-only native TreeSHAP for the exported binary XGBoost model."""
import numpy as np
from scipy.special import expit


def local_contributions(bundle, prediction):
    from xgboost import DMatrix, XGBClassifier

    model = bundle.artifact["clf"]
    transform = bundle.artifact["transform"]
    names = getattr(transform, "feature_groups", None)
    if not isinstance(model, XGBClassifier) or names is None or list(model.classes_) != [0, 1]:
        return None

    booster = model.get_booster()
    encoded = transform(prediction.features)
    if encoded.shape[1] != len(names):
        return None
    best = getattr(model, "best_iteration", None)
    iteration_range = (0, 0) if best is None else (0, best + 1)
    matrix = DMatrix(encoded, missing=model.missing, feature_names=booster.feature_names)
    values = booster.predict(matrix, pred_contribs=True, iteration_range=iteration_range)[0]
    if len(values) != len(names) + 1 or not np.isclose(expit(values.sum()), prediction.p_severe, atol=1e-5):
        return None

    grouped = {}
    for name, value in zip(names, values[:-1]):
        grouped[name] = grouped.get(name, 0.0) + float(value)
    largest = sorted(grouped.items(), key=lambda pair: abs(pair[1]), reverse=True)[:9]
    return largest, float(values[-1])
