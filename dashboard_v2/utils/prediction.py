"""Score scenarios with the bundled model and the dashboard decision threshold."""
from dataclasses import dataclass

import pandas as pd

from .preprocessing import prepare_features

DASHBOARD_THRESHOLD = 0.50


@dataclass
class Prediction:
    p_severe: float
    p_slight: float
    threshold: float
    is_severe: bool
    features: pd.DataFrame  # exactly what went into the transform

    @property
    def label(self) -> str:
        return "Serious / Fatal" if self.is_severe else "Slight"


def predict(bundle, raw_row: pd.DataFrame) -> Prediction:
    art = bundle.artifact
    clf, transform = art["clf"], art["transform"]
    X = prepare_features(raw_row)
    p = float(clf.predict_proba(transform(X))[:, list(clf.classes_).index(1)][0])
    return Prediction(p, 1 - p, DASHBOARD_THRESHOLD, p >= DASHBOARD_THRESHOLD, X)
