"""Scenario -> prediction using the real model, real transform and the tuned threshold."""
from dataclasses import dataclass

import pandas as pd

from .preprocessing import prepare_features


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
    clf, transform, thr = art["clf"], art["transform"], float(art["threshold"])
    X = prepare_features(raw_row)
    p = float(clf.predict_proba(transform(X))[:, list(clf.classes_).index(1)][0])
    return Prediction(p, 1 - p, thr, p >= thr, X)
