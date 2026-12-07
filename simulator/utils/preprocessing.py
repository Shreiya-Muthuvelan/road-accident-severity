"""Raw-scenario -> model-input path. Reuses the project's own engineer_features, so the
dashboard never re-implements feature engineering or encoding (the fitted encoders,
imputer and location encoder live inside the exported `transform`)."""
import numpy as np
import pandas as pd

from train_logreg_imbalance import CATEGORICAL_COLS, NUMERIC_COLS, engineer_features
from location_features import LOC_RAW

FEATURE_COLUMNS = CATEGORICAL_COLS + NUMERIC_COLS + LOC_RAW


def prepare_features(raw: pd.DataFrame) -> pd.DataFrame:
    """Same steps as the training scripts: engineer_features, re-attach lat/long, select columns."""
    df = engineer_features(raw)
    for c in LOC_RAW:
        if c not in df.columns:
            df[c] = raw.loc[df.index, c]
    return df[FEATURE_COLUMNS]


def build_raw_row(s: dict, meta: dict) -> pd.DataFrame:
    """Turn the simulator's inputs into one row in the schema of collisions_clean.parquet."""
    n = int(s["n_vehicles"])
    unknown = bool(s["driver_details_unknown"])
    youngest = float(s["youngest_driver"])
    oldest = youngest if n == 1 else max(float(s["oldest_driver"]), youngest)
    hour = int(s["hour"])

    row = {c: str(s[c]) for c in CATEGORICAL_COLS}
    nan = np.nan
    cls_rate = meta["classified_rate"]
    lat, lon = meta["force_centres"][row["police_force"]]
    row.update(
        number_of_vehicles=n,
        n_vehicles_listed=n,
        has_motorcycle=int(s["has_motorcycle"]),
        has_hgv=int(s["has_hgv"]),
        min_driver_age=nan if unknown else youngest,
        max_driver_age=nan if unknown else oldest,
        mean_driver_age=nan if unknown else (youngest + oldest) / 2,
        share_male_drivers=nan if unknown else float(s["share_male"]) / 100,
        max_vehicle_age=nan if unknown else float(s["max_vehicle_age"]),
        min_driver_age_was_missing=int(unknown),
        max_driver_age_was_missing=int(unknown),
        mean_driver_age_was_missing=int(unknown),
        max_vehicle_age_was_missing=int(unknown),
        share_male_drivers_was_missing=int(unknown),
        is_classified_road=int(cls_rate["first"].get(row["first_road_class"], 0.5) >= 0.5),
        is_classified_second_road=int(cls_rate["second"].get(row["second_road_class"], 0.5) >= 0.5),
        hour=hour,
        hour_sin=float(np.sin(2 * np.pi * hour / 24)),
        hour_cos=float(np.cos(2 * np.pi * hour / 24)),
        latitude=lat,
        longitude=lon,
    )
    return pd.DataFrame([row])
