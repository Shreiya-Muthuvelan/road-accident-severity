"""Loads the exported (model, transform, threshold) artefact and its metadata."""
import json
import logging
from dataclasses import dataclass

import cloudpickle
import streamlit as st

from . import ARTIFACT_PATH, META_PATH

logger = logging.getLogger(__name__)


@dataclass
class Bundle:
    artifact: dict
    meta: dict


@st.cache_resource(show_spinner="Loading model...")
def _load() -> Bundle:
    with open(ARTIFACT_PATH, "rb") as f:
        artifact = cloudpickle.load(f)
    with open(META_PATH) as f:
        meta = json.load(f)
    return Bundle(artifact, meta)


def require_bundle() -> Bundle:
    if not (ARTIFACT_PATH.exists() and META_PATH.exists()):
        st.error(
            "Model artefact not found. Export it once from the repository root with "
            "`python dashboard_v2/export_model.py`, then reload this page."
        )
        st.stop()
    try:
        return _load()
    except Exception:
        logger.exception("RoadSense model bundle could not be loaded")
        st.error("RoadSense AI could not load the bundled model. Check the model files and installed dashboard dependencies.")
        st.stop()
