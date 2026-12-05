"""Loads the exported (model, transform, threshold) artefact and its metadata."""
import json
from dataclasses import dataclass

import cloudpickle
import streamlit as st

from . import ARTIFACT_PATH, META_PATH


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
            "`python dashboard/export_model.py`, then reload this page."
        )
        st.stop()
    return _load()
