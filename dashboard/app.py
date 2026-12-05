import streamlit as st

from utils.model_loader import require_bundle
from utils.theme import inject_css, metric_card, page_header

st.set_page_config(page_title="Road Accident Severity Prediction", layout="wide")
inject_css()
bundle = require_bundle()
meta, art = bundle.meta, bundle.artifact

page_header("Road Accident Severity Prediction",
            "Predicting whether a UK road collision is Slight or Serious / Fatal from its recorded circumstances.")

st.markdown("##### Dataset")
c = st.columns(4)
with c[0]: metric_card("Collisions", f"{meta['n_rows']:,}", "one row per collision")
with c[1]: metric_card("Years", f"{meta['years'][0]}-{meta['years'][-1]}", "DfT STATS19")
with c[2]: metric_card("Serious / Fatal share", f"{meta['base_rate']:.1%}", "target_severe_fatal = 1")
with c[3]: metric_card("Model inputs", str(meta["n_features"]), "after feature engineering")

st.markdown("##### Model")
h = meta["holdout"]
c = st.columns(4)
with c[0]: metric_card("Algorithm", art["model_name"].upper(), f"imbalance strategy {art['strategy']}")
with c[1]: metric_card("Threshold", f"{art['threshold']:.2f}", "selected by CV balanced accuracy")
with c[2]: metric_card("Holdout ROC-AUC", f"{h['roc_auc']:.3f}", f"PR-AUC {h['pr_auc']:.3f}")
with c[3]: metric_card("Holdout recall", f"{h['recall']:.2f}", f"precision {h['precision']:.2f}")

st.markdown("##### Sections")
st.page_link("pages/1_Scenario_Simulator.py", label="Scenario Simulator: configure a collision and get a prediction")
st.caption("What-if comparison, model explainability and dataset insights are planned next.")
