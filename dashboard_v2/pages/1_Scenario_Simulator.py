import streamlit as st

from utils.model_loader import require_bundle
from utils.labels import label_for, ordered_options
from utils.preprocessing import build_raw_row
from utils.prediction import predict
from utils.theme import inject_css, metric_card, page_header
from utils.visualizations import SEVERE, SLIGHT, context_bar, probability_gauge

st.set_page_config(page_title="Scenario Simulator | Road Accident Severity", layout="wide")
inject_css()
bundle = require_bundle()
meta, art = bundle.meta, bundle.artifact
nd = meta["numeric_defaults"]

page_header("Scenario Simulator",
            "Configure a hypothetical collision and see how the model classifies it: Slight vs Serious / Fatal.")
st.markdown(
    f'<div class="strip">Model: {art["model_name"].upper()} &middot; imbalance strategy {art["strategy"]} '
    f'&middot; decision threshold {art["threshold"]:.2f} &middot; fitted on the 80% development split</div>',
    unsafe_allow_html=True,
)

s = dict(meta["defaults"])  # features outside the top 15 stay at training-data defaults
s.update(hour=12, youngest_driver=int(nd["min_driver_age"]), oldest_driver=int(nd["max_driver_age"]),
         max_vehicle_age=int(nd["max_vehicle_age"]), share_male=int(round(nd["share_male"])),
         n_vehicles=int(nd["n_vehicles"]), has_motorcycle=False, has_hgv=False, driver_details_unknown=False)


def cat(col, title):
    opts = ordered_options(col, meta)
    s[col] = st.select_slider(title, options=opts, value=meta["defaults"][col],
                              format_func=lambda v, c=col: label_for(c, v), key=f"sim_{col}")


def yn(key, title):
    s[key] = st.select_slider(title, options=["No", "Yes"], key=f"sim_{key}") == "Yes"


form_col, result_col = st.columns([1.15, 1], gap="large")

with form_col:
    with st.form("scenario"):
        yn("has_motorcycle", "Motorcycle involved")
        s["driver_details_unknown"] = st.select_slider(
            "Driver / vehicle details", options=["Recorded", "Not recorded"], key="sim_details") == "Not recorded"
        cat("junction_detail_historic", "Junction layout")
        cat("speed_limit", "Speed limit")
        cat("road_surface_conditions", "Road surface")
        s["share_male"] = st.slider("Male drivers (%)", 0, 100, s["share_male"], step=5)
        cat("light_conditions", "Light conditions")
        lo, hi = meta["driver_age_bounds"]
        age = st.slider("Mean driver age", lo, hi, (s["youngest_driver"] + s["oldest_driver"]) // 2)
        s["youngest_driver"] = s["oldest_driver"] = age
        cat("road_type", "Road type")
        yn("has_hgv", "Heavy goods vehicle involved")
        #cat("police_force", "Police force area")
        cat("pedestrian_crossing_physical_facilities_historic", "Pedestrian crossing facilities")
        cat("weather_conditions", "Weather")
        s["n_vehicles"] = st.slider("Vehicles involved", 1, 8, s["n_vehicles"])
        submitted = st.form_submit_button("Predict", type="primary", use_container_width=True)

if submitted:
    st.session_state["sim_pred"] = predict(bundle, build_raw_row(s, meta))

with result_col:
    pred = st.session_state.get("sim_pred")
    if pred is None:
        st.markdown('<div class="panel">Set up a scenario on the left and press <b>Predict</b>.</div>',
                    unsafe_allow_html=True)
    else:
        color = SEVERE if pred.is_severe else SLIGHT
        c1, c2 = st.columns(2)
        with c1:
            metric_card("Predicted class", pred.label, "P(Serious / Fatal) >= threshold" if pred.is_severe
                        else "P(Serious / Fatal) < threshold", color)
            metric_card("P(Slight)", f"{pred.p_slight:.1%}", "from predict_proba")
        with c2:
            metric_card("P(Serious / Fatal)", f"{pred.p_severe:.1%}", "from predict_proba")
            metric_card("Threshold used", f"{pred.threshold:.2f}", "selected during tuning")
        st.plotly_chart(probability_gauge(pred.p_severe, pred.threshold), use_container_width=True)
        st.plotly_chart(context_bar(pred.p_severe, meta["base_rate"], pred.threshold), use_container_width=True)
        st.markdown(
            '<div class="note"><b>This is a model prediction, not a real-world risk estimate.</b> '
            'The model was trained only on collisions that were recorded (DfT STATS19), so it estimates how '
            'severe such a collision tends to be given the inputs, not how likely a collision is. '
            'The result reflects statistical associations in past data and is not a causal effect.</div>',
            unsafe_allow_html=True)
        with st.expander("Features passed to the model"):
            st.dataframe(pred.features.T.rename(columns={pred.features.index[0]: "value"}).astype(str),
                         use_container_width=True)
