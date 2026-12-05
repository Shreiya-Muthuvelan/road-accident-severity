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

s = {}


def cat(col, title, help=None):
    opts = ordered_options(col, meta)
    s[col] = st.selectbox(title, opts, index=opts.index(meta["defaults"][col]),
                          format_func=lambda v, c=col: label_for(c, v), key=f"sim_{col}", help=help)


form_col, result_col = st.columns([1.15, 1], gap="large")

with form_col:
    with st.form("scenario"):
        t_road, t_cond, t_time, t_veh, t_adv = st.tabs(
            ["Road & location", "Conditions", "Time", "Vehicles & drivers", "Advanced"])
        with t_road:
            a, b = st.columns(2)
            with a:
                cat("police_force", "Police force area",
                    "Location enters the model through the centre of this force's recorded collisions.")
                cat("urban_or_rural_area", "Area type")
                cat("first_road_class", "Road class")
                cat("road_type", "Road type")
            with b:
                cat("speed_limit", "Speed limit")
                cat("junction_detail_historic", "Junction layout")
                cat("junction_control", "Junction control")
        with t_cond:
            cat("light_conditions", "Light conditions")
            cat("weather_conditions", "Weather")
            cat("road_surface_conditions", "Road surface")
        with t_time:
            s["hour"] = st.slider("Hour of day", 0, 23, 12, format="%d:00")
            a, b = st.columns(2)
            with a:
                cat("day_of_week", "Day of week")
            with b:
                cat("month", "Month")
        with t_veh:
            a, b = st.columns(2)
            with a:
                s["n_vehicles"] = st.slider("Vehicles involved", 1, 8, int(nd["n_vehicles"]))
                s["has_motorcycle"] = st.toggle("Motorcycle involved", False)
                s["has_hgv"] = st.toggle("Heavy goods vehicle involved", False)
            with b:
                lo, hi = meta["driver_age_bounds"]
                s["youngest_driver"] = st.slider("Youngest driver age", lo, hi, int(nd["min_driver_age"]))
                s["oldest_driver"] = st.slider("Oldest driver age", lo, hi, int(nd["max_driver_age"]),
                                               help="Ignored for single-vehicle scenarios.")
                s["share_male"] = st.slider("Male drivers (%)", 0, 100, int(round(nd["share_male"])), step=5)
                s["max_vehicle_age"] = st.slider("Oldest vehicle age (years)", 0, meta["vehicle_age_max"],
                                                 int(nd["max_vehicle_age"]))
            s["driver_details_unknown"] = st.checkbox(
                "Driver / vehicle details not recorded",
                help="Sets driver and vehicle ages and sex to missing and raises the model's missing-value flags.")
        with t_adv:
            st.caption("Defaults are the most common values in the training data.")
            a, b = st.columns(2)
            with a:
                cat("second_road_class", "Second road class")
                cat("trunk_road_flag", "Trunk road")
                cat("special_conditions_at_site", "Special conditions at site")
            with b:
                cat("pedestrian_crossing_human_control_historic", "Crossing: human control")
                cat("pedestrian_crossing_physical_facilities_historic", "Crossing: physical facilities")
                cat("carriageway_hazards_historic", "Carriageway hazards")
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
