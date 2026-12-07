"""Human-readable labels for STATS19 codes. Allowed values themselves come from the
cleaned dataset (model_meta.json); this module only names them."""
import calendar

_ROAD_CLASS = {0: "No second road", 1: "Motorway", 2: "A(M)", 3: "A road", 4: "B road", 5: "C road", 6: "Unclassified"}

LABELS = {
    "first_road_class": {k: v for k, v in _ROAD_CLASS.items() if k},
    "second_road_class": _ROAD_CLASS,
    "road_type": {1: "Roundabout", 2: "One-way street", 3: "Dual carriageway", 6: "Single carriageway",
                  7: "Slip road", 12: "One-way / slip road"},
    "junction_detail_historic": {0: "Not at junction", 1: "Roundabout", 2: "Mini-roundabout", 3: "T / staggered junction",
                                 5: "Slip road", 6: "Crossroads", 7: "More than 4 arms", 8: "Private drive",
                                 9: "Other junction"},
    "junction_control": {0: "Not at junction", 1: "Authorised person", 2: "Auto traffic signal", 3: "Stop sign",
                         4: "Give way / uncontrolled"},
    "light_conditions": {1: "Daylight", 4: "Darkness - lights lit", 5: "Darkness - lights unlit",
                         6: "Darkness - no lighting", 7: "Darkness - lighting unknown"},
    "weather_conditions": {1: "Fine, no high winds", 2: "Raining, no high winds", 3: "Snowing, no high winds",
                           4: "Fine, high winds", 5: "Raining, high winds", 6: "Snowing, high winds",
                           7: "Fog or mist", 8: "Other"},
    "road_surface_conditions": {1: "Dry", 2: "Wet or damp", 3: "Snow", 4: "Frost or ice", 5: "Flood (over 3cm)",
                                6: "Oil or diesel", 7: "Mud"},
    "urban_or_rural_area": {1: "Urban", 2: "Rural", 3: "Unallocated"},
    "day_of_week": {1: "Sunday", 2: "Monday", 3: "Tuesday", 4: "Wednesday", 5: "Thursday", 6: "Friday", 7: "Saturday"},
    "trunk_road_flag": {1: "Trunk road", 2: "Non-trunk road"},
    "pedestrian_crossing_human_control_historic": {0: "None within 50m", 1: "School crossing patrol",
                                                   2: "Other authorised person"},
    "pedestrian_crossing_physical_facilities_historic": {0: "None within 50m", 1: "Zebra", 4: "Pelican / puffin / toucan",
                                                         5: "Pedestrian phase at signal junction", 7: "Footbridge or subway",
                                                         8: "Central refuge"},
    "special_conditions_at_site": {0: "None", 1: "Signals out", 2: "Signals part defective",
                                   3: "Sign / marking defective", 4: "Roadworks", 5: "Road surface defective",
                                   6: "Oil or diesel", 7: "Mud"},
    "carriageway_hazards_historic": {0: "None", 1: "Vehicle load on road", 2: "Other object on road",
                                     3: "Previous accident", 4: "Dog on road", 5: "Other animal on road",
                                     6: "Pedestrian in carriageway", 7: "Animal in carriageway"},
    "month": {i: calendar.month_name[i] for i in range(1, 13)},
    "police_force": {1: "Metropolitan Police", 3: "Cumbria", 4: "Lancashire", 5: "Merseyside", 6: "Greater Manchester",
                     7: "Cheshire", 10: "Northumbria", 11: "Durham", 12: "North Yorkshire", 13: "West Yorkshire",
                     14: "South Yorkshire", 16: "Humberside", 17: "Cleveland", 20: "Lincolnshire",
                     21: "Nottinghamshire", 22: "Staffordshire", 23: "West Midlands"},
}


def _num(v):
    try:
        f = float(v)
        return int(f) if f == int(f) else f
    except (TypeError, ValueError):
        return None


def label_for(col: str, value: str) -> str:
    if value == "Missing":
        return "Not recorded"
    n = _num(value)
    if n is None:
        return str(value)
    if col == "speed_limit":
        return f"{n} mph"
    if col == "police_force":
        return LABELS["police_force"].get(n, f"Police force {n}")
    return LABELS.get(col, {}).get(n, f"Code {n}")


def ordered_options(col: str, meta: dict) -> list:
    """Values seen in the training data (>=30 rows), ordered by code, 'Missing' last."""
    vals = [d["value"] for d in meta["categories"][col]]
    return sorted(vals, key=lambda v: (v == "Missing", _num(v) if _num(v) is not None else 1e9))
