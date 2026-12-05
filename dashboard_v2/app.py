import streamlit as st

from utils.cockpit_component import render_cockpit
from utils.model_loader import require_bundle
from utils import DASH_ROOT
from views.home import render_home

st.set_page_config(page_title="RoadSense AI", layout="wide")

pages = {
    "Overview": st.Page(render_home, title="Overview", default=True),
    "Simulator": st.Page("views/simulator.py", title="Simulator", url_path="Scenario_Simulator"),
}
page = st.navigation(list(pages.values()), position="hidden")
active = next(name for name, destination in pages.items() if destination is page)

styles = (DASH_ROOT / "utils" / "cockpit.css").read_text(encoding="utf-8")
st.html(f"<style>{styles}</style>" + """
<style>
.stApp, [data-testid="stAppViewContainer"] {background:#101f1c}
[data-testid="stHeader"] {display:none}
main [data-testid="stMainBlockContainer"] {max-width:1320px; padding:0 0 24px}
.st-key-roadsense_page_content {max-width:850px; width:100%; margin-inline:auto; padding:0 24px}
.st-key-roadsense_page_content:has(.roadsense-overview) {max-width:1320px}
@media (max-width:500px) {
    .st-key-roadsense_page_content:has(.roadsense-overview) {padding-inline:12px}
}
</style>
""")
render_cockpit(active, pages, require_bundle())
with st.container(key="roadsense_page_content"):
    page.run()
