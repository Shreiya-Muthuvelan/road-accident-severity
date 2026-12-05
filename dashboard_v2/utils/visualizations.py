import plotly.graph_objects as go

NAVY, SLATE, MUTED = "#0F1B2D", "#475569", "#94A3B8"
SEVERE, SLIGHT, ACCENT = "#C2410C", "#0F766E", "#2563EB"
FONT = "Inter, Segoe UI, sans-serif"


def probability_gauge(p: float, threshold: float) -> go.Figure:
    t = threshold * 100
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=p * 100,
        number={"suffix": "%", "valueformat": ".1f", "font": {"size": 44, "color": NAVY}},
        title={"text": "Predicted probability of Serious / Fatal", "font": {"size": 14, "color": SLATE}},
        gauge={
            "axis": {"range": [0, 100], "tickcolor": MUTED, "ticksuffix": "%"},
            "bar": {"color": SEVERE if p >= threshold else SLIGHT, "thickness": 0.28},
            "bgcolor": "white", "borderwidth": 0,
            "steps": [{"range": [0, t], "color": "#E3F1EE"}, {"range": [t, 100], "color": "#FBE9DF"}],
            "threshold": {"line": {"color": NAVY, "width": 4}, "thickness": 0.85, "value": t},
        },
    ))
    fig.update_layout(height=280, margin=dict(l=24, r=24, t=60, b=8),
                      paper_bgcolor="rgba(0,0,0,0)", font_family=FONT)
    return fig


def context_bar(p: float, base_rate: float, threshold: float) -> go.Figure:
    names = ["This scenario", "Training base rate", "Decision threshold"]
    vals = [p * 100, base_rate * 100, threshold * 100]
    fig = go.Figure(go.Bar(
        x=vals, y=names, orientation="h", marker_color=[SEVERE if p >= threshold else SLIGHT, MUTED, NAVY],
        text=[f"{v:.1f}%" for v in vals], textposition="outside", cliponaxis=False,
    ))
    fig.update_xaxes(range=[0, max(100, max(vals) * 1.1)], ticksuffix="%", gridcolor="#E2E8F0")
    fig.update_yaxes(autorange="reversed")
    fig.update_layout(height=200, margin=dict(l=8, r=40, t=8, b=8), plot_bgcolor="rgba(0,0,0,0)",
                      paper_bgcolor="rgba(0,0,0,0)", font_family=FONT, font_color=SLATE)
    return fig
