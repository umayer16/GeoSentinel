"""
GeoSentinel — Main Dashboard
=============================
Run with:  python app.py
Opens at:  http://localhost:8050

Features:
  - Interactive 3D globe with live disaster events
  - Aftershock projection rings for M5.5+ earthquakes
  - Risk leaderboard sidebar (top 15 events)
  - Event type filter chips + magnitude slider
  - Stats bar (total events, highest magnitude, etc.)
  - Timeline playback — scrub through past 30 days
  - Regional heatmap — choropleth risk density overlay
  - PDF export button
"""

import logging
import threading
from datetime import datetime, timezone, timedelta
from typing import Any

import pandas as pd
import numpy as np
import plotly.graph_objects as go
import dash
from dash import dcc, html, Input, Output, State, callback_context
import dash_bootstrap_components as dbc

import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data.fetcher import fetch_all
from models.risk_engine import (
    compute_risk_scores, top_risk_events,
    aftershock_zone_radius_km, regional_risk_summary,
)
from components.pdf_report import generate_pdf

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────
#  GLOBAL DATA CACHE
# ─────────────────────────────────────────────

_cache = {"df": pd.DataFrame(), "last_updated": None}
_lock  = threading.Lock()

def get_data(usgs_range="all_week", force=False) -> pd.DataFrame:
    with _lock:
        age = None
        if _cache["last_updated"]:
            age = (datetime.now(timezone.utc) - _cache["last_updated"]).seconds
        if force or _cache["df"].empty or (age and age > 600):
            logger.info("Fetching fresh data...")
            raw = fetch_all(usgs_range=usgs_range, eonet_days=30)
            _cache["df"] = compute_risk_scores(raw)
            _cache["last_updated"] = datetime.now(timezone.utc)
        return _cache["df"].copy()


# ─────────────────────────────────────────────
#  CONSTANTS
# ─────────────────────────────────────────────

RISK_COLORS = {
    "LOW":      "#4caf50",
    "MODERATE": "#ffeb3b",
    "HIGH":     "#ff9800",
    "CRITICAL": "#f44336",
}

CATEGORY_SYMBOLS = {
    "earthquakes":  "circle",
    "wildfires":    "square",
    "volcanoes":    "diamond",
    "floods":       "triangle-up",
    "severeStorms": "star",
    "landslides":   "cross",
}


# ─────────────────────────────────────────────
#  GLOBE BUILDER
# ─────────────────────────────────────────────

def build_globe(df, selected_categories, min_mag,
                highlight_id=None, show_aftershock=True,
                show_heatmap=False, timeline_cutoff=None) -> go.Figure:

    fig = go.Figure()

    if df.empty:
        fig.update_layout(_globe_layout("No data loaded"))
        return fig

    # Timeline filter: only show events up to the scrubbed timestamp
    if timeline_cutoff is not None:
        cutoff_dt = datetime.fromtimestamp(timeline_cutoff, tz=timezone.utc)
        df = df[df["time"].apply(
            lambda t: t.replace(tzinfo=timezone.utc) if t.tzinfo is None else t
        ) <= cutoff_dt]

    # Category + magnitude filter
    mask = pd.Series([True] * len(df), index=df.index)
    if selected_categories:
        mask &= df["category"].isin(selected_categories)
    mask &= (df["magnitude"] >= min_mag) | (df["category"] != "earthquakes")
    filtered = df[mask]

    # ── Regional heatmap layer ────────────────────────────────────
    if show_heatmap and not filtered.empty:
        summary = regional_risk_summary(filtered)
        if not summary.empty:
            fig.add_trace(go.Choropleth(
                locations=None,   # we use lat/lon directly via scattergeo density
            ))
            # Use a densitymapbox-style approach via Scattergeo with large semi-
            # transparent markers to simulate a heatmap on the globe
            fig.add_trace(go.Scattergeo(
                lat=summary["lat_bin"].tolist(),
                lon=summary["lon_bin"].tolist(),
                mode="markers",
                marker=dict(
                    size=(summary["mean_risk"].clip(5, 100) * 0.55 + 8).tolist(),
                    color=summary["max_risk"].tolist(),
                    colorscale=[
                        [0.0,  "rgba(76,175,80,0)"],
                        [0.25, "rgba(76,175,80,0.25)"],
                        [0.50, "rgba(255,152,0,0.35)"],
                        [0.75, "rgba(244,67,54,0.45)"],
                        [1.0,  "rgba(156,39,176,0.60)"],
                    ],
                    cmin=0, cmax=100,
                    colorbar=dict(
                        title=dict(text="Risk", font=dict(color="#8b949e",
                                   size=10, family="monospace")),
                        tickfont=dict(color="#8b949e", size=9, family="monospace"),
                        bgcolor="rgba(13,17,23,0.8)",
                        bordercolor="#30363d",
                        thickness=12,
                        len=0.5,
                        x=0.01,
                    ),
                    opacity=1.0,
                    symbol="square",
                ),
                text=[
                    f"Region: {r.lat_bin:.0f}N {r.lon_bin:.0f}E<br>"
                    f"Events: {r.event_count}<br>"
                    f"Max Risk: {r.max_risk:.0f}/100<br>"
                    f"Mean Risk: {r.mean_risk:.0f}/100"
                    for _, r in summary.iterrows()
                ],
                hovertemplate="%{text}<extra>Risk Grid</extra>",
                showlegend=True,
                name="Risk Heatmap",
            ))

    if filtered.empty:
        fig.update_layout(_globe_layout("No events match current filters"))
        return fig

    # ── Aftershock rings ──────────────────────────────────────────
    if show_aftershock:
        major = filtered[
            (filtered["category"] == "earthquakes") &
            (filtered["magnitude"] >= 5.5)
        ]
        for _, row in major.iterrows():
            radius_km  = row.get("aftershock_radius_km",
                                  aftershock_zone_radius_km(row["magnitude"]))
            prob       = row.get("aftershock_prob", 0)
            if prob < 0.05:
                continue
            radius_deg = radius_km / 111.0
            theta      = np.linspace(0, 2 * np.pi, 60)
            ring_lats  = row["lat"] + radius_deg * np.sin(theta)
            ring_lons  = row["lon"] + radius_deg * np.cos(theta)
            opacity    = min(0.15 + prob * 0.4, 0.55)
            fig.add_trace(go.Scattergeo(
                lat=ring_lats.tolist() + [ring_lats[0]],
                lon=ring_lons.tolist() + [ring_lons[0]],
                mode="lines",
                line=dict(color="#ff4444", width=1.5, dash="dot"),
                opacity=opacity,
                hoverinfo="skip",
                showlegend=False,
            ))

    # ── Event dots ────────────────────────────────────────────────
    for cat, group in filtered.groupby("category"):
        symbol = CATEGORY_SYMBOLS.get(cat, "circle")
        is_eq  = cat == "earthquakes"

        sizes  = (group["magnitude"].clip(1, 9) * 5).tolist() if is_eq else [14] * len(group)
        colors = (group["risk_level"].map(RISK_COLORS).fillna("#aaaaaa").tolist()
                  if is_eq else group["color"].tolist())

        hover = []
        for _, r in group.iterrows():
            ts = r["time"].strftime("%b %d  %H:%M UTC") if pd.notna(r["time"]) else "?"
            if is_eq:
                text = (
                    f"<b>M{r['magnitude']:.1f} Earthquake</b><br>"
                    f"{r['place']}<br>"
                    f"Depth: {r['depth_km']:.0f} km<br>"
                    f"Risk: <b>{r['risk_level']}</b> ({r['risk_score']:.0f}/100)<br>"
                    f"Aftershock prob: {r['aftershock_prob']*100:.0f}%<br>"
                    f"{ts}"
                )
            else:
                text = f"<b>{r['type']}</b><br>{r['place']}<br>{ts}"
            hover.append(text)

        border_colors = ["#ffffff" if eid == highlight_id
                         else "rgba(255,255,255,0.3)" for eid in group["id"]]
        border_widths = [3 if eid == highlight_id else 0.5 for eid in group["id"]]

        label = cat.replace("earthquakes","Earthquakes").replace("wildfires","Wildfires") \
                   .replace("volcanoes","Volcanoes").replace("floods","Floods") \
                   .replace("severeStorms","Severe Storms").replace("landslides","Landslides")

        fig.add_trace(go.Scattergeo(
            lat=group["lat"].tolist(),
            lon=group["lon"].tolist(),
            mode="markers",
            marker=dict(
                size=sizes, color=colors, symbol=symbol, opacity=0.85,
                line=dict(color=border_colors, width=border_widths),
            ),
            text=hover,
            hovertemplate="%{text}<extra></extra>",
            name=label,
            customdata=group["id"].tolist(),
        ))

    fig.update_layout(_globe_layout())
    return fig


def _globe_layout(annotation: str | None = None) -> dict:
    # Explicitly type layout as dict[str, Any] to override narrow inference
    layout: dict[str, Any] = dict(
        paper_bgcolor="#0d1117",
        plot_bgcolor="#0d1117",
        margin=dict(l=0, r=0, t=0, b=0),
        geo=dict(
            projection_type="orthographic",
            showland=True,
            landcolor="#1c2b1e",
            showocean=True,
            oceancolor="#0a1628",
            showlakes=True,
            lakecolor="#0a1628",
            showcountries=True,
            countrycolor="#2a3a4a",
            showcoastlines=True,
            coastlinecolor="#2a3a4a",
            bgcolor="#0d1117",
            showframe=False,
        ),
        legend=dict(
            bgcolor="rgba(13,17,23,0.85)",
            bordercolor="#30363d",
            borderwidth=1,
            font=dict(color="#c9d1d9", size=11, family="monospace"),
        ),
        hoverlabel=dict(
            bgcolor="#1c2128",
            bordercolor="#444c56",
            font=dict(color="#e6edf3", size=12, family="monospace"),
        ),
    )

    if annotation:
        layout["annotations"] = [dict(
            text=annotation, x=0.5, y=0.5,
            xref="paper", yref="paper",
            showarrow=False,
            font=dict(color="#8b949e", size=16, family="monospace"),
        )]
    return layout


# ─────────────────────────────────────────────
#  TIMELINE HELPERS
# ─────────────────────────────────────────────

def build_timeline_marks(df: pd.DataFrame) -> dict:
    """
    Build slider marks for the timeline scrubber.
    Returns {unix_timestamp: label} dict covering the data's date range.
    Keys are ints (Dash slider requirement).
    """
    if df.empty:
        now = datetime.now(timezone.utc)
        start = now - timedelta(days=30)
        return {
            int(start.timestamp()): _fmt_mark(start),
            int(now.timestamp()):   _fmt_mark(now),
        }

    times = df["time"].dropna().apply(
        lambda t: t.replace(tzinfo=timezone.utc) if t.tzinfo is None else t
    )
    t_min = times.min()
    t_max = times.max()

    # Build ~6 evenly-spaced marks
    span  = (t_max - t_min).total_seconds()
    marks = {}
    for i in range(7):
        dt = t_min + timedelta(seconds=span * i / 6)
        marks[int(dt.timestamp())] = _fmt_mark(dt)
    return marks


def _fmt_mark(dt: datetime) -> dict:
    return {
        "label": dt.strftime("%b %d"),
        "style": {"color": "#8b949e", "fontSize": "9px", "fontFamily": "monospace"},
    }


# ─────────────────────────────────────────────
#  DASH APP LAYOUT
# ─────────────────────────────────────────────

app = dash.Dash(
    __name__,
    external_stylesheets=[dbc.themes.DARKLY],
    title="GeoSentinel",
    suppress_callback_exceptions=True,
)

# ─────────────────────────────────────────────
#  STYLE HELPERS
# ─────────────────────────────────────────────

def _label_style():
    return {"fontFamily": "monospace", "fontSize": "9px",
            "color": "#484f58", "letterSpacing": "1px",
            "marginBottom": "4px", "display": "block"}

def _dropdown_style():
    return {"backgroundColor": "#0d1117", "color": "#c9d1d9",
            "border": "1px solid #30363d", "fontFamily": "monospace",
            "fontSize": "13px", "minWidth": "150px"}

def _btn_style(bg="#21262d"):
    return {"backgroundColor": bg, "color": "white", "border": "none",
            "borderRadius": "4px", "fontFamily": "monospace", "fontSize": "11px",
            "padding": "6px 12px", "cursor": "pointer", "letterSpacing": "1px"}

def _tl_btn_style(bg="#21262d"):
    return {"backgroundColor": bg, "color": "#c9d1d9", "border": "1px solid #30363d",
            "borderRadius": "3px", "fontFamily": "monospace", "fontSize": "10px",
            "padding": "4px 10px", "cursor": "pointer"}

def _time_ago(seconds):
    if seconds < 3600:  return f"{int(seconds//60)}m ago"
    if seconds < 86400: return f"{int(seconds//3600)}h ago"
    return f"{int(seconds//86400)}d ago"




app.layout = html.Div([

    dcc.Store(id="selected-event-id", data=None),
    dcc.Store(id="timeline-playing",  data=False),
    dcc.Interval(id="auto-refresh",   interval=10 * 60 * 1000, n_intervals=0),
    dcc.Interval(id="play-tick",      interval=800, n_intervals=0, disabled=True),

    # ── Header ────────────────────────────────────────────────────
    html.Div([
        html.Div([
            html.Span("🌍", style={"fontSize": "24px", "marginRight": "10px"}),
            html.Span("GEOSENTINEL", style={
                "fontFamily": "monospace", "fontSize": "20px",
                "fontWeight": "bold", "color": "#58a6ff", "letterSpacing": "4px",
            }),
            html.Span(" // GLOBAL DISASTER INTELLIGENCE", style={
                "fontFamily": "monospace", "fontSize": "11px",
                "color": "#484f58", "marginLeft": "8px",
            }),
        ], style={"display": "flex", "alignItems": "center"}),
        html.Div(id="live-clock", style={
            "fontFamily": "monospace", "fontSize": "12px", "color": "#8b949e",
        }),
    ], style={
        "display": "flex", "justifyContent": "space-between", "alignItems": "center",
        "padding": "10px 20px", "backgroundColor": "#161b22",
        "borderBottom": "1px solid #21262d",
    }),

    # ── Stats bar ─────────────────────────────────────────────────
    html.Div(id="stats-bar", style={
        "display": "flex",
        "backgroundColor": "#0d1117", "borderBottom": "1px solid #21262d",
    }),

    # ── Main content ──────────────────────────────────────────────
    html.Div([

        # Left: controls + globe + timeline
        html.Div([

            # Control row
            html.Div([
                # Time range
                html.Div([
                    html.Label("TIME RANGE", style=_label_style()),
                    dcc.Dropdown(
                        id="time-range",
                        options=[
                            {"label": "Past 24 Hours", "value": "all_day"},
                            {"label": "Past Week",     "value": "all_week"},
                            {"label": "Past Month",    "value": "all_month"},
                        ],
                        value="all_week", clearable=False,
                        style=_dropdown_style(),
                    ),
                ], style={"flex": "1", "minWidth": "150px"}),

                # Min magnitude
                html.Div([
                    html.Label(id="mag-label", children="MIN MAG: 0.0",
                               style=_label_style()),
                    dcc.Slider(
                        id="min-mag", min=0, max=8, step=0.5, value=0,
                        marks={i: {"label": str(i), "style": {"color": "#8b949e",
                               "fontSize": "10px"}} for i in range(0, 9, 2)},
                        tooltip={"always_visible": False},
                    ),
                ], style={"flex": "2", "minWidth": "200px", "paddingTop": "4px"}),

                # Category filter
                html.Div([
                    html.Label("EVENT TYPES", style=_label_style()),
                    dcc.Checklist(
                        id="category-filter",
                        options=[
                            {"label": " 🔴 Earthquakes",  "value": "earthquakes"},
                            {"label": " 🔥 Wildfires",    "value": "wildfires"},
                            {"label": " 🌋 Volcanoes",    "value": "volcanoes"},
                            {"label": " 🌊 Floods",       "value": "floods"},
                            {"label": " ⛈️ Storms",       "value": "severeStorms"},
                        ],
                        value=["earthquakes","wildfires","volcanoes","floods","severeStorms"],
                        inline=True,
                        style={"color": "#c9d1d9", "fontFamily": "monospace", "fontSize": "12px"},
                        inputStyle={"marginRight": "4px"},
                    ),
                ], style={"flex": "3"}),

                # Toggles + buttons
                html.Div([
                    dcc.Checklist(
                        id="aftershock-toggle",
                        options=[{"label": " Aftershock Zones", "value": "show"}],
                        value=["show"],
                        style={"color": "#ff6b6b", "fontFamily": "monospace", "fontSize": "12px"},
                        inputStyle={"marginRight": "4px"},
                    ),
                    dcc.Checklist(
                        id="heatmap-toggle",
                        options=[{"label": " Risk Heatmap", "value": "show"}],
                        value=[],
                        style={"color": "#58a6ff", "fontFamily": "monospace", "fontSize": "12px"},
                        inputStyle={"marginRight": "4px"},
                    ),
                    html.Div([
                        html.Button("⟳ REFRESH", id="refresh-btn", n_clicks=0,
                                    style=_btn_style("#238636")),
                        html.Button("📄 PDF", id="pdf-btn", n_clicks=0,
                                    style=_btn_style("#6e40c9")),
                        dcc.Download(id="pdf-download"),
                    ], style={"display": "flex", "gap": "6px"}),
                ], style={"display": "flex", "flexDirection": "column",
                          "gap": "6px", "alignItems": "flex-end"}),

            ], style={
                "display": "flex", "gap": "20px", "alignItems": "flex-end",
                "padding": "12px 16px", "backgroundColor": "#161b22",
                "borderBottom": "1px solid #21262d", "flexWrap": "wrap",
            }),

            # Globe
            dcc.Graph(
                id="globe",
                config={"scrollZoom": True, "displayModeBar": False},
                style={"height": "calc(100vh - 260px)", "backgroundColor": "#0d1117"},
            ),

            # ── Timeline panel ────────────────────────────────────
            html.Div([
                # Label + controls row
                html.Div([
                    html.Span("⏱ TIMELINE PLAYBACK", style={
                        "fontFamily": "monospace", "fontSize": "9px",
                        "color": "#484f58", "letterSpacing": "2px",
                    }),
                    html.Div([
                        html.Button("◀◀", id="tl-rewind", n_clicks=0,
                                    style=_tl_btn_style()),
                        html.Button("▶  PLAY", id="tl-play", n_clicks=0,
                                    style=_tl_btn_style("#1f6feb")),
                        html.Button("⏹ LIVE", id="tl-live", n_clicks=0,
                                    style=_tl_btn_style("#238636")),
                    ], style={"display": "flex", "gap": "6px"}),
                    html.Span(id="tl-date-label", children="", style={
                        "fontFamily": "monospace", "fontSize": "11px",
                        "color": "#58a6ff", "minWidth": "160px", "textAlign": "right",
                    }),
                ], style={
                    "display": "flex", "justifyContent": "space-between",
                    "alignItems": "center", "marginBottom": "6px",
                }),

                # Slider
                dcc.Slider(
                    id="timeline-slider",
                    min=0, max=1, step=None, value=1,
                    marks={0: "", 1: ""},
                    updatemode="drag",
                    tooltip={"always_visible": False},
                ),
            ], style={
                "padding": "10px 20px 6px",
                "backgroundColor": "#161b22",
                "borderTop": "1px solid #21262d",
            }),

        ], style={"flex": "1", "minWidth": "0", "display": "flex",
                  "flexDirection": "column"}),

        # Right: risk sidebar
        html.Div([
            html.Div("⚠ RISK LEADERBOARD", style={
                "fontFamily": "monospace", "fontSize": "11px",
                "color": "#8b949e", "padding": "12px 12px 6px",
                "borderBottom": "1px solid #21262d", "letterSpacing": "2px",
            }),
            html.Div(id="risk-sidebar", style={
                "overflowY": "auto",
                "height": "calc(100vh - 145px)",
            }),
        ], style={
            "width": "300px", "backgroundColor": "#161b22",
            "borderLeft": "1px solid #21262d", "flexShrink": "0",
        }),

    ], style={"display": "flex", "height": "calc(100vh - 95px)", "overflow": "hidden"}),

], style={"backgroundColor": "#0d1117", "minHeight": "100vh", "overflow": "hidden"})


# ─────────────────────────────────────────────
#  CALLBACKS
# ─────────────────────────────────────────────

@app.callback(
    Output("live-clock", "children"),
    Input("auto-refresh", "n_intervals"),
)
def update_clock(_):
    return datetime.now(timezone.utc).strftime("%Y-%m-%d  %H:%M:%S UTC")


@app.callback(
    Output("mag-label", "children"),
    Input("min-mag", "value"),
)
def update_mag_label(val):
    return f"MIN MAG: {val:.1f}"


# ── Timeline slider initialisation ────────────────────────────────
@app.callback(
    [Output("timeline-slider", "min"),
     Output("timeline-slider", "max"),
     Output("timeline-slider", "marks"),
     Output("timeline-slider", "value")],
    [Input("refresh-btn",   "n_clicks"),
     Input("auto-refresh",  "n_intervals"),
     Input("time-range",    "value")],
)
def init_timeline(refresh_clicks, _intervals, time_range):
    """Set slider bounds from actual data timestamps."""
    force = False
    ctx = callback_context
    if ctx.triggered:
        triggered = ctx.triggered[0]["prop_id"]
        force = "refresh-btn" in triggered

    df     = get_data(usgs_range=time_range, force=force)
    marks  = build_timeline_marks(df)
    ts_min = min(marks.keys())
    ts_max = max(marks.keys())
    return ts_min, ts_max, marks, ts_max   # default: show all (slider at end)


# ── Play/pause toggle ─────────────────────────────────────────────
@app.callback(
    [Output("play-tick", "disabled"),
     Output("tl-play",   "children"),
     Output("timeline-playing", "data")],
    [Input("tl-play", "n_clicks"),
     Input("tl-live",   "n_clicks"),
     Input("tl-rewind", "n_clicks")],
    State("timeline-playing", "data"),
    prevent_initial_call=True,
)
def toggle_play(play_clicks, live_clicks, rewind_clicks, is_playing):
    ctx = callback_context
    triggered = ctx.triggered[0]["prop_id"] if ctx.triggered else ""

    if "tl-live" in triggered or "tl-rewind" in triggered:
        # Stop playing on live/rewind
        return True, "▶  PLAY", False

    # Toggle play/pause
    if is_playing:
        return True, "▶  PLAY", False
    else:
        return False, "⏸ PAUSE", True


# ── Rewind button ─────────────────────────────────────────────────
@app.callback(
    Output("timeline-slider", "value"),
    [Input("tl-rewind", "n_clicks"),
     Input("tl-live",   "n_clicks"),
     Input("play-tick", "n_intervals")],
    [State("timeline-slider", "value"),
     State("timeline-slider", "min"),
     State("timeline-slider", "max"),
     State("timeline-playing", "data")],
    prevent_initial_call=True,
)
def advance_timeline(rewind_clicks, live_clicks, tick, current_val,
                     ts_min, ts_max, is_playing):
    ctx = callback_context
    triggered = ctx.triggered[0]["prop_id"] if ctx.triggered else ""

    if "tl-rewind" in triggered:
        return ts_min

    if "tl-live" in triggered:
        return ts_max

    if "play-tick" in triggered and is_playing:
        # Advance slider by 6-hour steps per tick
        step = 6 * 3600
        new_val = current_val + step
        return min(new_val, ts_max)

    return current_val


# ── Date label ────────────────────────────────────────────────────
@app.callback(
    Output("tl-date-label", "children"),
    Input("timeline-slider", "value"),
    State("timeline-slider", "max"),
)
def update_date_label(slider_val, ts_max):
    if slider_val is None:
        return ""
    dt = datetime.fromtimestamp(slider_val, tz=timezone.utc)
    suffix = "  [ LIVE ]" if slider_val == ts_max else ""
    return dt.strftime("%b %d, %Y  %H:%M UTC") + suffix


# ── Main dashboard update ─────────────────────────────────────────
@app.callback(
    [Output("globe",            "figure"),
     Output("stats-bar",        "children"),
     Output("risk-sidebar",     "children"),
     Output("selected-event-id","data")],
    [Input("refresh-btn",       "n_clicks"),
     Input("auto-refresh",      "n_intervals"),
     Input("time-range",        "value"),
     Input("min-mag",           "value"),
     Input("category-filter",   "value"),
     Input("aftershock-toggle", "value"),
     Input("heatmap-toggle",    "value"),
     Input("timeline-slider",   "value"),
     Input("globe",             "clickData")],
    [State("selected-event-id", "data"),
     State("timeline-slider",   "max")],
)
def update_dashboard(refresh_clicks, _intervals, time_range, min_mag,
                     categories, aftershock_toggle, heatmap_toggle,
                     timeline_val, click_data, current_selected, ts_max):

    ctx       = callback_context
    triggered = ctx.triggered[0]["prop_id"] if ctx.triggered else ""
    force     = "refresh-btn" in triggered

    df = get_data(usgs_range=time_range, force=force)

    # Click highlight
    highlight_id = current_selected
    if "globe.clickData" in triggered and click_data:
        pts = click_data.get("points", [])
        if pts and "customdata" in pts[0]:
            highlight_id = pts[0]["customdata"]

    # Timeline: None means show all
    cutoff = None
    if timeline_val is not None and timeline_val != ts_max:
        cutoff = timeline_val

    show_aftershock = bool(aftershock_toggle)
    show_heatmap    = bool(heatmap_toggle)

    fig     = build_globe(df, categories, min_mag, highlight_id,
                          show_aftershock, show_heatmap, cutoff)
    stats   = build_stats_bar(df, cutoff)
    sidebar = build_sidebar(df, highlight_id)

    return fig, stats, sidebar, highlight_id


@app.callback(
    Output("pdf-download", "data"),
    Input("pdf-btn", "n_clicks"),
    State("time-range", "value"),
    prevent_initial_call=True,
)
def export_pdf(n_clicks, time_range):
    if not n_clicks:
        return None
    df        = get_data(usgs_range=time_range)
    pdf_bytes = generate_pdf(df)
    fname     = f"geosentinel_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
    return dcc.send_bytes(pdf_bytes, filename=fname)


# ─────────────────────────────────────────────
#  UI COMPONENT BUILDERS
# ─────────────────────────────────────────────

def build_stats_bar(df: pd.DataFrame, cutoff_ts=None) -> list:
    if df.empty:
        return []

    # Apply timeline cutoff for stats too
    if cutoff_ts is not None:
        cutoff_dt = datetime.fromtimestamp(cutoff_ts, tz=timezone.utc)
        df = df[df["time"].apply(
            lambda t: t.replace(tzinfo=timezone.utc) if t.tzinfo is None else t
        ) <= cutoff_dt]

    eq_df    = df[df["category"] == "earthquakes"]
    total    = len(df)
    eq_cnt   = len(eq_df)
    max_mag  = eq_df["magnitude"].max() if not eq_df.empty else 0
    critical = len(df[df["risk_level"] == "CRITICAL"])
    high_r   = len(df[df["risk_level"] == "HIGH"])
    upd_str  = (_cache["last_updated"].strftime("%H:%M UTC")
                if _cache["last_updated"] else "--")

    stats = [
        ("TOTAL EVENTS",  str(total),         "#58a6ff"),
        ("EARTHQUAKES",   str(eq_cnt),         "#8b949e"),
        ("MAX MAGNITUDE", f"M{max_mag:.1f}",  "#ff9800"),
        ("CRITICAL",      str(critical),       "#f44336"),
        ("HIGH RISK",     str(high_r),         "#ff9800"),
        ("UPDATED",       upd_str,             "#484f58"),
    ]
    return [
        html.Div([
            html.Div(label, style={"fontFamily": "monospace", "fontSize": "9px",
                                   "color": "#484f58", "letterSpacing": "1px"}),
            html.Div(value, style={"fontFamily": "monospace", "fontSize": "20px",
                                   "fontWeight": "bold", "color": color}),
        ], style={"flex": "1", "padding": "8px 20px", "textAlign": "center",
                  "borderRight": "1px solid #21262d"})
        for label, value, color in stats
    ]


def build_sidebar(df: pd.DataFrame, highlight_id=None) -> list:
    if df.empty:
        return [html.Div("No data", style={"color": "#8b949e",
                "fontFamily": "monospace", "padding": "20px"})]

    top  = top_risk_events(df, n=15)
    rows = []

    for _, row in top.iterrows():
        is_sel     = row["id"] == highlight_id
        bg         = "#1f2d3d" if is_sel else "transparent"
        border     = "1px solid #1f6feb" if is_sel else "1px solid transparent"
        risk_color = RISK_COLORS.get(row["risk_level"], "#aaa")
        mag_str    = f"M{row['magnitude']:.1f}" if row["category"] == "earthquakes" else row["symbol"]
        place      = row["place"][:32] + "..." if len(row["place"]) > 32 else row["place"]

        ts = row["time"]
        if hasattr(ts, "strftime"):
            if ts.tzinfo is None:
                ts = ts.replace(tzinfo=timezone.utc)
            age_str = _time_ago((datetime.now(timezone.utc) - ts).total_seconds())
        else:
            age_str = "?"

        rows.append(html.Div([
            html.Div([
                html.Div(f"{row['risk_score']:.0f}", style={
                    "fontFamily": "monospace", "fontWeight": "bold",
                    "fontSize": "18px", "color": risk_color,
                }),
                html.Div(row["risk_level"], style={
                    "fontFamily": "monospace", "fontSize": "8px",
                    "color": risk_color, "letterSpacing": "1px",
                }),
            ], style={"textAlign": "center", "minWidth": "44px"}),

            html.Div([
                html.Div([
                    html.Span(mag_str, style={"color": row["color"], "fontWeight": "bold",
                              "marginRight": "6px", "fontFamily": "monospace", "fontSize": "13px"}),
                    html.Span(row["type"], style={"color": "#8b949e",
                              "fontSize": "10px", "fontFamily": "monospace"}),
                ]),
                html.Div(place, style={"fontFamily": "monospace", "fontSize": "11px",
                                       "color": "#c9d1d9", "marginTop": "2px"}),
                html.Div(age_str, style={"fontFamily": "monospace", "fontSize": "9px",
                                         "color": "#484f58", "marginTop": "1px"}),
            ], style={"flex": "1", "minWidth": "0"}),

        ], style={
            "display": "flex", "gap": "10px", "alignItems": "center",
            "padding": "10px 12px", "cursor": "pointer",
            "backgroundColor": bg, "border": border,
            "borderRadius": "4px", "margin": "2px 6px",
        }))

    return rows


# ─────────────────────────────────────────────
#  ENTRY POINT
# ─────────────────────────────────────────────

if __name__ == "__main__":
    import os
    port = int(os.environ.get("PORT", 8050))
    print("\n" + "="*55)
    print("  GEOSENTINEL -- Global Disaster Intelligence")
    print(f"  Opening at: http://localhost:{port}")
    print("="*55 + "\n")
    app.run(debug=False, host="0.0.0.0", port=port)