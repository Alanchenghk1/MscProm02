"""NTE Cycle Compass - Interactive Two-Page Mobile-Friendly Streamlit App.

Page 1 (Planner): Guided condition selection for group size, free time, start
hub, trip style, and weather source.
Page 2 (Results & Map): Clickable recommended route cards, real-track PyDeck
map with interactive focus/fly-to on dining venues, transit exits, and
accident blackspots, plus mobile-friendly responsive cards.
"""

from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pydeck as pdk
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.analytics.baseline_m1 import run_baseline_m1
from src.analytics.common import NTEDataBundle, RouteRecommendation, load_data_bundle
from src.analytics.pace_model import estimate_group_speed_kmh
from src.analytics.topsis_m2 import run_topsis_m2
from src.ingestion.pipeline import export_all_datasets, fetch_hko_weather_snapshots
from src.schemas import SeverityLevel, UserRideRequest, WeatherSnapshot

DATA_DIR = PROJECT_ROOT / "data" / "processed"

START_HUB_OPTIONS: dict[str, str] = {
    "TW_HUB": "Tai Wai MTR (Full Network · 9 Routes)",
    "ST_HUB": "Sha Tin Park (8 Routes)",
    "SP_HUB": "HK Science Park / Pak Shek Kok (5 Routes)",
    "TP_HUB": "Tai Po Waterfront Park (4 Routes)",
}

WEATHER_MODES = (
    "Live HKO Weather",
    "Demo: Clear Sunny Day",
    "Demo: Hot & High UV",
    "Demo: Rainy Day (6 mm)",
    "Demo: Strong Wind Warning",
    "Demo: Red Rainstorm (Blocked)",
)

SEVERITY_COLORS: dict[SeverityLevel, tuple[str, str, list[int]]] = {
    "LOW": ("#DCFCE7", "#166534", [22, 163, 74, 230]),
    "MODERATE": ("#FEF3C7", "#92400E", [217, 119, 6, 235]),
    "HIGH": ("#FFEDD5", "#9A3412", [234, 88, 12, 240]),
    "EXTREME": ("#FEE2E2", "#991B1B", [220, 38, 38, 250]),
}

CUSTOM_CSS = """
<style>
html, body, .stApp {
  background-color: #F1F5F9;
  font-size: 17px;
}
.block-container { padding-top: 1rem; padding-bottom: 2.2rem; max-width: 1260px; }

/* Enlarge default Streamlit labels, markdown, captions & tabs */
.stMarkdown, .stMarkdown p, .stRadio label, .stCheckbox label, .stSelectbox label, .stSlider label {
  font-size: 1.04rem !important;
}
.stCaption, [data-testid="stCaptionContainer"] p {
  font-size: 0.96rem !important;
  color: #475569 !important;
}
button[data-baseweb="tab"] {
  font-size: 1.05rem !important;
  font-weight: 700 !important;
  padding: 0.55rem 0.9rem !important;
}

.hero-banner {
  background: linear-gradient(135deg, #0369A1 0%, #0EA5E9 52%, #10B981 100%);
  color: #FFFFFF;
  border-radius: 20px;
  padding: 1.65rem 1.85rem;
  margin-bottom: 1.15rem;
  box-shadow: 0 10px 25px rgba(2, 132, 199, 0.18);
}
.hero-badge {
  display: inline-block;
  background: rgba(255, 255, 255, 0.22);
  color: #FFFFFF;
  font-size: 0.88rem;
  font-weight: 700;
  padding: 0.24rem 0.8rem;
  border-radius: 999px;
  margin-bottom: 0.5rem;
  letter-spacing: 0.03em;
}
.hero-title { font-size: 2.15rem; font-weight: 800; margin: 0; letter-spacing: -0.02em; }
.hero-sub { font-size: 1.08rem; opacity: 0.96; margin: 0.45rem 0 0 0; line-height: 1.55; }

.step-header {
  display: flex;
  align-items: center;
  gap: 0.55rem;
  font-size: 1.2rem;
  font-weight: 700;
  color: #0F172A;
  margin-bottom: 0.65rem;
}
.step-num {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 30px;
  height: 30px;
  border-radius: 50%;
  background: #0284C7;
  color: #FFFFFF;
  font-size: 0.95rem;
  font-weight: 700;
}

.bento-card {
  background: #FFFFFF;
  border: 1px solid #E2E8F0;
  border-radius: 14px;
  padding: 1.05rem 1.15rem;
  margin-bottom: 0.6rem;
  box-shadow: 0 2px 6px rgba(15, 23, 42, 0.04);
}
.route-card {
  background: #FFFFFF;
  border: 2px solid #E2E8F0;
  border-radius: 15px;
  padding: 1rem 1.1rem;
  margin-bottom: 0.5rem;
}
.route-card-active {
  background: #F0F9FF;
  border: 2px solid #0284C7;
  border-radius: 15px;
  padding: 1rem 1.1rem;
  margin-bottom: 0.5rem;
  box-shadow: 0 4px 12px rgba(2, 132, 199, 0.14);
}
.pill {
  display: inline-block;
  padding: 0.22rem 0.7rem;
  border-radius: 999px;
  font-size: 0.86rem;
  font-weight: 700;
  margin-right: 0.32rem;
  margin-bottom: 0.26rem;
}
.weather-banner {
  border-radius: 14px;
  padding: 0.95rem 1.15rem;
  margin: 0.45rem 0 0.95rem 0;
  font-size: 1.04rem;
  line-height: 1.5;
  border: 1px solid rgba(15, 23, 42, 0.07);
}
.focus-banner {
  background: #EFF6FF;
  border: 1px solid #93C5FD;
  color: #1E3A8A;
  border-radius: 12px;
  padding: 0.75rem 1rem;
  margin-bottom: 0.55rem;
  font-size: 1rem;
}
.item-title { font-size: 1.16rem; font-weight: 750; color: #0F172A; margin-bottom: 0.3rem; }
.item-meta { font-size: 0.98rem; color: #334155; line-height: 1.52; }
.legend-bar {
  font-size: 0.92rem;
  color: #334155;
  background: #FFFFFF;
  border: 1px solid #E2E8F0;
  border-radius: 10px;
  padding: 0.6rem 0.85rem;
  margin-top: 0.45rem;
}
.help-tip {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 19px;
  height: 19px;
  border-radius: 50%;
  background: #E2E8F0;
  color: #334155;
  font-size: 0.78rem;
  font-weight: 800;
  cursor: help;
  margin-left: 4px;
  vertical-align: middle;
}

div.stButton > button {
  border-radius: 11px;
  font-weight: 650;
  font-size: 1.02rem !important;
  min-height: 2.8rem;
}
@media (max-width: 768px) {
  .block-container { padding-left: 0.8rem; padding-right: 0.8rem; padding-top: 0.6rem; }
  .hero-banner { padding: 1.25rem 1.25rem; border-radius: 16px; }
  .hero-title { font-size: 1.65rem; }
  .hero-sub { font-size: 0.98rem; }
  .item-title { font-size: 1.1rem; }
  .item-meta { font-size: 0.95rem; }
}
</style>
"""


def _init_session_state() -> None:
    defaults = {
        "page": "planner",
        "start_hub_id": "TW_HUB",
        "group_size": 4,
        "available_minutes": 150,
        "round_trip": False,
        "weather_mode": "Live HKO Weather",
        "selected_hub_id": None,
        "map_focus": None,
        "show_all_routes": False,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def _group_label(group_size: int) -> str:
    if group_size <= 2:
        return "Solo / Duo"
    if group_size <= 5:
        return "Small Group"
    return "Large Group"


def _format_minutes(minutes: int) -> str:
    hrs, mins = divmod(minutes, 60)
    if hrs and mins:
        return f"{hrs}h {mins}m"
    if hrs:
        return f"{hrs}h"
    return f"{mins}m"


def _render_pill(text: str, bg: str, fg: str) -> str:
    return f'<span class="pill" style="background:{bg};color:{fg};">{text}</span>'

def _help_tip(explanation: str) -> str:
    """Render an inline '?' badge with hover tooltip for technical terms."""
    safe = explanation.replace('"', "&quot;")
    return f'<span class="help-tip" title="{safe}">?</span>'

def _make_simulated_weather(
    station_names: list[str],
    mode: str,
) -> dict[str, WeatherSnapshot]:
    """Generate deterministic weather snapshots for demo and Viva testing."""
    now_utc = datetime.now(timezone.utc)
    presets = {
        "Demo: Clear Sunny Day": dict(
            temp=23.5, hum=62.0, rain=0.0, uv=4.0, wind=12.0, gust=18.0, dir="NE", warn=[]
        ),
        "Demo: Hot & High UV": dict(
            temp=33.2,
            hum=78.0,
            rain=0.0,
            uv=9.0,
            wind=10.0,
            gust=16.0,
            dir="SE",
            warn=["Very Hot Weather Warning"],
        ),
        "Demo: Rainy Day (6 mm)": dict(
            temp=25.0, hum=91.0, rain=6.0, uv=2.0, wind=20.0, gust=32.0, dir="East", warn=[]
        ),
        "Demo: Strong Wind Warning": dict(
            temp=22.0,
            hum=75.0,
            rain=1.5,
            uv=3.0,
            wind=32.0,
            gust=48.0,
            dir="ENE",
            warn=["Strong Monsoon Signal"],
        ),
        "Demo: Red Rainstorm (Blocked)": dict(
            temp=24.0,
            hum=96.0,
            rain=38.0,
            uv=0.5,
            wind=34.0,
            gust=56.0,
            dir="East",
            warn=["Red Rainstorm Warning Signal", "Thunderstorm Warning"],
        ),
    }
    cfg = presets[mode]
    return {
        st: WeatherSnapshot(
            station_name=st,
            recorded_at=now_utc,
            temperature_c=cfg["temp"],
            humidity_pct=cfg["hum"],
            rainfall_mm=cfg["rain"],
            uv_index=cfg["uv"],
            mean_wind_kmh=cfg["wind"],
            max_gust_kmh=cfg["gust"],
            wind_direction=cfg["dir"],
            active_warnings=cfg["warn"],
            is_live_data=False,
        )
        for st in station_names
    }


@st.cache_data(ttl=600)
def load_base_bundle() -> NTEDataBundle:
    """Load processed datasets, triggering ingestion if files are missing."""
    if not (DATA_DIR / "cycling_segments.json").exists():
        export_all_datasets(DATA_DIR)
    return load_data_bundle(DATA_DIR)


@st.cache_data(ttl=300)
def fetch_cached_live_weather() -> list[WeatherSnapshot]:
    """Fetch live HKO weather readings with a 5-minute cache."""
    return fetch_hko_weather_snapshots(timeout_sec=8)


def _segment_polyline(segment) -> list[list[float]]:
    """Return real multi-waypoint [lon, lat] path following the actual cycle track."""
    if segment.waypoints and len(segment.waypoints) >= 2:
        return segment.waypoints
    return [[segment.start_lon, segment.start_lat], [segment.end_lon, segment.end_lat]]


def build_route_map(
    selected_route: RouteRecommendation,
    bundle: NTEDataBundle,
    map_focus: dict | None = None,
) -> pdk.Deck:
    """Create a lively, interactive PyDeck map following real tracks with fly-to focus."""
    selected_ids = set(selected_route.segment_ids)

    path_rows = []
    active_coords: list[list[float]] = []
    for seg_id, seg in bundle.segments_by_id.items():
        pts = _segment_polyline(seg)
        is_active = seg_id in selected_ids
        if is_active:
            active_coords.extend(pts)
        path_rows.append(
            {
                "name": seg.name,
                "path": pts,
                "color": [2, 132, 199, 245] if is_active else [148, 163, 184, 125],
                "width": 7 if is_active else 3,
                "tooltip": f"Track: {seg.name} ({seg.distance_km:.1f} km)",
            }
        )

    marker_rows = []
    first_seg = bundle.segments_by_id[selected_route.segment_ids[0]]
    last_seg = bundle.segments_by_id[selected_route.segment_ids[-1]]

    # Start & Finish hubs
    marker_rows.append(
        {
            "lon": first_seg.start_lon,
            "lat": first_seg.start_lat,
            "radius": 150,
            "color": [15, 23, 42, 240],
            "tooltip": f"START: {first_seg.start_hub_id.replace('_HUB', '')} Hub",
        }
    )
    marker_rows.append(
        {
            "lon": last_seg.end_lon,
            "lat": last_seg.end_lat,
            "radius": 185,
            "color": [2, 132, 199, 245],
            "tooltip": (
                f"FINISH: {selected_route.destination_name}\n"
                f"{selected_route.endpoint_bike_parking} public bike parking slots"
            ),
        }
    )

    # Accident blackspots along route
    for spot in selected_route.blackspots:
        _, _, rgba = SEVERITY_COLORS[spot.severity]
        marker_rows.append(
            {
                "lon": spot.lon,
                "lat": spot.lat,
                "radius": 145 if spot.severity in ("HIGH", "EXTREME") else 120,
                "color": rgba,
                "tooltip": (
                    f"[{spot.severity} BLACKSPOT] {spot.location_name}\n"
                    f"Tip: {spot.rider_advisory}"
                ),
            }
        )

    # Nearby dining venues
    for rec in selected_route.dining_recommendations:
        v = rec.venue
        color = [16, 185, 129, 235] if rec.capacity_fit else [148, 163, 184, 170]
        fit_txt = "Fits group" if rec.capacity_fit else "Size mismatch"
        marker_rows.append(
            {
                "lon": v.lon,
                "lat": v.lat,
                "radius": 95,
                "color": color,
                "tooltip": (
                    f"DINING: {v.name} ({fit_txt}, {v.min_group_size}-{v.max_group_size} pax)\n"
                    f"{v.cuisine} | ~HK${v.avg_spend_hkd} | Rating {v.rating:.1f}"
                ),
            }
        )

    # Endpoint transit exits
    for tr in selected_route.transit_exits:
        marker_rows.append(
            {
                "lon": tr.lon,
                "lat": tr.lat,
                "radius": 105,
                "color": [124, 58, 237, 235],
                "tooltip": (
                    f"{tr.mode}: {tr.stop_name} ({tr.walk_minutes} min walk)\n"
                    f"Routes: {', '.join(tr.routes)}"
                ),
            }
        )

    layers = [
        pdk.Layer(
            "PathLayer",
            data=path_rows,
            get_path="path",
            get_color="color",
            get_width="width",
            width_min_pixels=3,
            cap_rounded=True,
            joint_rounded=True,
            pickable=True,
        ),
        pdk.Layer(
            "ScatterplotLayer",
            data=marker_rows,
            get_position="[lon, lat]",
            get_fill_color="color",
            get_radius="radius",
            radius_min_pixels=6,
            radius_max_pixels=18,
            stroked=True,
            get_line_color=[255, 255, 255, 240],
            line_width_min_pixels=1.8,
            pickable=True,
        ),
    ]

    # Highlight ring & camera fly-to when user clicks any Dining / Transit / Blackspot
    if map_focus:
        focus_halo = [
            {
                "lon": map_focus["lon"],
                "lat": map_focus["lat"],
                "tooltip": f"SELECTED: {map_focus['label']}\n{map_focus['detail']}",
            }
        ]
        layers.append(
            pdk.Layer(
                "ScatterplotLayer",
                data=focus_halo,
                get_position="[lon, lat]",
                get_fill_color=[244, 63, 94, 55],
                get_line_color=[244, 63, 94, 255],
                get_radius=120,
                radius_min_pixels=18,
                radius_max_pixels=30,
                stroked=True,
                line_width_min_pixels=3.5,
                pickable=True,
            )
        )
        view_state = pdk.ViewState(
            latitude=map_focus["lat"],
            longitude=map_focus["lon"],
            zoom=map_focus.get("zoom", 15.6),
            pitch=20,
        )
    else:
        lons = [pt[0] for pt in active_coords] or [first_seg.start_lon, last_seg.end_lon]
        lats = [pt[1] for pt in active_coords] or [first_seg.start_lat, last_seg.end_lat]
        center_lat = (min(lats) + max(lats)) / 2.0
        center_lon = (min(lons) + max(lons)) / 2.0
        span = max(max(lats) - min(lats), max(lons) - min(lons))
        if span > 0.11:
            zoom_level = 10.9
        elif span > 0.06:
            zoom_level = 11.7
        elif span > 0.03:
            zoom_level = 12.4
        else:
            zoom_level = 13.5

        view_state = pdk.ViewState(
            latitude=center_lat,
            longitude=center_lon,
            zoom=zoom_level,
            pitch=0,
        )

    return pdk.Deck(
        layers=layers,
        initial_view_state=view_state,
        map_style="https://basemaps.cartocdn.com/gl/voyager-gl-style/style.json",
        tooltip={"text": "{tooltip}"},
    )


def render_planner_page() -> None:
    """Page 1: Friendly, touch-ready trip criteria setup."""
    st.markdown(
        '<div class="hero-banner">'
        '<div class="hero-badge">NEW TERRITORIES EAST · 9 SCENIC ROUTES</div>'
        '<p class="hero-title">🚲 Plan Your Leisure Cycle Ride</p>'
        '<p class="hero-sub">'
        "Tell us your group size and free time. We will match safe New Territories cycling tracks "
        "(Tai Wai, Sha Tin, Ma On Shan, Wu Kai Sha, Science Park, Tai Po, Tai Mei Tuk, Plover Cove Dam & Sheung Shui) "
        "with live HKO weather alerts, accident blackspots, group dining, and exit transit."
        "</p></div>",
        unsafe_allow_html=True,
    )

    col_left, col_right = st.columns(2, gap="medium")

    with col_left:
        with st.container(border=True):
            st.markdown(
                '<div class="step-header"><span class="step-num">1</span> How many people are riding?</div>',
                unsafe_allow_html=True,
            )
            p1, p2, p3 = st.columns(3)
            if p1.button("👤 1–2", use_container_width=True):
                st.session_state.group_size = 2
            if p2.button("👥 3–4", use_container_width=True):
                st.session_state.group_size = 4
            if p3.button("👨‍👩‍👧‍👦 5–6", use_container_width=True):
                st.session_state.group_size = 6

            st.session_state.group_size = st.slider(
                "Exact group size",
                min_value=1,
                max_value=16,
                value=int(st.session_state.group_size),
            )
            est_speed = estimate_group_speed_kmh(st.session_state.group_size)
            st.caption(
                f"{_group_label(st.session_state.group_size)} · Auto-adjusted leisure pace: **{est_speed:.1f} km/h**"
            )

        with st.container(border=True):
            st.markdown(
                '<div class="step-header"><span class="step-num">2</span> Where do you want to start?</div>',
                unsafe_allow_html=True,
            )
            hub_keys = list(START_HUB_OPTIONS.keys())
            st.session_state.start_hub_id = st.selectbox(
                "Starting cycling hub",
                options=hub_keys,
                index=hub_keys.index(st.session_state.start_hub_id),
                format_func=lambda k: START_HUB_OPTIONS[k],
                label_visibility="collapsed",
            )
            trip_idx = 1 if st.session_state.round_trip else 0
            trip_choice = st.radio(
                "Trip style",
                options=(
                    "One-way ride (return rental bike & leave by bus / MTR)",
                    "Round-trip back to starting point",
                ),
                index=trip_idx,
            )
            st.session_state.round_trip = trip_choice.startswith("Round-trip")

    with col_right:
        with st.container(border=True):
            st.markdown(
                '<div class="step-header"><span class="step-num">3</span> How much free time do you have?</div>',
                unsafe_allow_html=True,
            )
            t1, t2, t3, t4 = st.columns(4)
            if t1.button("⏱ 1h", use_container_width=True):
                st.session_state.available_minutes = 60
            if t2.button("⏱ 1.5h", use_container_width=True):
                st.session_state.available_minutes = 90
            if t3.button("⏱ 2.5h", use_container_width=True):
                st.session_state.available_minutes = 150
            if t4.button("⏱ 4h", use_container_width=True):
                st.session_state.available_minutes = 240

            st.session_state.available_minutes = st.slider(
                "Available leisure minutes (including rest breaks)",
                min_value=45,
                max_value=360,
                step=15,
                value=int(st.session_state.available_minutes),
            )
            st.caption(
                f"Total budget: **{_format_minutes(st.session_state.available_minutes)}** "
                f"({st.session_state.available_minutes} min incl. regrouping & water breaks)"
            )

        with st.container(border=True):
            st.markdown(
                '<div class="step-header"><span class="step-num">4</span> Weather Check Mode</div>',
                unsafe_allow_html=True,
            )
            st.session_state.weather_mode = st.selectbox(
                "Weather source",
                options=WEATHER_MODES,
                index=WEATHER_MODES.index(st.session_state.weather_mode),
                label_visibility="collapsed",
            )
            if st.session_state.weather_mode == "Live HKO Weather":
                st.caption(
                    "Connects live to Hong Kong Observatory stations: Sha Tin, Tai Po, Tai Mei Tuk & Sheung Shui."
                )
            else:
                st.caption(
                    "Simulated weather active — great for testing rain/wind warnings and Viva demonstrations."
                )

    st.markdown("<div style='height:0.35rem;'></div>", unsafe_allow_html=True)
    if st.button(
        "🚲 Find Recommended Routes & Interactive Map →",
        type="primary",
        use_container_width=True,
    ):
        st.session_state.page = "results"
        st.session_state.selected_hub_id = None
        st.session_state.map_focus = None
        st.rerun()


def render_results_page(base_bundle: NTEDataBundle) -> None:
    """Page 2: Clickable route recommendations, live map, and POI focus views."""
    station_names = list(base_bundle.weather_by_station.keys())
    weather_mode = st.session_state.weather_mode

    if weather_mode == "Live HKO Weather":
        try:
            live_list = fetch_cached_live_weather()
            active_weather_map = {w.station_name: w for w in live_list}
        except Exception:
            active_weather_map = base_bundle.weather_by_station
        weather_tag = (
            "Live HKO"
            if any(w.is_live_data for w in active_weather_map.values())
            else "HKO Offline Fallback"
        )
    else:
        active_weather_map = _make_simulated_weather(station_names, weather_mode)
        weather_tag = weather_mode

    active_bundle = base_bundle.model_copy(
        update={"weather_by_station": active_weather_map}
    )

    request = UserRideRequest(
        start_hub_id=st.session_state.start_hub_id,
        group_size=int(st.session_state.group_size),
        available_minutes=int(st.session_state.available_minutes),
        round_trip=bool(st.session_state.round_trip),
    )

    m2_results = run_topsis_m2(request, active_bundle)
    m1_results = run_baseline_m1(request, active_bundle)

    if not m2_results:
        st.warning("No forward routes available from this starting point.")
        if st.button("← Back to Trip Setup"):
            st.session_state.page = "planner"
            st.rerun()
        return

    valid_ids = [r.destination_hub_id for r in m2_results]
    if st.session_state.selected_hub_id not in valid_ids:
        st.session_state.selected_hub_id = valid_ids[0]
        st.session_state.map_focus = None

    selected = next(
        r for r in m2_results if r.destination_hub_id == st.session_state.selected_hub_id
    )

    # Top Navigation & Criteria Summary Bar
    # Top Navigation, Quick Glossary & Criteria Summary Bar
    nav_l, nav_m, nav_r = st.columns([1.2, 2.7, 1.3])
    with nav_l:
        if st.button("← Setup Page", use_container_width=True):
            st.session_state.page = "planner"
            st.session_state.map_focus = None
            st.rerun()
    with nav_m:
        trip_txt = "Round-trip" if request.round_trip else "One-way + Transit"
        start_short = START_HUB_OPTIONS[request.start_hub_id].split(" (")[0]
        st.markdown(
            '<div class="bento-card" style="padding:0.55rem 0.95rem;margin:0;text-align:center;">'
            f"<strong>🚲 {start_short}</strong> &nbsp;·&nbsp; "
            f"<strong>{request.group_size} riders</strong> &nbsp;·&nbsp; "
            f"<strong>{_format_minutes(request.available_minutes)}</strong> &nbsp;·&nbsp; "
            f"{trip_txt}</div>",
            unsafe_allow_html=True,
        )
    with nav_r:
        with st.popover("❓ Terms Guide", use_container_width=True):
            st.markdown(
                "**Quick Guide for Casual Riders**\n"
                "- **HKO**: Hong Kong Observatory (live weather & warnings).\n"
                "- **Peak Risk (0–100)**: Weather safety index combining rain, wind gusts, heat & UV (lower is safer).\n"
                "- **TOPSIS / Score (0–1)**: Overall match score balancing safety, time fit, smoothness & dining/parking.\n"
                "- **UV**: Ultraviolet index (6+ = high sunburn risk on open tracks).\n"
                "- **Blackspot**: Known cycling accident-prone spot (slow down or dismount).\n"
                "- **KMB / GMB**: Bus & Green Minibus routes for leaving after returning rental bikes."
            )

    # Inline Criteria Editor (modify choices without leaving Results & Map)
    with st.expander("⚙️ Edit Trip Criteria (Group Size, Time, Start & Weather)", expanded=False):
        e1, e2, e3 = st.columns(3)
        with e1:
            st.markdown("**Group Size**")
            ep1, ep2, ep3 = st.columns(3)
            if ep1.button("1–2", key="edit_g_2", use_container_width=True):
                st.session_state.group_size = 2
                st.session_state.inline_group_slider = 2
                st.rerun()
            if ep2.button("3–4", key="edit_g_4", use_container_width=True):
                st.session_state.group_size = 4
                st.session_state.inline_group_slider = 4
                st.rerun()
            if ep3.button("5–6", key="edit_g_6", use_container_width=True):
                st.session_state.group_size = 6
                st.session_state.inline_group_slider = 6
                st.rerun()
            new_group = st.slider(
                "Riders",
                min_value=1,
                max_value=16,
                value=int(st.session_state.group_size),
                key="inline_group_slider",
            )
            if new_group != st.session_state.group_size:
                st.session_state.group_size = new_group
                st.rerun()

        with e2:
            st.markdown("**Free Time & Trip Style**")
            new_mins = st.slider(
                "Minutes",
                min_value=45,
                max_value=360,
                step=15,
                value=int(st.session_state.available_minutes),
                key="inline_time_slider",
            )
            if new_mins != st.session_state.available_minutes:
                st.session_state.available_minutes = new_mins
                st.rerun()

            new_rt = st.checkbox(
                "Round-trip back to start",
                value=bool(st.session_state.round_trip),
                key="inline_rt_check",
            )
            if new_rt != st.session_state.round_trip:
                st.session_state.round_trip = new_rt
                st.rerun()

        with e3:
            st.markdown("**Start Hub & Weather**")
            hub_keys = list(START_HUB_OPTIONS.keys())
            new_hub = st.selectbox(
                "Start point",
                options=hub_keys,
                index=hub_keys.index(st.session_state.start_hub_id),
                format_func=lambda k: START_HUB_OPTIONS[k],
                key="inline_hub_select",
            )
            if new_hub != st.session_state.start_hub_id:
                st.session_state.start_hub_id = new_hub
                st.session_state.selected_hub_id = None
                st.session_state.map_focus = None
                st.rerun()

            new_wmode = st.selectbox(
                "Weather mode",
                options=WEATHER_MODES,
                index=WEATHER_MODES.index(st.session_state.weather_mode),
                key="inline_weather_select",
            )
            if new_wmode != st.session_state.weather_mode:
                st.session_state.weather_mode = new_wmode
                st.rerun()

    # Weather Status Banner
    max_temp = max(w.temperature_c for w in active_weather_map.values())
    max_rain = max(w.rainfall_mm for w in active_weather_map.values())
    max_gust = max(w.max_gust_kmh for w in active_weather_map.values())
    max_uv = max(w.uv_index for w in active_weather_map.values())
    all_warnings = sorted(
        {warn for w in active_weather_map.values() for warn in w.active_warnings}
    )
    peak_risk = max(r.risk_score for r in m2_results)
    top_sev: SeverityLevel = (
        "EXTREME"
        if any(r.risk_severity == "EXTREME" for r in m2_results)
        else "HIGH"
        if any(r.risk_severity == "HIGH" for r in m2_results)
        else "MODERATE"
        if any(r.risk_severity == "MODERATE" for r in m2_results)
        else "LOW"
    )
    b_bg, b_fg, _ = SEVERITY_COLORS[top_sev]
    warn_txt = f" · ⚠️ {', '.join(all_warnings)}" if all_warnings else ""
    st.markdown(
        f'<div class="weather-banner" style="background:{b_bg};color:{b_fg};">'
        f"<strong>Weather Alert Level: {top_sev}</strong> ({weather_tag} · Peak Risk {peak_risk:.1f}/100) &nbsp;|&nbsp; "
        f"🌡️ {max_temp:.1f}°C · 🌧️ {max_rain:.1f} mm · 💨 Gust {max_gust:.0f} km/h · ☀️ UV {max_uv:.1f}{warn_txt}"
        "</div>",
        unsafe_allow_html=True,
    )

    # Clickable Recommended Routes Strip
    header_l, header_r = st.columns([3, 1])
    with header_l:
        st.markdown(
            f"### Recommended Routes ({len(m2_results)} available) — tap any route to view on map"
        )
    with header_r:
        if len(m2_results) > 3:
            toggle_label = (
                "Show Top 3 Only"
                if st.session_state.show_all_routes
                else f"Show All {len(m2_results)} Routes"
            )
            if st.button(toggle_label, use_container_width=True):
                st.session_state.show_all_routes = not st.session_state.show_all_routes
                st.rerun()

    visible_routes = (
        m2_results if st.session_state.show_all_routes else m2_results[:3]
    )

    for row_start in range(0, len(visible_routes), 3):
        chunk = visible_routes[row_start : row_start + 3]
        cols = st.columns(len(chunk))
        for offset, rec in enumerate(chunk):
            rank_idx = row_start + offset
            is_selected = rec.destination_hub_id == selected.destination_hub_id
            card_cls = "route-card-active" if is_selected else "route-card"
            s_bg, s_fg, _ = SEVERITY_COLORS[rec.risk_severity]

            if rec.weather_blocked:
                status_pill = _render_pill("⛔ Weather Blocked", "#FEE2E2", "#991B1B")
            elif rec.reachable_in_time and rank_idx == 0:
                status_pill = _render_pill("🏆 Top Pick", "#DBEAFE", "#1E40AF")
            elif rec.reachable_in_time:
                status_pill = _render_pill("✅ Fits Time", "#DCFCE7", "#166534")
            else:
                status_pill = _render_pill("⏱ Over Time", "#FEF3C7", "#92400E")

            with cols[offset]:
                st.markdown(
                    f'<div class="{card_cls}">'
                    f'<div style="margin-bottom:0.3rem;">{status_pill}'
                    f'{_render_pill(rec.risk_severity, s_bg, s_fg)}'
                    f'{_render_pill(rec.cluster_label, "#F1F5F9", "#334155")}</div>'
                    f'<div class="item-title">{rec.destination_name}</div>'
                    f'<div class="item-meta">'
                    f"📏 <strong>{rec.distance_km:.1f} km</strong> · "
                    f"⏱ <strong>~{rec.estimated_minutes} min</strong> · "
                    f"⭐ Score <strong>{rec.recommendation_score:.2f}</strong><br>"
                    f"🅿️ {rec.endpoint_bike_parking} bike racks · ⚠️ {len(rec.blackspots)} blackspots"
                    "</div></div>",
                    unsafe_allow_html=True,
                )
                btn_txt = "📍 Viewing on Map" if is_selected else "🗺️ Show Route on Map"
                if st.button(
                    btn_txt,
                    key=f"select_route_{rec.destination_hub_id}",
                    type="primary" if is_selected else "secondary",
                    use_container_width=True,
                ):
                    st.session_state.selected_hub_id = rec.destination_hub_id
                    st.session_state.map_focus = None
                    st.rerun()

    st.markdown("<div style='height:0.35rem;'></div>", unsafe_allow_html=True)

    # Interactive Split: Map (Left) + Click-to-Focus Details (Right)
    map_col, detail_col = st.columns([1.22, 1.0], gap="medium")

    with map_col:
        focus = st.session_state.map_focus
        if focus:
            fc1, fc2 = st.columns([3.0, 1.2])
            with fc1:
                st.markdown(
                    f'<div class="focus-banner">📍 <strong>Focused ({focus["category"]}):</strong> '
                    f'{focus["label"]} — {focus["detail"]}</div>',
                    unsafe_allow_html=True,
                )
            with fc2:
                if st.button("🗺️ Full Route", use_container_width=True):
                    st.session_state.map_focus = None
                    st.rerun()

        focus_key = focus["id"] if focus else "full_route"
        deck = build_route_map(selected, active_bundle, map_focus=focus)
        st.pydeck_chart(
            deck,
            use_container_width=True,
            key=f"map_{selected.destination_hub_id}_{focus_key}",
        )
        st.markdown(
            '<div class="legend-bar">'
            "<strong>Map Guide:</strong>&nbsp; "
            '<span style="color:#0284C7;">━━</span> Cycle Track &nbsp; '
            '<span style="color:#10B981;">●</span> Group Dining &nbsp; '
            '<span style="color:#7C3AED;">●</span> Bus / MTR / Minibus &nbsp; '
            '<span style="color:#EA580C;">●</span> Blackspot &nbsp; '
            '<span style="color:#F43F5E;">◎</span> Focused Spot'
            "</div>",
            unsafe_allow_html=True,
        )

    with detail_col:
        tab_dining, tab_transit, tab_safety = st.tabs(
            [
                f"🍽️ Dining ({len(selected.dining_recommendations)})",
                f"🚌 Exit Transit ({len(selected.transit_exits)})",
                f"⚠️ Hazards ({len(selected.blackspots)})",
            ]
        )

        with tab_dining:
            st.caption(
                f"Tap **Show on Map** to zoom straight to any restaurant near **{selected.destination_name}**."
            )
            for rec in selected.dining_recommendations:
                v = rec.venue
                fit_pill = (
                    _render_pill(f"Fits {request.group_size} pax", "#DCFCE7", "#166534")
                    if rec.capacity_fit
                    else _render_pill(
                        f"Best for {v.min_group_size}-{v.max_group_size} pax",
                        "#F1F5F9",
                        "#475569",
                    )
                )
                is_exposed = "exposure" in rec.seating_note.lower()
                s_bg = "#FEE2E2" if is_exposed else "#E0F2FE"
                s_fg = "#991B1B" if is_exposed else "#075985"
                st.markdown(
                    '<div class="bento-card">'
                    f'<div class="item-title">{v.name}</div>'
                    f'<div style="margin-bottom:0.3rem;">{fit_pill}{_render_pill(rec.seating_note, s_bg, s_fg)}</div>'
                    f'<div class="item-meta"><strong>{v.cuisine}</strong> · ~HK${v.avg_spend_hkd}/pax · ⭐ {v.rating:.1f}<br>'
                    f"📏 {rec.distance_m:.0f} m from hub · 🅿️ <strong>{v.nearby_bike_parking_slots}</strong> bike racks · TOPSIS {rec.score:.2f}</div>"
                    "</div>",
                    unsafe_allow_html=True,
                )
                if st.button(
                    f"📍 Show {v.name} on Map",
                    key=f"focus_din_{v.venue_id}",
                    use_container_width=True,
                ):
                    st.session_state.map_focus = {
                        "id": v.venue_id,
                        "category": "Dining",
                        "label": v.name,
                        "detail": f"{v.cuisine} · {v.min_group_size}-{v.max_group_size} pax · ~HK${v.avg_spend_hkd}",
                        "lat": v.lat,
                        "lon": v.lon,
                        "zoom": 15.8,
                    }
                    st.rerun()

        with tab_transit:
            st.caption(
                f"Nearby buses, MTR & minibuses at **{selected.destination_name}** after returning rental bikes."
            )
            for tr in selected.transit_exits:
                mode_color = {
                    "MTR": ("#EDE9FE", "#5B21B6"),
                    "BUS": ("#DBEAFE", "#1E40AF"),
                    "MINIBUS": ("#DCFCE7", "#166534"),
                }[tr.mode]
                routes_str = ", ".join(tr.routes)
                st.markdown(
                    '<div class="bento-card">'
                    f'<div class="item-title">{tr.stop_name}</div>'
                    f'<div style="margin-bottom:0.28rem;">{_render_pill(tr.mode, mode_color[0], mode_color[1])}'
                    f'{_render_pill(f"{tr.walk_minutes} min walk", "#F1F5F9", "#334155")}</div>'
                    f'<div class="item-meta"><strong>Routes:</strong> {routes_str}<br>'
                    f"<strong>To:</strong> {tr.destinations}</div>"
                    "</div>",
                    unsafe_allow_html=True,
                )
                if st.button(
                    f"📍 Show {tr.mode} Stop on Map",
                    key=f"focus_tr_{tr.transit_id}",
                    use_container_width=True,
                ):
                    st.session_state.map_focus = {
                        "id": tr.transit_id,
                        "category": tr.mode,
                        "label": tr.stop_name,
                        "detail": f"{tr.walk_minutes} min walk · {', '.join(tr.routes)}",
                        "lat": tr.lat,
                        "lon": tr.lon,
                        "zoom": 15.8,
                    }
                    st.rerun()

        with tab_safety:
            st.markdown("**Live / Simulated Weather Advisories**")
            for adv in selected.weather_advisories:
                st.markdown(f"- {adv}")

            st.markdown(
                f"**Accident Blackspots Along Route ({len(selected.blackspots)})**"
            )
            for spot in selected.blackspots:
                bg, fg, _ = SEVERITY_COLORS[spot.severity]
                st.markdown(
                    '<div class="bento-card">'
                    f'<div class="item-title">{spot.location_name}</div>'
                    f'<div style="margin-bottom:0.28rem;">{_render_pill(spot.severity, bg, fg)}</div>'
                    f'<div class="item-meta"><strong>Hazard:</strong> {spot.hazard_type}<br>'
                    f"<strong>Tip:</strong> {spot.rider_advisory}</div>"
                    "</div>",
                    unsafe_allow_html=True,
                )
                if st.button(
                    "📍 Locate Blackspot on Map",
                    key=f"focus_blk_{spot.blackspot_id}",
                    use_container_width=True,
                ):
                    st.session_state.map_focus = {
                        "id": spot.blackspot_id,
                        "category": f"{spot.severity} Blackspot",
                        "label": spot.location_name,
                        "detail": spot.rider_advisory,
                        "lat": spot.lat,
                        "lon": spot.lon,
                        "zoom": 15.4,
                    }
                    st.rerun()

    # Academic Comparison Expander (Approach 1 Baseline vs Approach 2 TOPSIS)
    with st.expander(
        "📊 Dissertation Evaluation: Compare Approach 2 (TOPSIS) vs Approach 1 (Baseline)"
    ):
        comp_rows = []
        m1_by_hub = {r.destination_hub_id: r for r in m1_results}
        for r2 in m2_results:
            r1 = m1_by_hub[r2.destination_hub_id]
            d1 = r1.dining_recommendations[0] if r1.dining_recommendations else None
            d2 = r2.dining_recommendations[0] if r2.dining_recommendations else None
            comp_rows.append(
                {
                    "Destination": r2.destination_name,
                    "Dist (km)": r2.distance_km,
                    "M1 Min": r1.estimated_minutes,
                    "M2 Min": r2.estimated_minutes,
                    "M1 Blocked?": "Yes" if r1.weather_blocked else "No",
                    "M2 Risk": r2.risk_score,
                    "M1 Dining Fits?": "Yes" if (d1 and d1.capacity_fit) else "No",
                    "M2 Dining Fits?": "Yes" if (d2 and d2.capacity_fit) else "No",
                    "M2 TOPSIS": r2.recommendation_score,
                }
            )
        st.dataframe(pd.DataFrame(comp_rows), use_container_width=True, hide_index=True)


def main() -> None:
    st.set_page_config(
        page_title="NTE Cycle Compass",
        page_icon="🚲",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    _init_session_state()

    base_bundle = load_base_bundle()
    if st.session_state.page == "planner":
        render_planner_page()
    else:
        render_results_page(base_bundle)


if __name__ == "__main__":
    main()