"""Automated unit tests for NTE Cycle Compass core analytics."""

from __future__ import annotations

from datetime import datetime, timezone

import numpy as np

from src.analytics.baseline_m1 import run_baseline_m1
from src.analytics.common import load_data_bundle
from src.analytics.pace_model import (
    calculate_adaptive_max_km,
    estimate_group_speed_kmh,
)
from src.analytics.topsis_m2 import run_topsis_m2, topsis_rank
from src.analytics.weather_risk import (
    assess_segment_weather_risk,
    compute_wind_relation,
)
from src.schemas import UserRideRequest, WeatherSnapshot


def _make_weather(
    station: str,
    rain: float = 0.0,
    gust: float = 18.0,
    temp: float = 24.0,
    warnings: list[str] | None = None,
) -> WeatherSnapshot:
    return WeatherSnapshot(
        station_name=station,
        recorded_at=datetime.now(timezone.utc),
        temperature_c=temp,
        humidity_pct=65.0,
        rainfall_mm=rain,
        uv_index=5.0,
        mean_wind_kmh=max(5.0, gust * 0.65),
        max_gust_kmh=gust,
        wind_direction="East",
        active_warnings=warnings or [],
        is_live_data=False,
    )


def test_wind_relation_physics() -> None:
    rel_head, hw = compute_wind_relation("East", 90.0, 20.0)
    assert rel_head == "HEADWIND"
    assert hw > 19.0

    rel_tail, tw = compute_wind_relation("East", 270.0, 20.0)
    assert rel_tail == "TAILWIND"
    assert tw == 0.0

    rel_cross, _ = compute_wind_relation("East", 0.0, 20.0)
    assert rel_cross == "CROSSWIND"


def test_group_pace_decelerates_with_group_size() -> None:
    assert estimate_group_speed_kmh(8) < estimate_group_speed_kmh(2)
    req_duo = UserRideRequest(group_size=2, available_minutes=120)
    req_large = UserRideRequest(group_size=8, available_minutes=120)
    assert calculate_adaptive_max_km(req_large) < calculate_adaptive_max_km(req_duo)


def test_weather_risk_escalates_on_rain_and_warnings() -> None:
    bundle = load_data_bundle()
    seg = bundle.segments_by_id["SEG_05"]

    calm = assess_segment_weather_risk(seg, _make_weather("Tai Mei Tuk"))
    storm = assess_segment_weather_risk(
        seg,
        _make_weather(
            "Tai Mei Tuk",
            rain=35.0,
            gust=55.0,
            warnings=["Red Rainstorm Warning Signal"],
        ),
    )
    assert calm.risk_score < 25.0
    assert storm.severity == "EXTREME"
    assert storm.prefer_indoor_dining is True


def test_topsis_handles_zero_variance_without_nan() -> None:
    mat = np.array([[5.0, 10.0], [5.0, 10.0]])
    scores = topsis_rank(mat, np.array([0.5, 0.5]), [True, True])
    assert not np.isnan(scores).any()
    assert np.allclose(scores, [0.5, 0.5])


def test_approach_1_and_2_return_complete_recommendations() -> None:
    bundle = load_data_bundle()
    # Simulate rainy day across all stations
    bundle.weather_by_station = {
        st: _make_weather(st, rain=6.0, gust=30.0)
        for st in bundle.weather_by_station
    }
    req = UserRideRequest(group_size=6, available_minutes=150, round_trip=False)

    m1_res = run_baseline_m1(req, bundle)
    m2_res = run_topsis_m2(req, bundle)

    assert len(m1_res) == 9
    assert len(m2_res) == 9

    # Approach 2 prioritises capacity-appropriate indoor dining in rain
    top_m2 = m2_res[0]
    assert len(top_m2.blackspots) >= 1
    assert len(top_m2.transit_exits) >= 1
    assert top_m2.dining_recommendations[0].capacity_fit is True
    assert top_m2.dining_recommendations[0].venue.outdoor_seating is False


def test_intermediate_start_hub_supported() -> None:
    bundle = load_data_bundle()
    req = UserRideRequest(
        start_hub_id="ST_HUB", group_size=2, available_minutes=90, round_trip=False
    )
    m2_res = run_topsis_m2(req, bundle)
    dest_ids = {r.destination_hub_id for r in m2_res}
    assert "ST_HUB" not in dest_ids
    assert "SP_HUB" in dest_ids
    assert "MOS_HUB" in dest_ids