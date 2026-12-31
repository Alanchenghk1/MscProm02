"""48-Scenario Empirical Benchmark Simulator (Approach 1 vs Approach 2).

Executes a full factorial experiment across:
  - 4 weather regimes (Clear Sunny, Hot & High UV, Rainy & Windy, Red Rainstorm)
  - 4 group sizes (2, 4, 6, 10 riders)
  - 3 leisure time budgets (90, 150, 240 minutes)
Total = 4 x 4 x 3 = 48 scenarios x 2 approaches = 96 evaluated runs.

Exports clean CSV artefacts to data/processed/ for Chapter 4 statistical
analysis in Python, R, and Tableau Public.
"""

from __future__ import annotations

import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src.analytics.baseline_m1 import run_baseline_m1
from src.analytics.common import (
    DEFAULT_DATA_DIR,
    NTEDataBundle,
    RouteRecommendation,
    load_data_bundle,
)
from src.analytics.pace_model import estimate_ride_minutes
from src.analytics.topsis_m2 import run_topsis_m2
from src.analytics.weather_risk import assess_segment_weather_risk
from src.schemas import UserRideRequest, WeatherSnapshot

WEATHER_SCENARIOS: dict[str, dict] = {
    "CLEAR_SUNNY": {
        "temp": 23.5,
        "hum": 62.0,
        "rain": 0.0,
        "uv": 4.0,
        "wind": 12.0,
        "gust": 18.0,
        "dir": "NE",
        "warnings": [],
        "is_extreme": False,
        "prefer_indoor": False,
    },
    "HOT_HIGH_UV": {
        "temp": 33.2,
        "hum": 78.0,
        "rain": 0.0,
        "uv": 9.0,
        "wind": 10.0,
        "gust": 16.0,
        "dir": "SE",
        "warnings": ["Very Hot Weather Warning"],
        "is_extreme": False,
        "prefer_indoor": True,
    },
    "RAINY_WINDY": {
        "temp": 25.0,
        "hum": 91.0,
        "rain": 6.0,
        "uv": 2.0,
        "wind": 20.0,
        "gust": 32.0,
        "dir": "East",
        "warnings": [],
        "is_extreme": False,
        "prefer_indoor": True,
    },
    "RED_RAINSTORM": {
        "temp": 24.0,
        "hum": 96.0,
        "rain": 38.0,
        "uv": 0.5,
        "wind": 34.0,
        "gust": 56.0,
        "dir": "East",
        "warnings": ["Red Rainstorm Warning Signal", "Thunderstorm Warning"],
        "is_extreme": True,
        "prefer_indoor": True,
    },
}

GROUP_SIZES: tuple[int, ...] = (2, 4, 6, 10)
TIME_BUDGETS_MIN: tuple[int, ...] = (90, 150, 240)


def _build_weather_map(
    station_names: list[str],
    scenario_key: str,
) -> dict[str, WeatherSnapshot]:
    """Build deterministic station weather snapshots for a given scenario."""
    cfg = WEATHER_SCENARIOS[scenario_key]
    now_utc = datetime.now(timezone.utc)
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
            active_warnings=list(cfg["warnings"]),
            is_live_data=False,
        )
        for st in station_names
    }


def _compute_realistic_minutes(
    rec: RouteRecommendation,
    request: UserRideRequest,
    bundle: NTEDataBundle,
) -> int:
    """Compute realistic group travel duration (ground-truth feasibility check)."""
    segs = [bundle.segments_by_id[sid] for sid in rec.segment_ids]
    total_km = sum(s.distance_km for s in segs)
    total_elev = sum(s.elevation_gain_m for s in segs)
    headwinds = []
    for seg in segs:
        weather = bundle.weather_by_station.get(seg.hko_station)
        if weather:
            risk = assess_segment_weather_risk(seg, weather)
            headwinds.append(risk.effective_headwind_kmh)
    avg_hw = float(np.mean(headwinds)) if headwinds else 0.0
    return estimate_ride_minutes(
        distance_km=total_km,
        group_size=request.group_size,
        elevation_gain_m=total_elev,
        headwind_kmh=avg_hw,
        round_trip=request.round_trip,
    )


def _extract_run_record(
    scenario_id: str,
    weather_key: str,
    request: UserRideRequest,
    approach_label: str,
    recs: list[RouteRecommendation],
    latency_ms: float,
    bundle: NTEDataBundle,
) -> dict:
    """Extract standardised KPI row for the top-ranked recommendation."""
    top = recs[0]
    cfg = WEATHER_SCENARIOS[weather_key]
    true_min = _compute_realistic_minutes(top, request, bundle)
    time_feasible_true = true_min <= request.available_minutes
    schedule_overrun_min = max(0, true_min - request.available_minutes)

    # Extreme storms must be blocked; non-extreme weather should provide graded advice
    if cfg["is_extreme"]:
        safety_compliant = bool(top.weather_blocked)
        false_lockout = False
    else:
        safety_compliant = not bool(top.weather_blocked)
        false_lockout = bool(top.weather_blocked)

    top_dining = top.dining_recommendations[0] if top.dining_recommendations else None
    dining_capacity_fit = bool(top_dining.capacity_fit) if top_dining else False
    if top_dining is None:
        dining_weather_fit = False
    elif cfg["prefer_indoor"]:
        dining_weather_fit = not bool(top_dining.venue.outdoor_seating)
    else:
        dining_weather_fit = True

    return {
        "scenario_id": scenario_id,
        "weather_scenario": weather_key,
        "is_extreme_weather": cfg["is_extreme"],
        "group_size": request.group_size,
        "available_minutes": request.available_minutes,
        "approach": approach_label,
        "latency_ms": round(latency_ms, 4),
        "top_hub_id": top.destination_hub_id,
        "top_destination": top.destination_name,
        "cluster_label": top.cluster_label,
        "distance_km": top.distance_km,
        "reported_minutes": top.estimated_minutes,
        "realistic_minutes": true_min,
        "schedule_overrun_min": schedule_overrun_min,
        "time_feasible_true": time_feasible_true,
        "weather_blocked": top.weather_blocked,
        "false_lockout": false_lockout,
        "safety_compliant": safety_compliant,
        "risk_score": top.risk_score,
        "risk_severity": top.risk_severity,
        "recommendation_score": top.recommendation_score,
        "top_dining_name": top_dining.venue.name if top_dining else "None",
        "dining_capacity_fit": dining_capacity_fit,
        "dining_weather_fit": dining_weather_fit,
        "dining_bike_parking": (
            top_dining.venue.nearby_bike_parking_slots if top_dining else 0
        ),
        "endpoint_bike_parking": top.endpoint_bike_parking,
        "blackspots_warned": len(top.blackspots),
        "transit_exits_count": len(top.transit_exits),
    }


def run_48_scenario_benchmark(
    data_dir: Path = DEFAULT_DATA_DIR,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run all 48 scenarios across Approach 1 and Approach 2 and export CSVs."""
    base_bundle = load_data_bundle(data_dir)
    station_names = list(base_bundle.weather_by_station.keys())
    rows: list[dict] = []

    scenario_counter = 0
    for weather_key in WEATHER_SCENARIOS:
        weather_map = _build_weather_map(station_names, weather_key)
        scenario_bundle = base_bundle.model_copy(
            update={"weather_by_station": weather_map}
        )

        for group_size in GROUP_SIZES:
            for available_min in TIME_BUDGETS_MIN:
                scenario_counter += 1
                scenario_id = f"SCN_{scenario_counter:02d}"
                req = UserRideRequest(
                    start_hub_id="TW_HUB",
                    group_size=group_size,
                    available_minutes=available_min,
                    round_trip=False,
                )

                # Approach 1: Static Baseline
                t0 = time.perf_counter()
                m1_recs = run_baseline_m1(req, scenario_bundle)
                m1_ms = (time.perf_counter() - t0) * 1000.0
                rows.append(
                    _extract_run_record(
                        scenario_id,
                        weather_key,
                        req,
                        "APPROACH_1_BASELINE",
                        m1_recs,
                        m1_ms,
                        scenario_bundle,
                    )
                )

                # Approach 2: K-Means + TOPSIS
                t1 = time.perf_counter()
                m2_recs = run_topsis_m2(req, scenario_bundle)
                m2_ms = (time.perf_counter() - t1) * 1000.0
                rows.append(
                    _extract_run_record(
                        scenario_id,
                        weather_key,
                        req,
                        "APPROACH_2_TOPSIS",
                        m2_recs,
                        m2_ms,
                        scenario_bundle,
                    )
                )

    detail_df = pd.DataFrame(rows)

    # Paired summary table for Chapter 4
    summary_rows = []
    for approach_name, grp in detail_df.groupby("approach"):
        non_extreme = grp[~grp["is_extreme_weather"]]
        extreme = grp[grp["is_extreme_weather"]]
        summary_rows.append(
            {
                "approach": approach_name,
                "total_scenarios": len(grp),
                "mean_latency_ms": round(float(grp["latency_ms"].mean()), 4),
                "p95_latency_ms": round(float(grp["latency_ms"].quantile(0.95)), 4),
                "extreme_storm_block_rate_pct": round(
                    float(extreme["weather_blocked"].mean()) * 100.0, 2
                ),
                "non_extreme_false_lockout_pct": round(
                    float(non_extreme["false_lockout"].mean()) * 100.0, 2
                ),
                "overall_safety_compliance_pct": round(
                    float(grp["safety_compliant"].mean()) * 100.0, 2
                ),
                "true_time_feasibility_pct": round(
                    float(non_extreme["time_feasible_true"].mean()) * 100.0, 2
                ),
                "mean_schedule_overrun_min": round(
                    float(non_extreme["schedule_overrun_min"].mean()), 2
                ),
                "dining_capacity_match_pct": round(
                    float(grp["dining_capacity_fit"].mean()) * 100.0, 2
                ),
                "dining_weather_fit_pct": round(
                    float(grp["dining_weather_fit"].mean()) * 100.0, 2
                ),
                "mean_dining_bike_parking": round(
                    float(grp["dining_bike_parking"].mean()), 1
                ),
            }
        )
    summary_df = pd.DataFrame(summary_rows)

    detail_path = data_dir / "simulation_48_scenarios.csv"
    summary_path = data_dir / "simulation_summary.csv"
    detail_df.to_csv(detail_path, index=False, encoding="utf-8")
    summary_df.to_csv(summary_path, index=False, encoding="utf-8")

    return detail_df, summary_df


if __name__ == "__main__":
    detail, summary = run_48_scenario_benchmark()
    print(f"Benchmark complete: {len(detail)} evaluated runs (48 scenarios x 2 approaches).")
    print("Exported:")
    print("  - data/processed/simulation_48_scenarios.csv")
    print("  - data/processed/simulation_summary.csv")
    print("\nSummary Comparison (Approach 1 vs Approach 2):")
    print(summary.to_string(index=False))