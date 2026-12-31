"""Meteorological risk modelling and wind-vector advisories.

Computes a continuous Cycling Risk Index (0-100) from Hong Kong Observatory
(HKO) station metrics, including wind-route angle analysis for headwind
and crosswind alerts relevant to exposed coastal tracks.
"""

from __future__ import annotations

import math
from typing import Literal

from pydantic import BaseModel

from src.schemas import CyclingSegment, SeverityLevel, WeatherSnapshot

WindRelation = Literal["HEADWIND", "CROSSWIND", "TAILWIND", "CALM"]

_COMPASS_DEG: dict[str, float] = {
    "N": 0.0,
    "NORTH": 0.0,
    "NNE": 22.5,
    "NORTH-NORTHEAST": 22.5,
    "NE": 45.0,
    "NORTHEAST": 45.0,
    "ENE": 67.5,
    "EAST-NORTHEAST": 67.5,
    "E": 90.0,
    "EAST": 90.0,
    "ESE": 112.5,
    "EAST-SOUTHEAST": 112.5,
    "SE": 135.0,
    "SOUTHEAST": 135.0,
    "SSE": 157.5,
    "SOUTH-SOUTHEAST": 157.5,
    "S": 180.0,
    "SOUTH": 180.0,
    "SSW": 202.5,
    "SOUTH-SOUTHWEST": 202.5,
    "SW": 225.0,
    "SOUTHWEST": 225.0,
    "WSW": 247.5,
    "WEST-SOUTHWEST": 247.5,
    "W": 270.0,
    "WEST": 270.0,
    "WNW": 292.5,
    "WEST-NORTHWEST": 292.5,
    "NW": 315.0,
    "NORTHWEST": 315.0,
    "NNW": 337.5,
    "NORTH-NORTHWEST": 337.5,
}

_EXTREME_WARNING_KEYWORDS = (
    "BLACK RAINSTORM",
    "RED RAINSTORM",
    "NO. 8",
    "NO. 9",
    "NO. 10",
    "GALE OR STORM",
)
_HIGH_WARNING_KEYWORDS = (
    "AMBER RAINSTORM",
    "THUNDERSTORM",
    "NO. 3",
    "STRONG WIND",
    "LANDSLIP",
    "FLOODING",
)
_MODERATE_WARNING_KEYWORDS = (
    "VERY HOT",
    "COLD WEATHER",
    "NO. 1",
    "STRONG MONSOON",
)


class SegmentRiskResult(BaseModel):
    """Weather risk assessment for a single cycling segment."""

    segment_id: str
    station_name: str
    risk_score: float
    severity: SeverityLevel
    wind_relation: WindRelation
    effective_headwind_kmh: float
    prefer_indoor_dining: bool
    advisories: list[str]


def classify_severity(score: float) -> SeverityLevel:
    """Map a 0-100 risk score into an interpretable safety tier."""
    if score >= 75.0:
        return "EXTREME"
    if score >= 50.0:
        return "HIGH"
    if score >= 25.0:
        return "MODERATE"
    return "LOW"


def parse_wind_direction_deg(direction_text: str) -> float | None:
    """Convert an HKO compass string to meteorological bearing degrees."""
    cleaned = direction_text.strip().upper()
    if not cleaned or cleaned in ("VARIABLE", "CALM", "N/A"):
        return None
    return _COMPASS_DEG.get(cleaned)


def compute_wind_relation(
    wind_direction: str,
    route_bearing_deg: float,
    mean_wind_kmh: float,
) -> tuple[WindRelation, float]:
    """Classify wind relative to travel direction and return headwind component."""
    if mean_wind_kmh < 5.0:
        return "CALM", 0.0

    wind_from_deg = parse_wind_direction_deg(wind_direction)
    if wind_from_deg is None:
        return "CROSSWIND", round(mean_wind_kmh * 0.2, 2)

    angle_diff = abs((wind_from_deg - route_bearing_deg + 180.0) % 360.0 - 180.0)
    headwind_component = max(
        0.0, mean_wind_kmh * math.cos(math.radians(angle_diff))
    )

    if angle_diff <= 45.0:
        return "HEADWIND", round(headwind_component, 2)
    if angle_diff >= 135.0:
        return "TAILWIND", 0.0
    return "CROSSWIND", round(headwind_component, 2)


def assess_segment_weather_risk(
    segment: CyclingSegment,
    weather: WeatherSnapshot,
) -> SegmentRiskResult:
    """Compute the Cycling Risk Index (0-100) and plain-language advisories."""
    advisories: list[str] = []
    exposure_factor = 1.0 - (0.35 * segment.shade_ratio)

    # 1. Rainfall sub-score (0-35 points)
    rain = weather.rainfall_mm
    if rain <= 0.0:
        rain_score = 0.0
    elif rain <= 2.0:
        rain_score = 8.0
        advisories.append("Light rain reported: roads and subway ramps may be slick.")
    elif rain <= 10.0:
        rain_score = 18.0
        advisories.append("Moderate rain: brake early and reduce speed on bends.")
    elif rain <= 30.0:
        rain_score = 28.0
        advisories.append("Heavy rain: visibility is low; consider pausing your ride.")
    else:
        rain_score = 35.0
        advisories.append("Torrential rain: unsafe for leisure cycling.")

    # 2. Wind & gust sub-score (0-30 points)
    wind_rel, headwind_kmh = compute_wind_relation(
        weather.wind_direction, segment.bearing_deg, weather.mean_wind_kmh
    )
    gust_score = min(25.0, max(0.0, (weather.max_gust_kmh - 15.0) * 0.7))
    coastal_penalty = 0.0
    if segment.shade_ratio <= 0.45 and weather.max_gust_kmh >= 25.0:
        if wind_rel in ("CROSSWIND", "HEADWIND"):
            coastal_penalty = 5.0
            advisories.append(
                f"Exposed {wind_rel.lower()} gusts up to {weather.max_gust_kmh:.0f} km/h: "
                "grip handlebars firmly."
            )
    elif weather.max_gust_kmh >= 35.0:
        advisories.append(
            f"Strong gusts ({weather.max_gust_kmh:.0f} km/h) detected near "
            f"{weather.station_name}."
        )
    wind_score = min(30.0, gust_score + coastal_penalty)

    # 3. Heat & UV sub-score (0-20 points)
    heat_score = min(12.0, max(0.0, (weather.temperature_c - 27.0) * 1.6)) * exposure_factor
    uv_score = min(8.0, max(0.0, (weather.uv_index - 2.0) * 0.9)) * exposure_factor
    if weather.temperature_c >= 31.0:
        advisories.append(
            f"High heat ({weather.temperature_c:.1f} C): drink water every 20-30 minutes."
        )
    if weather.uv_index >= 6.0:
        advisories.append(
            f"High UV index ({weather.uv_index:.1f}): apply sunscreen on open stretches."
        )

    raw_score = rain_score + wind_score + heat_score + uv_score

    # 4. Active HKO warning floor overrides
    upper_warnings = [w.upper() for w in weather.active_warnings]
    for warn_text in weather.active_warnings:
        advisories.append(f"HKO Warning active: {warn_text}.")

    if any(k in w for w in upper_warnings for k in _EXTREME_WARNING_KEYWORDS):
        raw_score = max(raw_score, 90.0)
    elif any(k in w for w in upper_warnings for k in _HIGH_WARNING_KEYWORDS):
        raw_score = max(raw_score, 65.0)
    elif any(k in w for w in upper_warnings for k in _MODERATE_WARNING_KEYWORDS):
        raw_score = max(raw_score + 12.0, 35.0)

    final_score = round(min(100.0, raw_score), 1)
    severity = classify_severity(final_score)

    if not advisories:
        advisories.append("Clear riding conditions along this segment.")

    prefer_indoor = (
        rain >= 1.0
        or weather.temperature_c >= 31.5
        or weather.max_gust_kmh >= 35.0
        or severity in ("HIGH", "EXTREME")
    )

    return SegmentRiskResult(
        segment_id=segment.segment_id,
        station_name=weather.station_name,
        risk_score=final_score,
        severity=severity,
        wind_relation=wind_rel,
        effective_headwind_kmh=headwind_kmh,
        prefer_indoor_dining=prefer_indoor,
        advisories=advisories,
    )