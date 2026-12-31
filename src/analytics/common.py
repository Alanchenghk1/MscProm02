"""Shared data loaders, corridor topology, spatial helpers, and output models."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from src.schemas import (
    AccidentBlackspot,
    CyclingSegment,
    DiningVenue,
    SeverityLevel,
    TransitExitPoint,
    WeatherSnapshot,
)

DEFAULT_DATA_DIR = Path("data/processed")

# Ordered hub-to-segment mapping along the New Territories East corridor
CORRIDOR_PATHS_FROM_TW: dict[str, list[str]] = {
    "ST_HUB": ["SEG_01"],
    "MOS_HUB": ["SEG_01", "SEG_02"],
    "WKS_HUB": ["SEG_01", "SEG_02", "SEG_06"],
    "SP_HUB": ["SEG_01", "SEG_03"],
    "TP_HUB": ["SEG_01", "SEG_03", "SEG_04"],
    "TPM_HUB": ["SEG_01", "SEG_03", "SEG_04", "SEG_08"],
    "TMT_HUB": ["SEG_01", "SEG_03", "SEG_04", "SEG_05"],
    "DAM_HUB": ["SEG_01", "SEG_03", "SEG_04", "SEG_05", "SEG_07"],
    "SS_HUB": ["SEG_01", "SEG_03", "SEG_04", "SEG_08", "SEG_09"],
}


class NTEDataBundle(BaseModel):
    """Validated in-memory dataset bundle used by both analytical approaches."""

    weather_by_station: dict[str, WeatherSnapshot]
    segments_by_id: dict[str, CyclingSegment]
    blackspots_by_segment: dict[str, list[AccidentBlackspot]]
    transit_by_hub: dict[str, list[TransitExitPoint]]
    dining_by_hub: dict[str, list[DiningVenue]]


class DiningRecommendation(BaseModel):
    """Ranked restaurant recommendation near the route endpoint."""

    venue: DiningVenue
    distance_m: float
    capacity_fit: bool
    score: float
    seating_note: str


class RouteRecommendation(BaseModel):
    """Unified output structure comparing Approach 1 and Approach 2."""

    approach: Literal["APPROACH_1_BASELINE", "APPROACH_2_TOPSIS"]
    destination_hub_id: str
    destination_name: str
    segment_ids: list[str]
    cluster_label: str
    distance_km: float
    estimated_minutes: int
    reachable_in_time: bool
    weather_blocked: bool
    risk_score: float
    risk_severity: SeverityLevel
    endpoint_bike_parking: int
    recommendation_score: float
    weather_advisories: list[str]
    blackspots: list[AccidentBlackspot]
    transit_exits: list[TransitExitPoint]
    dining_recommendations: list[DiningRecommendation]


def load_data_bundle(data_dir: Path = DEFAULT_DATA_DIR) -> NTEDataBundle:
    """Load validated JSON tables produced by the ingestion pipeline."""

    def _read_json(filename: str) -> list[dict]:
        with (data_dir / filename).open("r", encoding="utf-8") as f:
            return json.load(f)

    weather = [WeatherSnapshot(**r) for r in _read_json("weather_snapshots.json")]
    segments = [CyclingSegment(**r) for r in _read_json("cycling_segments.json")]
    blackspots = [
        AccidentBlackspot(**r) for r in _read_json("accident_blackspots.json")
    ]
    transits = [TransitExitPoint(**r) for r in _read_json("transit_exits.json")]
    dining = [DiningVenue(**r) for r in _read_json("dining_venues.json")]

    blackspots_map: dict[str, list[AccidentBlackspot]] = {}
    for spot in blackspots:
        blackspots_map.setdefault(spot.segment_id, []).append(spot)

    transit_map: dict[str, list[TransitExitPoint]] = {}
    for exit_pt in transits:
        transit_map.setdefault(exit_pt.hub_id, []).append(exit_pt)

    dining_map: dict[str, list[DiningVenue]] = {}
    for venue in dining:
        dining_map.setdefault(venue.hub_id, []).append(venue)

    return NTEDataBundle(
        weather_by_station={w.station_name: w for w in weather},
        segments_by_id={s.segment_id: s for s in segments},
        blackspots_by_segment=blackspots_map,
        transit_by_hub=transit_map,
        dining_by_hub=dining_map,
    )


def get_candidate_paths(
    start_hub_id: str,
    segments_by_id: dict[str, CyclingSegment],
) -> dict[str, list[CyclingSegment]]:
    """Return all valid forward routes starting from the selected hub."""
    paths: dict[str, list[CyclingSegment]] = {}
    for dest_hub_id, seg_ids in CORRIDOR_PATHS_FROM_TW.items():
        if start_hub_id == "TW_HUB":
            selected = seg_ids
        else:
            start_idx = None
            for i, sid in enumerate(seg_ids):
                if segments_by_id[sid].start_hub_id == start_hub_id:
                    start_idx = i
                    break
            if start_idx is None:
                continue
            selected = seg_ids[start_idx:]
        if selected:
            paths[dest_hub_id] = [segments_by_id[sid] for sid in selected]
    return paths


def haversine_meters(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Compute straight-line geodesic distance between two coordinates in metres."""
    earth_r = 6_371_000.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    d_phi = math.radians(lat2 - lat1)
    d_lambda = math.radians(lon2 - lon1)
    a = (
        math.sin(d_phi / 2.0) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(d_lambda / 2.0) ** 2
    )
    return round(2.0 * earth_r * math.atan2(math.sqrt(a), math.sqrt(1.0 - a)), 1)

