"""Data schemas for the NTE Cycle Compass analytical pipeline.

All models use Pydantic v2 for strict runtime validation across ingestion,
risk modelling, recommendation scoring, and UI rendering.
"""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


SeverityLevel = Literal["LOW", "MODERATE", "HIGH", "EXTREME"]
TransitMode = Literal["BUS", "MTR", "MINIBUS"]
GroupBucket = Literal["SOLO_DUO", "SMALL_GROUP", "LARGE_GROUP"]


class UserRideRequest(BaseModel):
    """Validated leisure rider inputs from the trip planner interface."""

    start_hub_id: str = Field(default="TW_HUB", description="Starting cycling hub ID.")
    group_size: int = Field(..., ge=1, le=20, description="Total number of cyclists.")
    available_minutes: int = Field(
        ..., ge=30, le=360, description="Total leisure time budget in minutes."
    )
    round_trip: bool = Field(
        default=False,
        description="False for one-way ride with bike return and transit exit.",
    )


class WeatherSnapshot(BaseModel):
    """Station-level meteorological snapshot sourced from HKO Open Data."""

    station_name: str
    recorded_at: datetime
    temperature_c: float
    humidity_pct: float
    rainfall_mm: float = 0.0
    uv_index: float = 0.0
    mean_wind_kmh: float = 0.0
    max_gust_kmh: float = 0.0
    wind_direction: str = "Variable"
    active_warnings: list[str] = Field(default_factory=list)
    is_live_data: bool = True


class AccidentBlackspot(BaseModel):
    """Verified cycling hazard or accident-prone location along a segment."""

    blackspot_id: str
    segment_id: str
    location_name: str
    lat: float
    lon: float
    hazard_type: str
    severity: SeverityLevel
    rider_advisory: str


class TransitExitPoint(BaseModel):
    """Public transport departure point near a route endpoint."""

    transit_id: str
    hub_id: str
    stop_name: str
    mode: TransitMode
    routes: list[str]
    destinations: str
    walk_minutes: int
    lat: float
    lon: float
    bike_return_nearby: bool = True


class CyclingSegment(BaseModel):
    """Standardised New Territories East cycling corridor segment."""

    segment_id: str
    name: str
    start_hub_id: str
    end_hub_id: str
    end_hub_name: str
    distance_km: float = Field(..., gt=0)
    cumulative_km_from_tw: float = Field(..., ge=0)
    bearing_deg: float = Field(..., ge=0, lt=360)
    elevation_gain_m: float = Field(..., ge=0)
    shade_ratio: float = Field(..., ge=0.0, le=1.0)
    seamlessness_score: float = Field(
        ..., ge=1.0, le=5.0, description="5.0 = fully separated flat track."
    )
    hko_station: str
    public_bike_parking_slots: int = Field(..., ge=0)
    start_lat: float
    start_lon: float
    end_lat: float
    end_lon: float
    waypoints: list[list[float]] = Field(
        default_factory=list,
        description="Ordered [lon, lat] coordinates hugging the actual cycling track.",
    )


class DiningVenue(BaseModel):
    """Curated nearby dining venue tagged with group capacity and parking."""

    venue_id: str
    hub_id: str
    name: str
    cuisine: str
    min_group_size: int = Field(..., ge=1)
    max_group_size: int = Field(..., ge=1)
    group_bucket: GroupBucket
    avg_spend_hkd: int = Field(..., gt=0)
    rating: float = Field(..., ge=1.0, le=5.0)
    outdoor_seating: bool
    nearby_bike_parking_slots: int = Field(..., ge=0)
    lat: float
    lon: float