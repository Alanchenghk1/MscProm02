"""Group-adaptive pace and riding time estimation model.

Contrasts a fixed solo speed baseline (Approach 1) with a dynamic group pace
decay function incorporating rest buffers, elevation drag, and headwinds
(Approach 2).
"""

from __future__ import annotations

from src.schemas import UserRideRequest

BASELINE_FIXED_SPEED_KMH = 15.0
SOLO_LEISURE_SPEED_KMH = 14.0
MIN_GROUP_SPEED_KMH = 8.5


def estimate_group_speed_kmh(
    group_size: int,
    headwind_kmh: float = 0.0,
) -> float:
    """Estimate realistic leisure speed accounting for group size and headwind."""
    size_factor = max(0.0, 1.0 - 0.035 * max(0, group_size - 1))
    group_speed = max(MIN_GROUP_SPEED_KMH, SOLO_LEISURE_SPEED_KMH * size_factor)
    wind_drag = min(2.5, max(0.0, headwind_kmh * 0.08))
    return round(max(7.5, group_speed - wind_drag), 2)


def estimate_rest_buffer_minutes(group_size: int) -> int:
    """Estimate regrouping, water, and photo stop duration in minutes."""
    return min(40, 10 + 2 * max(0, group_size - 1))


def calculate_baseline_max_km(request: UserRideRequest) -> float:
    """Approach 1 fixed-speed distance limit without rest buffers."""
    hours = request.available_minutes / 60.0
    total_km = BASELINE_FIXED_SPEED_KMH * hours
    return round(total_km / 2.0 if request.round_trip else total_km, 2)


def calculate_adaptive_max_km(
    request: UserRideRequest,
    headwind_kmh: float = 0.0,
) -> float:
    """Approach 2 max reachable distance based on group pace and rest time."""
    rest_min = estimate_rest_buffer_minutes(request.group_size)
    active_min = max(15, request.available_minutes - rest_min)
    speed_kmh = estimate_group_speed_kmh(request.group_size, headwind_kmh)
    total_km = speed_kmh * (active_min / 60.0)
    return round(total_km / 2.0 if request.round_trip else total_km, 2)


def estimate_ride_minutes(
    distance_km: float,
    group_size: int,
    elevation_gain_m: float = 0.0,
    headwind_kmh: float = 0.0,
    round_trip: bool = False,
) -> int:
    """Estimate total leisure trip duration including climbs and regrouping."""
    speed_kmh = estimate_group_speed_kmh(group_size, headwind_kmh)
    travel_km = distance_km * 2.0 if round_trip else distance_km
    climbing_penalty_min = (elevation_gain_m * (2.0 if round_trip else 1.0)) * 0.12
    riding_min = (travel_km / speed_kmh) * 60.0
    rest_min = estimate_rest_buffer_minutes(group_size)
    return int(round(riding_min + climbing_penalty_min + rest_min))