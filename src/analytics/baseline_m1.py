"""Approach 1: Rule-based threshold baseline recommender.

Uses fixed solo riding speed (15 km/h), binary weather blocking rules, and
distance-only nearby dining sorting without group-capacity or parking weights.
"""

from __future__ import annotations

from src.analytics.common import (
    DiningRecommendation,
    NTEDataBundle,
    RouteRecommendation,
    get_candidate_paths,
    haversine_meters,
)
from src.analytics.pace_model import BASELINE_FIXED_SPEED_KMH, calculate_baseline_max_km
from src.schemas import AccidentBlackspot, UserRideRequest


def run_baseline_m1(
    request: UserRideRequest,
    bundle: NTEDataBundle,
) -> list[RouteRecommendation]:
    """Evaluate candidate routes using Approach 1 static baseline logic."""
    max_km = calculate_baseline_max_km(request)
    candidate_paths = get_candidate_paths(request.start_hub_id, bundle.segments_by_id)
    results: list[RouteRecommendation] = []

    for dest_hub_id, segments in candidate_paths.items():
        end_seg = segments[-1]
        total_km = round(sum(s.distance_km for s in segments), 2)
        travel_km = total_km * 2.0 if request.round_trip else total_km
        est_minutes = int(round((travel_km / BASELINE_FIXED_SPEED_KMH) * 60.0))
        reachable = total_km <= max_km

        # Binary rule-based weather block
        blocked = False
        advisories: list[str] = []
        for seg in segments:
            weather = bundle.weather_by_station.get(seg.hko_station)
            if not weather:
                continue
            if (
                weather.rainfall_mm >= 5.0
                or weather.max_gust_kmh >= 40.0
                or len(weather.active_warnings) > 0
            ):
                blocked = True
                advisories.append(
                    f"Binary block triggered at {seg.hko_station} station."
                )

        if not advisories:
            advisories.append("Passed static baseline threshold.")

        # Distance-only restaurant sorting (ignores capacity, parking, rain)
        dining_recs: list[DiningRecommendation] = []
        for venue in bundle.dining_by_hub.get(dest_hub_id, []):
            dist_m = haversine_meters(
                end_seg.end_lat, end_seg.end_lon, venue.lat, venue.lon
            )
            cap_fit = venue.min_group_size <= request.group_size <= venue.max_group_size
            dining_recs.append(
                DiningRecommendation(
                    venue=venue,
                    distance_m=dist_m,
                    capacity_fit=cap_fit,
                    score=round(max(0.0, 1.0 - dist_m / 1500.0), 3),
                    seating_note="Ranked by distance only",
                )
            )
        dining_recs.sort(key=lambda d: d.distance_m)

        # Collect blackspots & transit exits for fair structural comparison
        spots: list[AccidentBlackspot] = []
        for seg in segments:
            spots.extend(bundle.blackspots_by_segment.get(seg.segment_id, []))
        transits = sorted(
            bundle.transit_by_hub.get(dest_hub_id, []),
            key=lambda t: t.walk_minutes,
        )

        baseline_score = 0.0 if (not reachable or blocked) else round(
            min(1.0, total_km / max(0.1, max_km)), 3
        )

        results.append(
            RouteRecommendation(
                approach="APPROACH_1_BASELINE",
                destination_hub_id=dest_hub_id,
                destination_name=end_seg.end_hub_name,
                segment_ids=[s.segment_id for s in segments],
                cluster_label="Unclustered",
                distance_km=total_km,
                estimated_minutes=est_minutes,
                reachable_in_time=reachable,
                weather_blocked=blocked,
                risk_score=100.0 if blocked else 0.0,
                risk_severity="HIGH" if blocked else "LOW",
                endpoint_bike_parking=end_seg.public_bike_parking_slots,
                recommendation_score=baseline_score,
                weather_advisories=list(dict.fromkeys(advisories)),
                blackspots=spots,
                transit_exits=transits,
                dining_recommendations=dining_recs,
            )
        )

    results.sort(
        key=lambda r: (not r.weather_blocked, r.reachable_in_time, r.recommendation_score),
        reverse=True,
    )
    return results