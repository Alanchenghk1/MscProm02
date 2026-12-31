"""Approach 2: K-Means + TOPSIS multi-criteria spatial recommender.

Integrates continuous HKO weather risk scoring, group-size pace decay,
K-Means cycling segment clustering, parking- and capacity-aware dining
matching, accident blackspot warnings, and endpoint transit exits.
"""

from __future__ import annotations

import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from src.analytics.common import (
    DiningRecommendation,
    NTEDataBundle,
    RouteRecommendation,
    get_candidate_paths,
    haversine_meters,
)
from src.analytics.pace_model import estimate_ride_minutes
from src.analytics.weather_risk import assess_segment_weather_risk, classify_severity
from src.schemas import AccidentBlackspot, CyclingSegment, UserRideRequest

_SEVERITY_RANK = {"EXTREME": 0, "HIGH": 1, "MODERATE": 2, "LOW": 3}


def topsis_rank(
    decision_matrix: np.ndarray,
    weights: np.ndarray,
    is_benefit: list[bool],
) -> np.ndarray:
    """Compute TOPSIS closeness coefficients (0-1) safely against zero variance."""
    matrix = np.asarray(decision_matrix, dtype=float)
    if matrix.ndim == 1:
        matrix = matrix.reshape(1, -1)
    n_rows, n_cols = matrix.shape
    if n_rows == 0:
        return np.array([], dtype=float)
    if n_rows == 1:
        return np.array([1.0], dtype=float)

    w = np.asarray(weights, dtype=float)
    w = w / np.sum(w)

    col_norms = np.linalg.norm(matrix, axis=0)
    col_norms = np.where(col_norms == 0.0, 1.0, col_norms)
    weighted = (matrix / col_norms) * w

    ideal_best = np.zeros(n_cols, dtype=float)
    ideal_worst = np.zeros(n_cols, dtype=float)
    for j in range(n_cols):
        if is_benefit[j]:
            ideal_best[j] = np.max(weighted[:, j])
            ideal_worst[j] = np.min(weighted[:, j])
        else:
            ideal_best[j] = np.min(weighted[:, j])
            ideal_worst[j] = np.max(weighted[:, j])

    d_best = np.linalg.norm(weighted - ideal_best, axis=1)
    d_worst = np.linalg.norm(weighted - ideal_worst, axis=1)
    denom = d_best + d_worst
    scores = np.where(denom == 0.0, 0.5, d_worst / np.where(denom == 0.0, 1.0, denom))
    return np.round(scores, 4)


def cluster_segments_kmeans(
    segments: list[CyclingSegment],
    n_clusters: int = 3,
) -> dict[str, str]:
    """Group cycling segments into interpretable difficulty tiers via K-Means."""
    if len(segments) < n_clusters:
        return {s.segment_id: "General Leisure" for s in segments}

    features = np.array(
        [
            [
                s.distance_km,
                s.elevation_gain_m,
                1.0 - s.shade_ratio,
                5.0 - s.seamlessness_score,
            ]
            for s in segments
        ],
        dtype=float,
    )
    scaled = StandardScaler().fit_transform(features)
    model = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    raw_labels = model.fit_predict(scaled)

    # Sort cluster IDs deterministically by mean elevation + distance burden
    cluster_burden: list[tuple[float, int]] = []
    for cid in range(n_clusters):
        members = [segments[i] for i in range(len(segments)) if raw_labels[i] == cid]
        avg_burden = float(np.mean([m.elevation_gain_m + m.distance_km * 2.0 for m in members]))
        cluster_burden.append((avg_burden, cid))
    cluster_burden.sort(key=lambda x: x[0])

    tier_names = ["Family Flat", "Coastal Cruise", "Endurance & Slopes"]
    label_map = {
        cid: tier_names[idx] if idx < len(tier_names) else f"Tier {idx + 1}"
        for idx, (_, cid) in enumerate(cluster_burden)
    }
    return {
        segments[i].segment_id: label_map[int(raw_labels[i])]
        for i in range(len(segments))
    }


def _rank_dining_topsis(
    hub_id: str,
    end_lat: float,
    end_lon: float,
    group_size: int,
    prefer_indoor: bool,
    bundle: NTEDataBundle,
) -> list[DiningRecommendation]:
    """Rank endpoint dining options within spatial buffer using TOPSIS."""
    venues = bundle.dining_by_hub.get(hub_id, [])
    if not venues:
        return []

    rows: list[list[float]] = []
    distances: list[float] = []
    cap_fits: list[bool] = []
    notes: list[str] = []

    for venue in venues:
        dist_m = haversine_meters(end_lat, end_lon, venue.lat, venue.lon)
        distances.append(dist_m)
        if venue.min_group_size <= group_size <= venue.max_group_size:
            cap_score = 1.0
            cap_fits.append(True)
        elif group_size < venue.min_group_size:
            cap_score = 1.0 / (1.0 + (venue.min_group_size - group_size))
            cap_fits.append(False)
        else:
            cap_score = 1.0 / (1.0 + (group_size - venue.max_group_size))
            cap_fits.append(False)

        if prefer_indoor:
            weather_fit = 0.25 if venue.outdoor_seating else 1.0
            note = (
                "Indoor recommended (weather alert)"
                if not venue.outdoor_seating
                else "Outdoor seating - weather exposure"
            )
        else:
            weather_fit = 1.0 if venue.outdoor_seating else 0.75
            note = (
                "Breezy outdoor option"
                if venue.outdoor_seating
                else "Comfortable indoor seating"
            )
        notes.append(note)

        rows.append(
            [
                cap_score,
                float(venue.nearby_bike_parking_slots),
                float(venue.rating),
                weather_fit,
            ]
        )

    # Larger groups put higher weight on capacity & bike parking availability
    if group_size >= 5:
        weights = np.array([0.40, 0.25, 0.15, 0.20])
    else:
        weights = np.array([0.30, 0.15, 0.30, 0.25])

    scores = topsis_rank(
        np.array(rows, dtype=float),
        weights=weights,
        is_benefit=[True, True, True, True],
    )

    recs = [
        DiningRecommendation(
            venue=venues[i],
            distance_m=distances[i],
            capacity_fit=cap_fits[i],
            score=float(scores[i]),
            seating_note=notes[i],
        )
        for i in range(len(venues))
    ]
    recs.sort(key=lambda d: (d.capacity_fit, d.score), reverse=True)
    return recs


def run_topsis_m2(
    request: UserRideRequest,
    bundle: NTEDataBundle,
) -> list[RouteRecommendation]:
    """Evaluate and rank candidate routes using Approach 2 K-Means + TOPSIS."""
    all_segments = list(bundle.segments_by_id.values())
    cluster_map = cluster_segments_kmeans(all_segments)
    candidate_paths = get_candidate_paths(request.start_hub_id, bundle.segments_by_id)

    drafts: list[dict] = []
    matrix_rows: list[list[float]] = []

    for dest_hub_id, segments in candidate_paths.items():
        end_seg = segments[-1]
        total_km = round(sum(s.distance_km for s in segments), 2)
        total_elev = round(sum(s.elevation_gain_m for s in segments), 1)
        weighted_seamless = sum(s.seamlessness_score * s.distance_km for s in segments) / total_km

        seg_risks = []
        advisories: list[str] = []
        for seg in segments:
            weather = bundle.weather_by_station.get(seg.hko_station)
            if weather:
                res = assess_segment_weather_risk(seg, weather)
                seg_risks.append(res)
                advisories.extend(res.advisories)

        max_risk = max((r.risk_score for r in seg_risks), default=0.0)
        avg_headwind = (
            float(np.mean([r.effective_headwind_kmh for r in seg_risks]))
            if seg_risks
            else 0.0
        )
        prefer_indoor = any(r.prefer_indoor_dining for r in seg_risks)
        severity = classify_severity(max_risk)
        blocked = severity == "EXTREME"

        est_minutes = estimate_ride_minutes(
            distance_km=total_km,
            group_size=request.group_size,
            elevation_gain_m=total_elev,
            headwind_kmh=avg_headwind,
            round_trip=request.round_trip,
        )
        reachable = est_minutes <= request.available_minutes

        # Ideal leisure time utilisation peaks around 75-95% of available minutes
        util_ratio = est_minutes / max(1, request.available_minutes)
        if util_ratio <= 1.0:
            time_fit = max(0.2, 1.0 - abs(util_ratio - 0.85))
        else:
            time_fit = max(0.05, 0.35 / util_ratio)

        dining_recs = _rank_dining_topsis(
            hub_id=dest_hub_id,
            end_lat=end_seg.end_lat,
            end_lon=end_seg.end_lon,
            group_size=request.group_size,
            prefer_indoor=prefer_indoor,
            bundle=bundle,
        )
        cap_match_count = sum(1 for d in dining_recs if d.capacity_fit)
        parking_dining_index = (
            min(1.0, end_seg.public_bike_parking_slots / 220.0) * 0.5
            + min(1.0, cap_match_count / 2.0) * 0.5
        )

        # Collect blackspots ordered by severity
        spots: list[AccidentBlackspot] = []
        for seg in segments:
            spots.extend(bundle.blackspots_by_segment.get(seg.segment_id, []))
        spots.sort(key=lambda b: _SEVERITY_RANK.get(b.severity, 9))

        transits = sorted(
            bundle.transit_by_hub.get(dest_hub_id, []),
            key=lambda t: t.walk_minutes,
        )

        matrix_rows.append(
            [
                max(1.0, 100.0 - max_risk),
                time_fit,
                weighted_seamless,
                parking_dining_index,
            ]
        )

        drafts.append(
            {
                "dest_hub_id": dest_hub_id,
                "end_seg": end_seg,
                "segments": segments,
                "cluster_label": cluster_map.get(end_seg.segment_id, "Coastal Cruise"),
                "total_km": total_km,
                "est_minutes": est_minutes,
                "reachable": reachable,
                "blocked": blocked,
                "max_risk": max_risk,
                "severity": severity,
                "advisories": list(dict.fromkeys(advisories)),
                "spots": spots,
                "transits": transits,
                "dining_recs": dining_recs,
            }
        )

    if not drafts:
        return []

    route_scores = topsis_rank(
        np.array(matrix_rows, dtype=float),
        weights=np.array([0.35, 0.25, 0.20, 0.20]),
        is_benefit=[True, True, True, True],
    )

    results: list[RouteRecommendation] = []
    for i, item in enumerate(drafts):
        results.append(
            RouteRecommendation(
                approach="APPROACH_2_TOPSIS",
                destination_hub_id=item["dest_hub_id"],
                destination_name=item["end_seg"].end_hub_name,
                segment_ids=[s.segment_id for s in item["segments"]],
                cluster_label=item["cluster_label"],
                distance_km=item["total_km"],
                estimated_minutes=item["est_minutes"],
                reachable_in_time=item["reachable"],
                weather_blocked=item["blocked"],
                risk_score=item["max_risk"],
                risk_severity=item["severity"],
                endpoint_bike_parking=item["end_seg"].public_bike_parking_slots,
                recommendation_score=float(route_scores[i]),
                weather_advisories=item["advisories"],
                blackspots=item["spots"],
                transit_exits=item["transits"],
                dining_recommendations=item["dining_recs"],
            )
        )

    results.sort(
        key=lambda r: (not r.weather_blocked, r.reachable_in_time, r.recommendation_score),
        reverse=True,
    )
    return results