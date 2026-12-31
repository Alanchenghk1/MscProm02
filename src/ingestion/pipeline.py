"""Data ingestion pipeline for NTE Cycle Compass.

Fetches live Hong Kong Observatory (HKO) weather feeds with resilient fallback
defaults, validates 9 New Territories East/North cycling segments with real
track waypoints, 12 accident blackspots, 14 endpoint transit exits, and 27
group-adaptive dining venues, and exports JSON & CSV datasets.
"""

from __future__ import annotations

import csv
import io
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import requests

from src.schemas import (
    AccidentBlackspot,
    CyclingSegment,
    DiningVenue,
    TransitExitPoint,
    WeatherSnapshot,
)

HKO_CURRENT_URL = (
    "https://data.weather.gov.hk/weatherAPI/opendata/weather.php"
    "?dataType=rhrread&lang=en"
)
HKO_WARNING_URL = (
    "https://data.weather.gov.hk/weatherAPI/opendata/weather.php"
    "?dataType=warnsum&lang=en"
)
HKO_WIND_CSV_URL = (
    "https://data.weather.gov.hk/weatherAPI/hko_data/regional-weather/"
    "latest_10min_wind.csv"
)

TARGET_STATIONS = ("Sha Tin", "Tai Po", "Tai Mei Tuk", "Sheung Shui")

OSRM_BIKE_URL = "https://routing.openstreetmap.de/routed-bike/route/v1/driving"


def snap_waypoints_to_cycle_track(
    waypoints: list[list[float]],
    max_expected_km: float,
    timeout_sec: int = 12,
) -> list[list[float]]:
    """Snap anchor coordinates onto real OpenStreetMap cycling tracks via OSRM."""
    if len(waypoints) < 2:
        return waypoints

    # Use start, midpoint anchor, and end to follow real bridges without micro-detours
    anchors = (
        [waypoints[0], waypoints[len(waypoints) // 2], waypoints[-1]]
        if len(waypoints) >= 5
        else [waypoints[0], waypoints[-1]]
    )
    coord_str = ";".join(f"{lon:.6f},{lat:.6f}" for lon, lat in anchors)
    url = f"{OSRM_BIKE_URL}/{coord_str}?overview=full&geometries=geojson"

    try:
        resp = requests.get(
            url,
            headers={"User-Agent": "NTECycleCompass/1.0 (MSc Research Project)"},
            timeout=timeout_sec,
        )
        resp.raise_for_status()
        routes = resp.json().get("routes", [])
        if routes:
            coords = routes[0].get("geometry", {}).get("coordinates", [])
            routed_km = float(routes[0].get("distance", 0.0)) / 1000.0
            if len(coords) >= 2 and routed_km <= max(max_expected_km * 1.9, 5.0):
                return [[round(c[0], 6), round(c[1], 6)] for c in coords]
    except requests.RequestException:
        pass

    return waypoints

def _safe_float(value: Any, default: float = 0.0) -> float:
    """Convert raw API strings to float safely."""
    try:
        return float(str(value).strip())
    except (ValueError, TypeError):
        return default


def fetch_hko_weather_snapshots(timeout_sec: int = 8) -> list[WeatherSnapshot]:
    """Fetch live weather, active warnings, and 10-min wind gusts from HKO."""
    now_utc = datetime.now(timezone.utc)
    temp_map: dict[str, float] = {}
    rain_map: dict[str, float] = {}
    wind_map: dict[str, dict[str, Any]] = {}
    humidity = 68.0
    uv_val = 4.0
    warnings: list[str] = []
    live_flag = True

    try:
        curr_resp = requests.get(HKO_CURRENT_URL, timeout=timeout_sec)
        curr_resp.raise_for_status()
        curr_data = curr_resp.json()

        for item in curr_data.get("temperature", {}).get("data", []):
            temp_map[item.get("place", "")] = _safe_float(item.get("value"), 24.0)

        for item in curr_data.get("rainfall", {}).get("data", []):
            rain_map[item.get("place", "")] = _safe_float(item.get("max"), 0.0)

        hum_list = curr_data.get("humidity", {}).get("data", [])
        if hum_list:
            humidity = _safe_float(hum_list[0].get("value"), 68.0)

        uv_data = curr_data.get("uvindex", {})
        if isinstance(uv_data, dict) and uv_data.get("data"):
            uv_val = _safe_float(uv_data["data"][0].get("value"), 0.0)
        else:
            uv_val = 0.0
    except requests.RequestException:
        live_flag = False

    try:
        warn_resp = requests.get(HKO_WARNING_URL, timeout=timeout_sec)
        warn_resp.raise_for_status()
        warn_json = warn_resp.json()
        if isinstance(warn_json, dict):
            warnings = [
                v.get("name", k)
                for k, v in warn_json.items()
                if isinstance(v, dict)
            ]
    except requests.RequestException:
        pass

    try:
        wind_resp = requests.get(HKO_WIND_CSV_URL, timeout=timeout_sec)
        wind_resp.raise_for_status()
        decoded_csv = wind_resp.content.decode("utf-8-sig")
        reader = csv.DictReader(io.StringIO(decoded_csv))
        for row in reader:
            station = (row.get("Automatic Weather Station") or "").strip()
            if station:
                wind_map[station] = {
                    "direction": (
                        row.get("10-Minute Mean Wind Direction(Compass points)")
                        or "Variable"
                    ).strip(),
                    "mean_kmh": _safe_float(
                        row.get("10-Minute Mean Speed(km/hour)"), 12.0
                    ),
                    "gust_kmh": _safe_float(
                        row.get("10-Minute Maximum Gust(km/hour)"), 18.0
                    ),
                }
    except requests.RequestException:
        live_flag = False

    district_rain_lookup = {
        "Sha Tin": "Sha Tin",
        "Tai Po": "Tai Po",
        "Tai Mei Tuk": "Tai Po",
        "Sheung Shui": "North",
    }
    wind_station_lookup = {
        "Sha Tin": "Sha Tin",
        "Tai Po": "Tai Po",
        "Tai Mei Tuk": "Tai Mei Tuk",
        "Sheung Shui": "Ta Kwu Ling",
    }

    snapshots: list[WeatherSnapshot] = []
    for station in TARGET_STATIONS:
        wind_key = wind_station_lookup[station]
        wind_info = wind_map.get(
            wind_key,
            wind_map.get(
                "Sha Tin",
                {"direction": "East", "mean_kmh": 14.0, "gust_kmh": 22.0},
            ),
        )
        rain_key = district_rain_lookup[station]
        snapshots.append(
            WeatherSnapshot(
                station_name=station,
                recorded_at=now_utc,
                temperature_c=temp_map.get(
                    station, temp_map.get("Sha Tin", 24.5)
                ),
                humidity_pct=humidity,
                rainfall_mm=rain_map.get(rain_key, 0.0),
                uv_index=uv_val,
                mean_wind_kmh=wind_info["mean_kmh"],
                max_gust_kmh=wind_info["gust_kmh"],
                wind_direction=wind_info["direction"],
                active_warnings=warnings,
                is_live_data=live_flag,
            )
        )
    return snapshots


def build_nte_segments() -> list[CyclingSegment]:
    """Return 9 validated cycling track segments with real shoreline/road waypoints."""
    raw_segments = [
        {
            "segment_id": "SEG_01",
            "name": "Tai Wai to Sha Tin Park (Shing Mun River)",
            "start_hub_id": "TW_HUB",
            "end_hub_id": "ST_HUB",
            "end_hub_name": "Sha Tin Park",
            "distance_km": 2.6,
            "cumulative_km_from_tw": 2.6,
            "bearing_deg": 48.0,
            "elevation_gain_m": 8.0,
            "shade_ratio": 0.65,
            "seamlessness_score": 4.2,
            "hko_station": "Sha Tin",
            "public_bike_parking_slots": 140,
            "start_lat": 22.3730,
            "start_lon": 114.1785,
            "end_lat": 22.3806,
            "end_lon": 114.1895,
            "waypoints": [
                [114.1785, 22.3730],
                [114.1801, 22.3742],
                [114.1828, 22.3765],
                [114.1858, 22.3788],
                [114.1882, 22.3801],
                [114.1895, 22.3806],
            ],
        },
        {
            "segment_id": "SEG_02",
            "name": "Sha Tin Park to Ma On Shan Promenade (East Bank)",
            "start_hub_id": "ST_HUB",
            "end_hub_id": "MOS_HUB",
            "end_hub_name": "Ma On Shan Promenade",
            "distance_km": 6.9,
            "cumulative_km_from_tw": 9.5,
            "bearing_deg": 42.0,
            "elevation_gain_m": 18.0,
            "shade_ratio": 0.45,
            "seamlessness_score": 4.6,
            "hko_station": "Sha Tin",
            "public_bike_parking_slots": 110,
            "start_lat": 22.3806,
            "start_lon": 114.1895,
            "end_lat": 22.4255,
            "end_lon": 114.2315,
            "waypoints": [
                [114.1895, 22.3806],
                [114.1912, 22.3822],
                [114.1956, 22.3858],
                [114.2015, 22.3910],
                [114.2078, 22.3965],
                [114.2128, 22.4005],
                [114.2185, 22.4075],
                [114.2225, 22.4135],
                [114.2268, 22.4202],
                [114.2315, 22.4255],
            ],
        },
        {
            "segment_id": "SEG_06",
            "name": "Ma On Shan Promenade to Wu Kai Sha Pebble Beach",
            "start_hub_id": "MOS_HUB",
            "end_hub_id": "WKS_HUB",
            "end_hub_name": "Wu Kai Sha Pebble Beach",
            "distance_km": 2.8,
            "cumulative_km_from_tw": 12.3,
            "bearing_deg": 62.0,
            "elevation_gain_m": 12.0,
            "shade_ratio": 0.50,
            "seamlessness_score": 4.7,
            "hko_station": "Sha Tin",
            "public_bike_parking_slots": 125,
            "start_lat": 22.4255,
            "start_lon": 114.2315,
            "end_lat": 22.4316,
            "end_lon": 114.2448,
            "waypoints": [
                [114.2315, 22.4255],
                [114.2345, 22.4278],
                [114.2388, 22.4292],
                [114.2425, 22.4302],
                [114.2448, 22.4316],
            ],
        },
        {
            "segment_id": "SEG_03",
            "name": "Sha Tin Park to HK Science Park (Pak Shek Kok)",
            "start_hub_id": "ST_HUB",
            "end_hub_id": "SP_HUB",
            "end_hub_name": "Hong Kong Science Park",
            "distance_km": 6.7,
            "cumulative_km_from_tw": 9.3,
            "bearing_deg": 24.0,
            "elevation_gain_m": 22.0,
            "shade_ratio": 0.28,
            "seamlessness_score": 4.8,
            "hko_station": "Sha Tin",
            "public_bike_parking_slots": 180,
            "start_lat": 22.3806,
            "start_lon": 114.1895,
            "end_lat": 22.4265,
            "end_lon": 114.2102,
            "waypoints": [
                [114.1895, 22.3806],
                [114.1922, 22.3840],
                [114.1965, 22.3895],
                [114.2008, 22.3955],
                [114.2055, 22.4018],
                [114.2098, 22.4085],
                [114.2115, 22.4138],
                [114.2130, 22.4192],
                [114.2118, 22.4232],
                [114.2102, 22.4265],
            ],
        },
        {
            "segment_id": "SEG_04",
            "name": "HK Science Park to Tai Po Waterfront Park",
            "start_hub_id": "SP_HUB",
            "end_hub_id": "TP_HUB",
            "end_hub_name": "Tai Po Waterfront Park",
            "distance_km": 5.2,
            "cumulative_km_from_tw": 14.5,
            "bearing_deg": 318.0,
            "elevation_gain_m": 25.0,
            "shade_ratio": 0.35,
            "seamlessness_score": 4.4,
            "hko_station": "Tai Po",
            "public_bike_parking_slots": 160,
            "start_lat": 22.4265,
            "start_lon": 114.2102,
            "end_lat": 22.4510,
            "end_lon": 114.1805,
            "waypoints": [
                [114.2102, 22.4265],
                [114.2065, 22.4305],
                [114.2015, 22.4342],
                [114.1945, 22.4368],
                [114.1875, 22.4395],
                [114.1815, 22.4425],
                [114.1768, 22.4450],
                [114.1755, 22.4485],
                [114.1778, 22.4502],
                [114.1805, 22.4510],
            ],
        },
        {
            "segment_id": "SEG_05",
            "name": "Tai Po Waterfront Park to Tai Mei Tuk (Ting Kok Road)",
            "start_hub_id": "TP_HUB",
            "end_hub_id": "TMT_HUB",
            "end_hub_name": "Tai Mei Tuk",
            "distance_km": 7.5,
            "cumulative_km_from_tw": 22.0,
            "bearing_deg": 66.0,
            "elevation_gain_m": 62.0,
            "shade_ratio": 0.40,
            "seamlessness_score": 3.5,
            "hko_station": "Tai Mei Tuk",
            "public_bike_parking_slots": 220,
            "start_lat": 22.4510,
            "start_lon": 114.1805,
            "end_lat": 22.4728,
            "end_lon": 114.2375,
            "waypoints": [
                [114.1805, 22.4510],
                [114.1848, 22.4525],
                [114.1888, 22.4558],
                [114.1912, 22.4605],
                [114.1955, 22.4648],
                [114.2035, 22.4675],
                [114.2110, 22.4688],
                [114.2185, 22.4698],
                [114.2255, 22.4712],
                [114.2320, 22.4720],
                [114.2375, 22.4728],
            ],
        },
        {
            "segment_id": "SEG_07",
            "name": "Tai Mei Tuk to Plover Cove Main Dam Loop",
            "start_hub_id": "TMT_HUB",
            "end_hub_id": "DAM_HUB",
            "end_hub_name": "Plover Cove Main Dam",
            "distance_km": 4.2,
            "cumulative_km_from_tw": 26.2,
            "bearing_deg": 132.0,
            "elevation_gain_m": 15.0,
            "shade_ratio": 0.05,
            "seamlessness_score": 4.5,
            "hko_station": "Tai Mei Tuk",
            "public_bike_parking_slots": 220,
            "start_lat": 22.4728,
            "start_lon": 114.2375,
            "end_lat": 22.4605,
            "end_lon": 114.2508,
            "waypoints": [
                [114.2375, 22.4728],
                [114.2392, 22.4712],
                [114.2448, 22.4660],
                [114.2508, 22.4605],
            ],
        },
        {
            "segment_id": "SEG_08",
            "name": "Tai Po Waterfront to Tai Po Market (Lam Tsuen River)",
            "start_hub_id": "TP_HUB",
            "end_hub_id": "TPM_HUB",
            "end_hub_name": "Tai Po Market & Lam Tsuen River",
            "distance_km": 3.2,
            "cumulative_km_from_tw": 17.7,
            "bearing_deg": 258.0,
            "elevation_gain_m": 10.0,
            "shade_ratio": 0.60,
            "seamlessness_score": 4.1,
            "hko_station": "Tai Po",
            "public_bike_parking_slots": 150,
            "start_lat": 22.4510,
            "start_lon": 114.1805,
            "end_lat": 22.4488,
            "end_lon": 114.1645,
            "waypoints": [
                [114.1805, 22.4510],
                [114.1755, 22.4518],
                [114.1712, 22.4508],
                [114.1682, 22.4505],
                [114.1645, 22.4488],
            ],
        },
        {
            "segment_id": "SEG_09",
            "name": "Tai Po Market to Fanling & Sheung Shui (NT Track)",
            "start_hub_id": "TPM_HUB",
            "end_hub_id": "SS_HUB",
            "end_hub_name": "Sheung Shui & Fanling",
            "distance_km": 10.8,
            "cumulative_km_from_tw": 28.5,
            "bearing_deg": 332.0,
            "elevation_gain_m": 78.0,
            "shade_ratio": 0.42,
            "seamlessness_score": 3.8,
            "hko_station": "Sheung Shui",
            "public_bike_parking_slots": 190,
            "start_lat": 22.4488,
            "start_lon": 114.1645,
            "end_lat": 22.5012,
            "end_lon": 114.1282,
            "waypoints": [
                [114.1645, 22.4488],
                [114.1608, 22.4525],
                [114.1565, 22.4635],
                [114.1532, 22.4748],
                [114.1478, 22.4842],
                [114.1392, 22.4918],
                [114.1282, 22.5012],
            ],
        },
    ]
    snapped_segments: list[CyclingSegment] = []
    for item in raw_segments:
        snapped = dict(item)
        snapped["waypoints"] = snap_waypoints_to_cycle_track(
            item["waypoints"], max_expected_km=item["distance_km"]
        )
        print(
            f"  [Track Snap] {item['segment_id']}: {len(snapped['waypoints'])} coordinates"
        )
        snapped_segments.append(CyclingSegment(**snapped))
    return snapped_segments


def build_accident_blackspots() -> list[AccidentBlackspot]:
    """Return 12 known cycling accident blackspots across the expanded network."""
    raw_spots = [
        {
            "blackspot_id": "BLK_01",
            "segment_id": "SEG_01",
            "location_name": "Tai Wai MTR Exit A / Chik Wan Street Subway Ramp",
            "lat": 22.3742,
            "lon": 114.1801,
            "hazard_type": "Steep subway ramp & high weekend crowd congestion",
            "severity": "MODERATE",
            "rider_advisory": "Dismount and push on the ramp; watch for opposing family bikes.",
        },
        {
            "blackspot_id": "BLK_02",
            "segment_id": "SEG_01",
            "location_name": "Sha Tin Park Banyan Bridge Underpass Bend",
            "lat": 22.3814,
            "lon": 114.1904,
            "hazard_type": "Sharp 90-degree blind curve with narrow clearance",
            "severity": "HIGH",
            "rider_advisory": "Slow to under 10 km/h and keep strictly left before entering the bend.",
        },
        {
            "blackspot_id": "BLK_03",
            "segment_id": "SEG_02",
            "location_name": "Shek Mun / A Kung Kok Pedestrian Crossing",
            "lat": 22.4005,
            "lon": 114.2128,
            "hazard_type": "Frequent pedestrian-cyclist crossing & uneven kerb",
            "severity": "MODERATE",
            "rider_advisory": "Yield to pedestrians and dismount at signalised road crossings.",
        },
        {
            "blackspot_id": "BLK_08",
            "segment_id": "SEG_06",
            "location_name": "Wu Kai Sha Pier Shared Promenade Junction",
            "lat": 22.4302,
            "lon": 114.2425,
            "hazard_type": "Sunset photography crowds & children crossing track",
            "severity": "MODERATE",
            "rider_advisory": "Ring bell early and keep cruising speed below 12 km/h near the pier.",
        },
        {
            "blackspot_id": "BLK_04",
            "segment_id": "SEG_03",
            "location_name": "University Station / Tolo Highway Underpass Slope",
            "lat": 22.4138,
            "lon": 114.2115,
            "hazard_type": "Fast downhill merge into narrow tunnel exit",
            "severity": "HIGH",
            "rider_advisory": "Feather brakes early before descending; avoid overtaking inside the tunnel.",
        },
        {
            "blackspot_id": "BLK_05",
            "segment_id": "SEG_04",
            "location_name": "Yuen Chau Tsai Roundabout & Subway Complex",
            "lat": 22.4450,
            "lon": 114.1768,
            "hazard_type": "Multi-directional track merge with steep subway transitions",
            "severity": "HIGH",
            "rider_advisory": "Check signage carefully and dismount on slippery wet slopes.",
        },
        {
            "blackspot_id": "BLK_06",
            "segment_id": "SEG_05",
            "location_name": "Ting Kok Road Undulating Slopes (Shuen Wan - Lo Tsz Tin)",
            "lat": 22.4698,
            "lon": 114.2185,
            "hazard_type": "Repeated blind crests, downhill acceleration & village vehicle exits",
            "severity": "EXTREME",
            "rider_advisory": "Control speed on every descent and stop fully at village road junctions.",
        },
        {
            "blackspot_id": "BLK_07",
            "segment_id": "SEG_05",
            "location_name": "Tai Mei Tuk Main Dam Entrance",
            "lat": 22.4720,
            "lon": 114.2368,
            "hazard_type": "Strong open-water crosswinds & heavy pedestrian foot traffic",
            "severity": "HIGH",
            "rider_advisory": "Hold handlebars firmly against side gusts and ring bell near families.",
        },
        {
            "blackspot_id": "BLK_09",
            "segment_id": "SEG_07",
            "location_name": "Plover Cove Main Dam Midpoint (Unshaded Reservoir Wall)",
            "lat": 22.4660,
            "lon": 114.2448,
            "hazard_type": "Zero windbreak crosswinds, kite strings & intense UV exposure",
            "severity": "HIGH",
            "rider_advisory": "Watch for sudden crosswind gusts and kite flyers along the dam parapet.",
        },
        {
            "blackspot_id": "BLK_10",
            "segment_id": "SEG_08",
            "location_name": "Kwong Fuk Footbridge & Po Heung Street Crossing",
            "lat": 22.4508,
            "lon": 114.1712,
            "hazard_type": "Busy town-centre footbridge approach & signalised crossings",
            "severity": "MODERATE",
            "rider_advisory": "Dismount at crowded crossings and stay alert for shoppers stepping out.",
        },
        {
            "blackspot_id": "BLK_11",
            "segment_id": "SEG_09",
            "location_name": "Kau Lung Hang & Hong Lok Yuen Slope Descent",
            "lat": 22.4748,
            "lon": 114.1532,
            "hazard_type": "Sustained downhill gradient with narrow curved barriers",
            "severity": "HIGH",
            "rider_advisory": "Modulate both brakes smoothly and avoid high speed through bollards.",
        },
        {
            "blackspot_id": "BLK_12",
            "segment_id": "SEG_09",
            "location_name": "Fanling Pak Wo Road Junction & Subway Ramp",
            "lat": 22.4918,
            "lon": 114.1392,
            "hazard_type": "Frequent commuter traffic & sharp subway entrance turns",
            "severity": "MODERATE",
            "rider_advisory": "Slow down well before subway ramps and obey cyclist traffic lights.",
        },
    ]
    return [AccidentBlackspot(**item) for item in raw_spots]


def build_transit_exits() -> list[TransitExitPoint]:
    """Return nearby bus, MTR, and minibus departure points for all 9 hubs."""
    raw_exits = [
        {
            "transit_id": "TR_ST_01",
            "hub_id": "ST_HUB",
            "stop_name": "Sha Tin MTR Station & New Town Plaza Bus Terminus",
            "mode": "MTR",
            "routes": ["East Rail Line", "KMB 49X", "KMB 81", "KMB 170"],
            "destinations": "Kowloon Tong, Tsuen Wan, Mong Kok, Hong Kong Island",
            "walk_minutes": 6,
            "lat": 22.3822,
            "lon": 114.1881,
            "bike_return_nearby": True,
        },
        {
            "transit_id": "TR_MOS_01",
            "hub_id": "MOS_HUB",
            "stop_name": "Ma On Shan MTR Station & Town Centre Bus Terminus",
            "mode": "MTR",
            "routes": ["Tuen Ma Line", "KMB 40X", "KMB 85M", "KMB 681"],
            "destinations": "Kai Tak, Diamond Hill, Kwai Chung, Central",
            "walk_minutes": 5,
            "lat": 22.4248,
            "lon": 114.2319,
            "bike_return_nearby": True,
        },
        {
            "transit_id": "TR_WKS_01",
            "hub_id": "WKS_HUB",
            "stop_name": "Wu Kai Sha MTR Station & Public Transport Interchange",
            "mode": "MTR",
            "routes": ["Tuen Ma Line", "KMB 40X", "KMB 89D", "KMB 99"],
            "destinations": "Sha Tin, Kwun Tong, Sai Kung, Kowloon",
            "walk_minutes": 6,
            "lat": 22.4290,
            "lon": 114.2439,
            "bike_return_nearby": True,
        },
        {
            "transit_id": "TR_WKS_02",
            "hub_id": "WKS_HUB",
            "stop_name": "Wu Kai Sha Village Bus Stop (Yiu Sha Road)",
            "mode": "BUS",
            "routes": ["KMB 87E", "KMB 99R", "GMB 807B"],
            "destinations": "Ma On Shan, University MTR, Tsim Sha Tsui",
            "walk_minutes": 4,
            "lat": 22.4309,
            "lon": 114.2455,
            "bike_return_nearby": True,
        },
        {
            "transit_id": "TR_SP_01",
            "hub_id": "SP_HUB",
            "stop_name": "Hong Kong Science Park Bus Stop (Chong San Road)",
            "mode": "BUS",
            "routes": ["KMB 272K", "KMB 272A", "KMB 43P", "KMB 74D"],
            "destinations": "University MTR (8 min), Sha Tin, Tsuen Wan, Kwun Tong",
            "walk_minutes": 3,
            "lat": 22.4258,
            "lon": 114.2111,
            "bike_return_nearby": True,
        },
        {
            "transit_id": "TR_SP_02",
            "hub_id": "SP_HUB",
            "stop_name": "Science Park Phase 2 Green Minibus Stand",
            "mode": "MINIBUS",
            "routes": ["GMB 27", "GMB 27A"],
            "destinations": "Sha Tin MTR Station (Direct Express)",
            "walk_minutes": 4,
            "lat": 22.4272,
            "lon": 114.2096,
            "bike_return_nearby": True,
        },
        {
            "transit_id": "TR_TP_01",
            "hub_id": "TP_HUB",
            "stop_name": "Tai Po Waterfront Park Bus Stop (Tai Po Tai Wo Road)",
            "mode": "BUS",
            "routes": ["KMB 72A", "KMB 73", "KMB 75K", "KMB 275R"],
            "destinations": "Tai Po Market MTR, Tai Wai, Fanling",
            "walk_minutes": 5,
            "lat": 22.4526,
            "lon": 114.1782,
            "bike_return_nearby": True,
        },
        {
            "transit_id": "TR_TP_02",
            "hub_id": "TP_HUB",
            "stop_name": "Tai Po Centre Bus Terminus",
            "mode": "BUS",
            "routes": ["KMB 74X", "KMB 72X", "KMB 307"],
            "destinations": "Kwun Tong, Mong Kok, Central & Causeway Bay",
            "walk_minutes": 9,
            "lat": 22.4519,
            "lon": 114.1712,
            "bike_return_nearby": True,
        },
        {
            "transit_id": "TR_TPM_01",
            "hub_id": "TPM_HUB",
            "stop_name": "Tai Po Market MTR Station & Bus Terminus",
            "mode": "MTR",
            "routes": ["East Rail Line", "KMB 71K", "KMB 74A", "KMB 272P"],
            "destinations": "Admiralty, Kowloon Tong, Sha Tin, Kwai Chung",
            "walk_minutes": 7,
            "lat": 22.4446,
            "lon": 114.1704,
            "bike_return_nearby": True,
        },
        {
            "transit_id": "TR_TPM_02",
            "hub_id": "TPM_HUB",
            "stop_name": "Tai Po Complex / Heung Sze Wui Street Minibus Stand",
            "mode": "MINIBUS",
            "routes": ["GMB 20A", "GMB 20B", "GMB 20C"],
            "destinations": "Tai Po Market MTR, Tai Mei Tuk, Nethersole Hospital",
            "walk_minutes": 3,
            "lat": 22.4480,
            "lon": 114.1662,
            "bike_return_nearby": True,
        },
        {
            "transit_id": "TR_TMT_01",
            "hub_id": "TMT_HUB",
            "stop_name": "Tai Mei Tuk Bus Terminus",
            "mode": "BUS",
            "routes": ["KMB 75K", "KMB 275R (Sun/PH)"],
            "destinations": "Tai Po Market MTR Station (25-30 min)",
            "walk_minutes": 2,
            "lat": 22.4730,
            "lon": 114.2371,
            "bike_return_nearby": True,
        },
        {
            "transit_id": "TR_TMT_02",
            "hub_id": "TMT_HUB",
            "stop_name": "Tai Mei Tuk Green Minibus Terminus",
            "mode": "MINIBUS",
            "routes": ["GMB 20C"],
            "destinations": "Tai Po Market MTR Station (Frequent departures)",
            "walk_minutes": 2,
            "lat": 22.4732,
            "lon": 114.2366,
            "bike_return_nearby": True,
        },
        {
            "transit_id": "TR_DAM_01",
            "hub_id": "DAM_HUB",
            "stop_name": "Tai Mei Tuk Public Transport Terminus (Return via Dam)",
            "mode": "BUS",
            "routes": ["KMB 75K", "KMB 275R", "GMB 20C"],
            "destinations": "Tai Po Market MTR Station (Return bikes at Tai Mei Tuk)",
            "walk_minutes": 8,
            "lat": 22.4728,
            "lon": 114.2373,
            "bike_return_nearby": True,
        },
        {
            "transit_id": "TR_SS_01",
            "hub_id": "SS_HUB",
            "stop_name": "Sheung Shui MTR Station & Landmark North Bus Terminus",
            "mode": "MTR",
            "routes": ["East Rail Line", "KMB 277E", "KMB 278X", "KMB 373"],
            "destinations": "Kowloon Tong, Tsuen Wan, Kwun Tong, Central",
            "walk_minutes": 4,
            "lat": 22.5011,
            "lon": 114.1278,
            "bike_return_nearby": True,
        },
    ]
    return [TransitExitPoint(**item) for item in raw_exits]


def build_dining_venues() -> list[DiningVenue]:
    """Return 27 balanced group-tagged dining venues (3 per hub) across NTE."""
    raw_venues = [
        # Sha Tin Hub
        {
            "venue_id": "DIN_ST_01",
            "hub_id": "ST_HUB",
            "name": "Shing Mun Riverside Cafe",
            "cuisine": "Cafe & Light Bites",
            "min_group_size": 1,
            "max_group_size": 3,
            "group_bucket": "SOLO_DUO",
            "avg_spend_hkd": 95,
            "rating": 4.3,
            "outdoor_seating": True,
            "nearby_bike_parking_slots": 60,
            "lat": 22.3810,
            "lon": 114.1902,
        },
        {
            "venue_id": "DIN_ST_02",
            "hub_id": "ST_HUB",
            "name": "Riverview Japanese Ramen & Izakaya",
            "cuisine": "Japanese Casual",
            "min_group_size": 2,
            "max_group_size": 6,
            "group_bucket": "SMALL_GROUP",
            "avg_spend_hkd": 135,
            "rating": 4.4,
            "outdoor_seating": False,
            "nearby_bike_parking_slots": 75,
            "lat": 22.3813,
            "lon": 114.1892,
        },
        {
            "venue_id": "DIN_ST_03",
            "hub_id": "ST_HUB",
            "name": "New Town Cantonese Dim Sum House",
            "cuisine": "Cantonese Dim Sum",
            "min_group_size": 4,
            "max_group_size": 12,
            "group_bucket": "LARGE_GROUP",
            "avg_spend_hkd": 145,
            "rating": 4.5,
            "outdoor_seating": False,
            "nearby_bike_parking_slots": 95,
            "lat": 22.3817,
            "lon": 114.1886,
        },
        # Ma On Shan Hub
        {
            "venue_id": "DIN_MOS_01",
            "hub_id": "MOS_HUB",
            "name": "Tolo Pier Specialty Coffee Roasters",
            "cuisine": "Cafe & Bakery",
            "min_group_size": 1,
            "max_group_size": 3,
            "group_bucket": "SOLO_DUO",
            "avg_spend_hkd": 88,
            "rating": 4.4,
            "outdoor_seating": True,
            "nearby_bike_parking_slots": 55,
            "lat": 22.4263,
            "lon": 114.2304,
        },
        {
            "venue_id": "DIN_MOS_02",
            "hub_id": "MOS_HUB",
            "name": "Promenade Sea Breeze Bistro",
            "cuisine": "Western Casual",
            "min_group_size": 2,
            "max_group_size": 6,
            "group_bucket": "SMALL_GROUP",
            "avg_spend_hkd": 130,
            "rating": 4.2,
            "outdoor_seating": True,
            "nearby_bike_parking_slots": 80,
            "lat": 22.4259,
            "lon": 114.2308,
        },
        {
            "venue_id": "DIN_MOS_03",
            "hub_id": "MOS_HUB",
            "name": "Bayshore Family Hotpot & Grill",
            "cuisine": "Asian Group Dining",
            "min_group_size": 5,
            "max_group_size": 14,
            "group_bucket": "LARGE_GROUP",
            "avg_spend_hkd": 180,
            "rating": 4.3,
            "outdoor_seating": False,
            "nearby_bike_parking_slots": 105,
            "lat": 22.4242,
            "lon": 114.2321,
        },
        # Wu Kai Sha Hub
        {
            "venue_id": "DIN_WKS_01",
            "hub_id": "WKS_HUB",
            "name": "Starfish Bay Sunset Espresso Bar",
            "cuisine": "Specialty Coffee & Toast",
            "min_group_size": 1,
            "max_group_size": 3,
            "group_bucket": "SOLO_DUO",
            "avg_spend_hkd": 90,
            "rating": 4.5,
            "outdoor_seating": True,
            "nearby_bike_parking_slots": 70,
            "lat": 22.4314,
            "lon": 114.2442,
        },
        {
            "venue_id": "DIN_WKS_02",
            "hub_id": "WKS_HUB",
            "name": "Double Cove Italian Trattoria",
            "cuisine": "Italian Pasta & Pizza",
            "min_group_size": 2,
            "max_group_size": 6,
            "group_bucket": "SMALL_GROUP",
            "avg_spend_hkd": 155,
            "rating": 4.4,
            "outdoor_seating": False,
            "nearby_bike_parking_slots": 95,
            "lat": 22.4296,
            "lon": 114.2449,
        },
        {
            "venue_id": "DIN_WKS_03",
            "hub_id": "WKS_HUB",
            "name": "Wu Kai Sha Harbour Seafood Restaurant",
            "cuisine": "Cantonese Seafood",
            "min_group_size": 5,
            "max_group_size": 14,
            "group_bucket": "LARGE_GROUP",
            "avg_spend_hkd": 185,
            "rating": 4.4,
            "outdoor_seating": False,
            "nearby_bike_parking_slots": 120,
            "lat": 22.4292,
            "lon": 114.2441,
        },
        # Science Park Hub
        {
            "venue_id": "DIN_SP_01",
            "hub_id": "SP_HUB",
            "name": "Pak Shek Kok Artisan Coffee & Bakery",
            "cuisine": "Cafe & Brunch",
            "min_group_size": 1,
            "max_group_size": 3,
            "group_bucket": "SOLO_DUO",
            "avg_spend_hkd": 110,
            "rating": 4.5,
            "outdoor_seating": True,
            "nearby_bike_parking_slots": 110,
            "lat": 22.4268,
            "lon": 114.2108,
        },
        {
            "venue_id": "DIN_SP_02",
            "hub_id": "SP_HUB",
            "name": "Harbour View Farm-to-Table Kitchen",
            "cuisine": "Western & Fusion",
            "min_group_size": 2,
            "max_group_size": 6,
            "group_bucket": "SMALL_GROUP",
            "avg_spend_hkd": 165,
            "rating": 4.4,
            "outdoor_seating": True,
            "nearby_bike_parking_slots": 140,
            "lat": 22.4262,
            "lon": 114.2116,
        },
        {
            "venue_id": "DIN_SP_03",
            "hub_id": "SP_HUB",
            "name": "Science Park Grand Dim Sum & Seafood",
            "cuisine": "Chinese Banquet",
            "min_group_size": 5,
            "max_group_size": 16,
            "group_bucket": "LARGE_GROUP",
            "avg_spend_hkd": 190,
            "rating": 4.3,
            "outdoor_seating": False,
            "nearby_bike_parking_slots": 165,
            "lat": 22.4254,
            "lon": 114.2122,
        },
        # Tai Po Waterfront Hub
        {
            "venue_id": "DIN_TP_01",
            "hub_id": "TP_HUB",
            "name": "Tai Po Waterfront Noodle & Tea Bar",
            "cuisine": "Hong Kong Cha Chaan Teng",
            "min_group_size": 1,
            "max_group_size": 3,
            "group_bucket": "SOLO_DUO",
            "avg_spend_hkd": 75,
            "rating": 4.3,
            "outdoor_seating": False,
            "nearby_bike_parking_slots": 90,
            "lat": 22.4518,
            "lon": 114.1790,
        },
        {
            "venue_id": "DIN_TP_02",
            "hub_id": "TP_HUB",
            "name": "Tolo Garden Thai & Skewers",
            "cuisine": "Thai Casual",
            "min_group_size": 2,
            "max_group_size": 7,
            "group_bucket": "SMALL_GROUP",
            "avg_spend_hkd": 140,
            "rating": 4.4,
            "outdoor_seating": True,
            "nearby_bike_parking_slots": 115,
            "lat": 22.4522,
            "lon": 114.1778,
        },
        {
            "venue_id": "DIN_TP_03",
            "hub_id": "TP_HUB",
            "name": "Tai Po Market Dai Pai Dong Collective",
            "cuisine": "Cantonese Wok & Seafood",
            "min_group_size": 5,
            "max_group_size": 15,
            "group_bucket": "LARGE_GROUP",
            "avg_spend_hkd": 155,
            "rating": 4.6,
            "outdoor_seating": False,
            "nearby_bike_parking_slots": 135,
            "lat": 22.4501,
            "lon": 114.1730,
        },
        # Tai Po Market & Lam Tsuen River Hub
        {
            "venue_id": "DIN_TPM_01",
            "hub_id": "TPM_HUB",
            "name": "Lam Tsuen Old Street Tofu & Noodle Shop",
            "cuisine": "Local Heritage Snacks",
            "min_group_size": 1,
            "max_group_size": 3,
            "group_bucket": "SOLO_DUO",
            "avg_spend_hkd": 65,
            "rating": 4.6,
            "outdoor_seating": False,
            "nearby_bike_parking_slots": 80,
            "lat": 22.4485,
            "lon": 114.1652,
        },
        {
            "venue_id": "DIN_TPM_02",
            "hub_id": "TPM_HUB",
            "name": "Tai Po Hui Cooked Food Centre (2/F)",
            "cuisine": "Hong Kong Classics & Claypot",
            "min_group_size": 2,
            "max_group_size": 6,
            "group_bucket": "SMALL_GROUP",
            "avg_spend_hkd": 95,
            "rating": 4.7,
            "outdoor_seating": False,
            "nearby_bike_parking_slots": 110,
            "lat": 22.4482,
            "lon": 114.1665,
        },
        {
            "venue_id": "DIN_TPM_03",
            "hub_id": "TPM_HUB",
            "name": "Po Heung Cantonese Roast & Family Feast",
            "cuisine": "Cantonese Family Dining",
            "min_group_size": 5,
            "max_group_size": 14,
            "group_bucket": "LARGE_GROUP",
            "avg_spend_hkd": 140,
            "rating": 4.5,
            "outdoor_seating": False,
            "nearby_bike_parking_slots": 130,
            "lat": 22.4494,
            "lon": 114.1672,
        },
        # Tai Mei Tuk Hub
        {
            "venue_id": "DIN_TMT_01",
            "hub_id": "TMT_HUB",
            "name": "Plover Cove Coffee & Waffle Shack",
            "cuisine": "Cafe & Desserts",
            "min_group_size": 1,
            "max_group_size": 3,
            "group_bucket": "SOLO_DUO",
            "avg_spend_hkd": 85,
            "rating": 4.4,
            "outdoor_seating": True,
            "nearby_bike_parking_slots": 130,
            "lat": 22.4733,
            "lon": 114.2364,
        },
        {
            "venue_id": "DIN_TMT_02",
            "hub_id": "TMT_HUB",
            "name": "Lung Mei Sunset Thai Kitchen",
            "cuisine": "Thai & Seafood",
            "min_group_size": 2,
            "max_group_size": 7,
            "group_bucket": "SMALL_GROUP",
            "avg_spend_hkd": 160,
            "rating": 4.5,
            "outdoor_seating": False,
            "nearby_bike_parking_slots": 180,
            "lat": 22.4726,
            "lon": 114.2355,
        },
        {
            "venue_id": "DIN_TMT_03",
            "hub_id": "TMT_HUB",
            "name": "Tai Mei Tuk Lakeside BBQ & Gathering Park",
            "cuisine": "Outdoor BBQ Buffet",
            "min_group_size": 5,
            "max_group_size": 20,
            "group_bucket": "LARGE_GROUP",
            "avg_spend_hkd": 175,
            "rating": 4.6,
            "outdoor_seating": True,
            "nearby_bike_parking_slots": 220,
            "lat": 22.4735,
            "lon": 114.2378,
        },
        # Plover Cove Main Dam Hub (serves riders returning to Dam entrance village)
        {
            "venue_id": "DIN_DAM_01",
            "hub_id": "DAM_HUB",
            "name": "Main Dam Pavilion Cold Brew & Smoothies",
            "cuisine": "Refreshments & Sandwiches",
            "min_group_size": 1,
            "max_group_size": 3,
            "group_bucket": "SOLO_DUO",
            "avg_spend_hkd": 80,
            "rating": 4.4,
            "outdoor_seating": True,
            "nearby_bike_parking_slots": 150,
            "lat": 22.4718,
            "lon": 114.2382,
        },
        {
            "venue_id": "DIN_DAM_02",
            "hub_id": "DAM_HUB",
            "name": "Plover Cove Village Thai & Grill House",
            "cuisine": "Thai & Asian Fusion",
            "min_group_size": 2,
            "max_group_size": 7,
            "group_bucket": "SMALL_GROUP",
            "avg_spend_hkd": 155,
            "rating": 4.5,
            "outdoor_seating": False,
            "nearby_bike_parking_slots": 190,
            "lat": 22.4730,
            "lon": 114.2368,
        },
        {
            "venue_id": "DIN_DAM_03",
            "hub_id": "DAM_HUB",
            "name": "Pat Sin Leng Covered Courtyard BBQ & Seafood",
            "cuisine": "Covered Group BBQ & Wok",
            "min_group_size": 5,
            "max_group_size": 18,
            "group_bucket": "LARGE_GROUP",
            "avg_spend_hkd": 180,
            "rating": 4.5,
            "outdoor_seating": False,
            "nearby_bike_parking_slots": 220,
            "lat": 22.4738,
            "lon": 114.2374,
        },
        # Sheung Shui & Fanling Hub
        {
            "venue_id": "DIN_SS_01",
            "hub_id": "SS_HUB",
            "name": "Shek Wu Hui Craft Coffee & Toast",
            "cuisine": "Local Cafe",
            "min_group_size": 1,
            "max_group_size": 3,
            "group_bucket": "SOLO_DUO",
            "avg_spend_hkd": 82,
            "rating": 4.4,
            "outdoor_seating": False,
            "nearby_bike_parking_slots": 95,
            "lat": 22.5025,
            "lon": 114.1292,
        },
        {
            "venue_id": "DIN_SS_02",
            "hub_id": "SS_HUB",
            "name": "Landmark North Taiwanese & Noodle Kitchen",
            "cuisine": "Taiwanese Casual",
            "min_group_size": 2,
            "max_group_size": 6,
            "group_bucket": "SMALL_GROUP",
            "avg_spend_hkd": 115,
            "rating": 4.3,
            "outdoor_seating": False,
            "nearby_bike_parking_slots": 140,
            "lat": 22.5018,
            "lon": 114.1280,
        },
        {
            "venue_id": "DIN_SS_03",
            "hub_id": "SS_HUB",
            "name": "North District Cantonese Tea House",
            "cuisine": "Cantonese Dim Sum & Wok",
            "min_group_size": 5,
            "max_group_size": 16,
            "group_bucket": "LARGE_GROUP",
            "avg_spend_hkd": 150,
            "rating": 4.5,
            "outdoor_seating": False,
            "nearby_bike_parking_slots": 180,
            "lat": 22.5005,
            "lon": 114.1295,
        },
    ]
    return [DiningVenue(**item) for item in raw_venues]


def export_all_datasets(output_dir: Path = Path("data/processed")) -> dict[str, int]:
    """Run full ingestion and persist validated JSON and CSV artefacts."""
    output_dir.mkdir(parents=True, exist_ok=True)

    datasets = {
        "weather_snapshots": fetch_hko_weather_snapshots(),
        "cycling_segments": build_nte_segments(),
        "accident_blackspots": build_accident_blackspots(),
        "transit_exits": build_transit_exits(),
        "dining_venues": build_dining_venues(),
    }

    summary: dict[str, int] = {}
    for name, models in datasets.items():
        records = [m.model_dump(mode="json") for m in models]

        json_path = output_dir / f"{name}.json"
        with json_path.open("w", encoding="utf-8") as f:
            json.dump(records, f, indent=2, ensure_ascii=False)

        csv_path = output_dir / f"{name}.csv"
        pd.DataFrame(records).to_csv(csv_path, index=False, encoding="utf-8")
        summary[name] = len(records)

    return summary


if __name__ == "__main__":
    counts = export_all_datasets()
    print("Ingestion complete. Validated records exported to data/processed/:")
    for table_name, row_count in counts.items():
        print(f"  - {table_name}: {row_count} records")