"""
GeoSentinel — Data Fetcher
==========================
Pulls live disaster data from multiple sources concurrently.
Sources:
  - USGS   : earthquakes (GeoJSON feed)
  - NASA EONET : wildfires, volcanoes, floods, severe storms
Returns clean pandas DataFrames with a unified schema.
"""

import time
import logging
from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests
import pandas as pd

logger = logging.getLogger(__name__)

# ── API endpoints ────────────────────────────────────────────────

USGS_FEEDS = {
    "all_day":   "https://earthquake.usgs.gov/earthquakes/feed/v1.0/summary/all_day.geojson",
    "all_week":  "https://earthquake.usgs.gov/earthquakes/feed/v1.0/summary/all_week.geojson",
    "all_month": "https://earthquake.usgs.gov/earthquakes/feed/v1.0/summary/all_month.geojson",
    "significant_month": "https://earthquake.usgs.gov/earthquakes/feed/v1.0/summary/significant_month.geojson",
}

NASA_EONET_URL = "https://eonet.gsfc.nasa.gov/api/v3/events"

# EONET category IDs → human labels and colours
EONET_CATEGORIES = {
    "wildfires":      {"label": "Wildfire",      "color": "#ff6b35", "symbol": "🔥"},
    "volcanoes":      {"label": "Volcano",       "color": "#ff4500", "symbol": "🌋"},
    "floods":         {"label": "Flood",         "color": "#4fc3f7", "symbol": "🌊"},
    "severeStorms":   {"label": "Severe Storm",  "color": "#ab47bc", "symbol": "⛈️"},
    "landslides":     {"label": "Landslide",     "color": "#8d6e63", "symbol": "⛰️"},
}

TIMEOUT = 12   # seconds per request


# ── USGS earthquakes ─────────────────────────────────────────────

def fetch_usgs(time_range: str = "all_week") -> pd.DataFrame:
    """Fetch USGS earthquake feed and return a clean DataFrame."""
    url = USGS_FEEDS.get(time_range, USGS_FEEDS["all_week"])
    try:
        r = requests.get(url, timeout=TIMEOUT)
        r.raise_for_status()
        features = r.json().get("features", [])
    except Exception as e:
        logger.error(f"USGS fetch failed: {e}")
        return _empty_df()

    rows = []
    for f in features:
        p = f["properties"]
        c = f["geometry"]["coordinates"]   # [lon, lat, depth]
        mag = p.get("mag")
        if mag is None:
            continue
        rows.append({
            "id":         f.get("id", ""),
            "type":       "Earthquake",
            "category":   "earthquakes",
            "lat":        c[1],
            "lon":        c[0],
            "depth_km":   c[2],
            "magnitude":  mag,
            "place":      p.get("place", "Unknown"),
            "time":       _ms_to_dt(p.get("time")),
            "url":        p.get("url", ""),
            "color":      _quake_color(mag),
            "symbol":     "🔴",
            "source":     "USGS",
        })

    df = pd.DataFrame(rows) if rows else _empty_df()
    logger.info(f"USGS: {len(df)} earthquakes loaded")
    return df


# ── NASA EONET ────────────────────────────────────────────────────

def fetch_eonet(days: int = 30) -> pd.DataFrame:
    """Fetch NASA EONET natural events and return a clean DataFrame."""
    params = {
        "status": "open",
        "days":   days,
        "limit":  500,
    }
    try:
        r = requests.get(NASA_EONET_URL, params=params, timeout=TIMEOUT)
        r.raise_for_status()
        events = r.json().get("events", [])
    except Exception as e:
        logger.error(f"EONET fetch failed: {e}")
        return _empty_df()

    rows = []
    for ev in events:
        # Each event may have multiple geometry points (track)
        categories = [c["id"] for c in ev.get("categories", [])]
        cat_id = categories[0] if categories else "unknown"
        meta = EONET_CATEGORIES.get(cat_id, {
            "label": cat_id.title(), "color": "#aaaaaa", "symbol": "⚠️"
        })

        geoms = ev.get("geometry", [])
        if not geoms:
            continue

        # Use most recent geometry point
        geom = geoms[-1]
        coords = geom.get("coordinates", [])
        if not coords or len(coords) < 2:
            continue

        # Coords can be [lon, lat] or [[lon,lat], ...] for tracks
        if isinstance(coords[0], list):
            lon, lat = coords[-1][0], coords[-1][1]
        else:
            lon, lat = coords[0], coords[1]

        rows.append({
            "id":        ev.get("id", ""),
            "type":      meta["label"],
            "category":  cat_id,
            "lat":       lat,
            "lon":       lon,
            "depth_km":  0.0,
            "magnitude": 0.0,   # non-seismic events have no magnitude
            "place":     ev.get("title", "Unknown"),
            "time":      _parse_eonet_time(geom.get("date", "")),
            "url":       ev.get("sources", [{}])[0].get("url", ""),
            "color":     meta["color"],
            "symbol":    meta["symbol"],
            "source":    "NASA EONET",
        })

    df = pd.DataFrame(rows) if rows else _empty_df()
    logger.info(f"EONET: {len(df)} events loaded")
    return df


# ── Parallel fetch ────────────────────────────────────────────────

def fetch_all(usgs_range: str = "all_week", eonet_days: int = 30) -> pd.DataFrame:
    """
    Fetch USGS + EONET concurrently and return a single unified DataFrame.
    Falls back gracefully if either source fails.
    """
    results = {}
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = {
            pool.submit(fetch_usgs, usgs_range): "usgs",
            pool.submit(fetch_eonet, eonet_days): "eonet",
        }
        for future in as_completed(futures):
            key = futures[future]
            try:
                results[key] = future.result()
            except Exception as e:
                logger.error(f"{key} future error: {e}")
                results[key] = _empty_df()

    frames = [df for df in results.values() if not df.empty]
    if not frames:
        logger.warning("All data sources failed — returning empty DataFrame")
        return _empty_df()

    combined = pd.concat(frames, ignore_index=True)
    combined.sort_values("time", ascending=False, inplace=True)
    combined.reset_index(drop=True, inplace=True)
    logger.info(f"Total events loaded: {len(combined)}")
    return combined


# ── Helpers ───────────────────────────────────────────────────────

def _empty_df() -> pd.DataFrame:
    """Return an empty DataFrame with the correct schema."""
    return pd.DataFrame(columns=[
        "id", "type", "category", "lat", "lon", "depth_km",
        "magnitude", "place", "time", "url", "color", "symbol", "source"
    ])


def _ms_to_dt(ms) -> datetime:
    """Convert USGS Unix millisecond timestamp to UTC datetime."""
    if ms is None:
        return datetime.now(timezone.utc)
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc)


def _parse_eonet_time(date_str: str) -> datetime:
    """Parse EONET ISO8601 date string."""
    if not date_str:
        return datetime.now(timezone.utc)
    try:
        return datetime.fromisoformat(date_str.replace("Z", "+00:00"))
    except Exception:
        return datetime.now(timezone.utc)


def _quake_color(mag: float) -> str:
    """Return hex color for earthquake magnitude."""
    if mag < 2:   return "#4caf50"   # green
    if mag < 4:   return "#ffeb3b"   # yellow
    if mag < 6:   return "#ff9800"   # orange
    if mag < 7:   return "#f44336"   # red
    return "#9c27b0"                  # purple — major


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    print("Fetching all sources...")
    df = fetch_all()
    print(df[["type", "place", "magnitude", "time"]].head(20).to_string())
    print(f"\nTotal: {len(df)} events | Types: {df['type'].value_counts().to_dict()}")