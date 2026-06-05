"""
GeoSentinel — Risk Scoring Engine
===================================
Computes composite risk scores for earthquake events using:

1. Magnitude-Depth Surface Impact Model
   Modified Mercalli-inspired formula: impact = 10^(0.8*mag) / (depth + 10)

2. Omori-Utsu Aftershock Decay Model
   p(t) = K / (t + c)^p
   Estimates aftershock probability within 7 days of a mainshock.

3. Cluster Density Score
   High spatial density of recent quakes = elevated risk (swarm detection).

4. Composite Risk Score [0–100]
   Weighted combination of the above factors.

References:
  - Omori (1894), Utsu (1961): aftershock decay law
  - USGS ShakeMap methodology for surface impact estimation
"""

import numpy as np
import pandas as pd
from scipy.spatial import KDTree
from datetime import datetime, timezone, timedelta


# ── Constants ─────────────────────────────────────────────────────

# Omori-Utsu parameters (typical values from literature)
OMORI_K = 0.1     # productivity constant
OMORI_C = 0.1     # offset (days) — prevents singularity at t=0
OMORI_P = 1.1     # decay exponent (>1 = faster decay)

# Cluster radius for density score (degrees ~ 111km per degree)
CLUSTER_RADIUS_DEG = 2.0

# Weights for composite score
WEIGHTS = {
    "surface_impact": 0.50,
    "cluster_density": 0.30,
    "aftershock_prob": 0.20,
}

# Aftershock trigger threshold
AFTERSHOCK_MAG_THRESHOLD = 5.5   # only model aftershocks for M5.5+


# ── Surface Impact Score ──────────────────────────────────────────

def surface_impact_score(magnitude: float, depth_km: float) -> float:
    """
    Estimate normalised surface impact [0–1].

    Formula: impact = 10^(0.8 * mag) / (depth_km + 10)
    Normalised against a reference M9.0 surface quake.

    Shallow high-magnitude quakes score near 1.0.
    Deep low-magnitude quakes score near 0.0.
    """
    if magnitude is None or np.isnan(magnitude):
        return 0.0
    depth = max(depth_km, 0) if depth_km and not np.isnan(depth_km) else 10.0
    raw = (10 ** (0.8 * magnitude)) / (depth + 10)
    # Normalise: reference = M9.0 at surface (depth=0)
    ref = (10 ** (0.8 * 9.0)) / (0 + 10)
    return float(min(raw / ref, 1.0))


# ── Omori-Utsu Aftershock Probability ────────────────────────────

def aftershock_probability(magnitude: float, hours_since: float) -> float:
    """
    Estimate probability of a M≥3 aftershock within the next 24h,
    using the Omori-Utsu temporal decay law.

    Returns float [0–1].
    Only meaningful for mainshocks M >= AFTERSHOCK_MAG_THRESHOLD.
    """
    if magnitude < AFTERSHOCK_MAG_THRESHOLD:
        return 0.0

    days = max(hours_since / 24.0, 0)

    # Omori-Utsu rate at time t (days after mainshock)
    rate = OMORI_K / ((days + OMORI_C) ** OMORI_P)

    # Scale by mainshock magnitude (larger quakes → more aftershocks)
    mag_scale = 10 ** (0.5 * (magnitude - AFTERSHOCK_MAG_THRESHOLD))
    rate *= mag_scale

    # Convert rate to probability (Poisson process over 1 day window)
    prob = 1.0 - np.exp(-rate)
    return float(min(prob, 1.0))


def aftershock_zone_radius_km(magnitude: float) -> float:
    """
    Estimate the radius of the aftershock zone in km.
    Wells & Coppersmith (1994) rupture length scaling:
        log10(L) = -2.44 + 0.59 * M
    Aftershock zone ~ 2x rupture length.
    """
    if magnitude < 3.0:
        return 10.0
    rupture_km = 10 ** (-2.44 + 0.59 * magnitude)
    return float(rupture_km * 2.0)


# ── Cluster Density Score ─────────────────────────────────────────

def cluster_density_scores(df: pd.DataFrame) -> np.ndarray:
    """
    For each earthquake, count how many other quakes occurred within
    CLUSTER_RADIUS_DEG in the past 7 days. Normalise [0–1].

    Uses a KD-tree for efficient spatial lookup.
    """
    eq_df = df[df["category"] == "earthquakes"].copy()
    scores = np.zeros(len(df))

    if len(eq_df) < 2:
        return scores

    now = datetime.now(timezone.utc)
    cutoff = now - timedelta(days=7)
    recent = eq_df[eq_df["time"] >= cutoff]

    if recent.empty:
        return scores

    coords = recent[["lat", "lon"]].values
    tree = KDTree(coords)

    # For each quake in the full df, query the tree
    all_coords = df[["lat", "lon"]].values
    counts = np.zeros(len(df))

    for i, coord in enumerate(all_coords):
        indices = tree.query_ball_point(coord, r=CLUSTER_RADIUS_DEG)
        counts[i] = len(indices) - 1   # exclude self

    # Normalise by 95th percentile (robust normalisation)
    p95 = np.percentile(counts, 95) if counts.max() > 0 else 1.0
    normalised = np.clip(counts / max(p95, 1.0), 0, 1)
    return normalised


# ── Composite Risk Score ──────────────────────────────────────────

def compute_risk_scores(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add risk score columns to the DataFrame:
      - impact_score      : surface impact [0–1]
      - aftershock_prob   : aftershock probability [0–1]
      - cluster_score     : cluster density [0–1]
      - risk_score        : composite [0–100]
      - risk_level        : LOW / MODERATE / HIGH / CRITICAL
      - aftershock_radius_km : estimated aftershock zone radius

    Non-earthquake events get risk_score = 50 (moderate, unknown seismic risk).
    """
    if df.empty:
        return df

    df = df.copy()
    now = datetime.now(timezone.utc)

    # ── Per-row scores ────────────────────────────────
    impact_scores     = []
    aftershock_probs  = []
    aftershock_radii  = []

    for _, row in df.iterrows():
        if row["category"] == "earthquakes":
            mag   = row["magnitude"] or 0
            depth = row["depth_km"] or 10

            # Time since event (hours)
            event_time = row["time"]
            if event_time.tzinfo is None:
                event_time = event_time.replace(tzinfo=timezone.utc)
            hours_since = (now - event_time).total_seconds() / 3600

            impact_scores.append(surface_impact_score(mag, depth))
            aftershock_probs.append(aftershock_probability(mag, hours_since))
            aftershock_radii.append(aftershock_zone_radius_km(mag))
        else:
            # Non-seismic events
            impact_scores.append(0.5)
            aftershock_probs.append(0.0)
            aftershock_radii.append(0.0)

    df["impact_score"]         = impact_scores
    df["aftershock_prob"]      = aftershock_probs
    df["aftershock_radius_km"] = aftershock_radii

    # ── Cluster density (vectorised) ──────────────────
    df["cluster_score"] = cluster_density_scores(df)

    # ── Composite risk score [0–100] ──────────────────
    df["risk_score"] = (
        WEIGHTS["surface_impact"]  * df["impact_score"]  +
        WEIGHTS["cluster_density"] * df["cluster_score"] +
        WEIGHTS["aftershock_prob"] * df["aftershock_prob"]
    ) * 100

    df["risk_score"] = df["risk_score"].clip(0, 100).round(1)

    # ── Risk level labels ─────────────────────────────
    def level(score):
        if score >= 70: return "CRITICAL"
        if score >= 45: return "HIGH"
        if score >= 20: return "MODERATE"
        return "LOW"

    df["risk_level"] = df["risk_score"].apply(level)

    return df


# ── Top Risk Summary ──────────────────────────────────────────────

def top_risk_events(df: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    """Return the top-n highest risk events."""
    if df.empty:
        return df
    return (df.sort_values("risk_score", ascending=False)
              .head(n)
              .reset_index(drop=True))


def regional_risk_summary(df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate risk by ~5° grid cells and return a regional summary.
    Useful for heatmap overlays.
    """
    if df.empty:
        return pd.DataFrame()

    df = df.copy()
    df["lat_bin"] = (df["lat"] // 5) * 5
    df["lon_bin"] = (df["lon"] // 5) * 5

    summary = (df.groupby(["lat_bin", "lon_bin"])
                 .agg(
                     event_count=("id", "count"),
                     max_risk=("risk_score", "max"),
                     mean_risk=("risk_score", "mean"),
                     max_mag=("magnitude", "max"),
                 )
                 .reset_index())
    return summary.sort_values("max_risk", ascending=False)


if __name__ == "__main__":
    # Quick smoke test with synthetic data
    import pandas as pd
    from datetime import datetime, timezone

    test_rows = [
        {"id": "1", "type": "Earthquake", "category": "earthquakes",
         "lat": 35.6, "lon": 139.7, "depth_km": 10, "magnitude": 7.2,
         "place": "near Tokyo", "time": datetime.now(timezone.utc),
         "color": "#f44336", "symbol": "🔴", "source": "USGS", "url": ""},
        {"id": "2", "type": "Earthquake", "category": "earthquakes",
         "lat": 34.0, "lon": -118.2, "depth_km": 250, "magnitude": 5.1,
         "place": "Los Angeles", "time": datetime.now(timezone.utc),
         "color": "#ff9800", "symbol": "🔴", "source": "USGS", "url": ""},
        {"id": "3", "type": "Wildfire", "category": "wildfires",
         "lat": 37.5, "lon": -119.5, "depth_km": 0, "magnitude": 0,
         "place": "California", "time": datetime.now(timezone.utc),
         "color": "#ff6b35", "symbol": "🔥", "source": "EONET", "url": ""},
    ]
    df = pd.DataFrame(test_rows)
    result = compute_risk_scores(df)
    print(result[["place", "magnitude", "depth_km", "impact_score",
                  "aftershock_prob", "cluster_score", "risk_score", "risk_level"]])