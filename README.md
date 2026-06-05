# 🌍 GeoSentinel — Global Disaster Intelligence Platform

**Code in Place 2026 — Final Project**  
**Author:** Muktadir Arif  
**Data:** USGS Earthquake Hazards Program + NASA EONET

---

## What It Is

GeoSentinel is a browser-based disaster intelligence platform that fetches
live data from two real government APIs, runs a composite risk scoring model
on every event, and renders everything on an interactive 3D globe — in real time.

This is not a visualizer. It is an intelligence platform.

---

## Features

| Feature | Description |
| --- | --- |
| 🌐 Interactive 3D globe | Rotatable, zoomable Plotly orthographic projection |
| 🔴 Multi-hazard data | Earthquakes, wildfires, volcanoes, floods, severe storms |
| 🧠 Risk scoring engine | Composite [0-100] score from 3 independent models |
| 💥 Aftershock zones | Omori-Utsu decay rings for every M>=5.5 earthquake |
| 📋 Risk leaderboard | Top 15 highest-risk events, live-updated sidebar |
| 🎚️ Live filters | Magnitude slider, time range, event type toggles |
| 📄 PDF export | One-click formatted intelligence briefing |
| ⟳ Auto-refresh | Data refreshes every 10 minutes automatically |
| 🖱️ Click to inspect | Click any globe event for full detail |

---

## Risk Scoring Methodology

Three independent models, combined into a composite score [0-100]:

### 1. Surface Impact Score (50% weight)

```text

impact = 10^(0.8 * magnitude) / (depth_km + 10)
```text
Normalised against a reference M9.0 surface rupture.
A M7.5 at 5km depth scores ~0.95. A M5.0 at 300km depth scores ~0.02.

### 2. Cluster Density Score (30% weight)
Counts earthquakes within a 2-degree radius (~220km) over the past 7 days
using a KD-tree spatial index. High density = seismic swarm = elevated risk.
Normalised against the 95th percentile cluster count.

### 3. Aftershock Probability (20% weight)
Uses the **Omori-Utsu temporal decay law** for M>=5.5 mainshocks:
```

rate(t) = K / (t + c)^p     K=0.1, c=0.1, p=1.1

```text

Converted to probability via a Poisson process over a 24-hour window.
Source: Omori (1894), Utsu (1961).

### Risk Levels
| Score | Level |
|---|---|
| 70-100 | CRITICAL |
| 45-69 | HIGH |
| 20-44 | MODERATE |
| 0-19 | LOW |

---

## Installation

```bash
pip install dash plotly pandas numpy scipy requests diskcache fpdf2 dash-bootstrap-components
```

## Running

```bash
python app.py
```

Then open [http://localhost:8050](http://localhost:8050) in your browser.

---

## Project Structure

```text
geosentinel/
├── app.py                     # Main Dash dashboard
├── data/
│   └── fetcher.py             # Parallel API fetcher (USGS + NASA EONET)
├── models/
│   └── risk_engine.py         # Composite risk scoring + Omori-Utsu model
├── components/
│   └── pdf_report.py          # PDF intelligence briefing generator
└── README.md
```

---

## Data Sources

- **USGS Earthquake Hazards Program** — `earthquake.usgs.gov` — Real-time GeoJSON, no API key required
- **NASA EONET v3** — `eonet.gsfc.nasa.gov` — Wildfires, volcanoes, floods, storms

---

## Concepts Used (Code in Place + Beyond)

- Functions, decomposition, loops, conditionals
- Dictionaries and lists
- APIs and JSON parsing (`requests`)
- DataFrames (`pandas`)
- Numerical computing (`numpy`, `scipy`)
- Spatial indexing (`scipy.cKDTree`)
- Interactive web dashboard (`dash`, `plotly`)
- Concurrency (`ThreadPoolExecutor`)
- PDF generation (`fpdf2`)
- Seismological decay models (Omori-Utsu law)

---

## Acknowledgements

- Stanford Code in Place 2026
- USGS Earthquake Hazards Program
- NASA Earth Observatory Natural Event Tracker (EONET)
- Omori (1894) and Utsu (1961) for the aftershock decay model
