"""
GeoSentinel - PDF Report Generator
=====================================
Generates a formatted disaster intelligence briefing as a PDF.
Uses fpdf2 (FPDF2 library).

Usage:
    from components.pdf_report import generate_pdf
    pdf_bytes = generate_pdf(df)
"""

import io
from datetime import datetime, timezone
import pandas as pd
from fpdf import FPDF


RISK_COLORS = {
    "CRITICAL": (244, 67,  54),
    "HIGH":     (255, 152,  0),
    "MODERATE": (255, 235, 59),
    "LOW":      (76,  175, 80),
}


class GeoSentinelReport(FPDF):
    def header(self):
        self.set_fill_color(13, 17, 23)
        self.rect(0, 0, 210, 30, "F")
        self.set_font("Courier", "B", 16)
        self.set_text_color(88, 166, 255)
        self.set_y(8)
        self.cell(0, 8, "GEOSENTINEL", align="C", new_x="LMARGIN", new_y="NEXT")

        self.set_font("Courier", "", 8)
        self.set_text_color(72, 79, 88)
        self.cell(0, 5, "GLOBAL DISASTER INTELLIGENCE BRIEFING", align="C", new_x="LMARGIN", new_y="NEXT")
        self.ln(4)

    def footer(self):
        self.set_y(-12)
        self.set_font("Courier", "", 7)
        self.set_text_color(72, 79, 88)
        now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        self.cell(0, 5, f"Generated: {now}  |  Data: USGS + NASA EONET  |  Page {self.page_no()}", align="C")


def generate_pdf(df: pd.DataFrame) -> bytes:
    """Generate a PDF report and return as bytes."""
    pdf = GeoSentinelReport()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    # ── Section 1: Executive Summary ─────────────────────────────
    _section_header(pdf, "01  EXECUTIVE SUMMARY")

    eq_df    = df[df["category"] == "earthquakes"] if not df.empty else pd.DataFrame()
    total    = len(df)
    eq_cnt   = len(eq_df)
    max_mag  = eq_df["magnitude"].max() if not eq_df.empty else 0
    critical = len(df[df["risk_level"] == "CRITICAL"]) if not df.empty else 0
    high_r   = len(df[df["risk_level"] == "HIGH"])     if not df.empty else 0

    summary_lines = [
        f"Report generated : {now_str}",
        f"Total events     : {total}",
        f"Earthquakes      : {eq_cnt}",
        f"Max magnitude    : M{max_mag:.1f}",
        f"Critical risk    : {critical} events",
        f"High risk        : {high_r} events",
    ]
    pdf.set_font("Courier", "", 9)
    pdf.set_text_color(201, 209, 217)
    for line in summary_lines:
        pdf.cell(0, 5, line, new_x="LMARGIN", new_y="NEXT")
    pdf.ln(4)

    # ── Section 2: Top Risk Events ────────────────────────────────
    _section_header(pdf, "02  TOP 10 HIGHEST RISK EVENTS")

    if not df.empty:
        top10 = df.sort_values("risk_score", ascending=False).head(10)
        _risk_table(pdf, top10)
    else:
        _no_data(pdf)

    pdf.ln(4)

    # ── Section 3: Aftershock Alerts ─────────────────────────────
    _section_header(pdf, "03  AFTERSHOCK PROBABILITY ALERTS  (M>=5.5)")

    if not eq_df.empty:
        aftershock_alerts = (
            eq_df[eq_df["magnitude"] >= 5.5]
            .sort_values("aftershock_prob", ascending=False)
            .head(8)
        )
        if not aftershock_alerts.empty:
            _aftershock_table(pdf, aftershock_alerts)
        else:
            _no_data(pdf, "No M>=5.5 earthquakes in current dataset.")
    else:
        _no_data(pdf)

    pdf.ln(4)

    # ── Section 4: Event Type Breakdown ──────────────────────────
    _section_header(pdf, "04  EVENT TYPE BREAKDOWN")
    if not df.empty:
        breakdown = df.groupby("type").agg(
            count=("id", "count"),
            max_risk=("risk_score", "max"),
            mean_risk=("risk_score", "mean"),
        ).reset_index().sort_values("count", ascending=False)
        _breakdown_table(pdf, breakdown)
    else:
        _no_data(pdf)

    pdf.ln(4)

    # ── Section 5: Methodology ────────────────────────────────────
    pdf.add_page()
    _section_header(pdf, "05  RISK SCORING METHODOLOGY")

    methodology = [
        ("Surface Impact Score (50%)",
         "Based on modified Mercalli intensity formula: impact = 10^(0.8 * M) / (depth + 10).",
         "Normalised against a reference M9.0 surface rupture. Shallow, high-magnitude",
         "events score near 1.0; deep, low-magnitude events score near 0.0."),

        ("Cluster Density Score (30%)",
         "Counts earthquakes within a 2-degree radius (~220km) over the past 7 days.",
         "High spatial density indicates a seismic swarm, a known precursor pattern.",
         "Normalised against the 95th percentile cluster count."),

        ("Aftershock Probability (20%)",
         "Uses the Omori-Utsu temporal decay law for M>=5.5 mainshocks:",
         "  rate(t) = K / (t + c)^p  where K=0.1, c=0.1, p=1.1 (Omori 1894, Utsu 1961).",
         "Converted to probability via Poisson process over a 24-hour window."),

        ("Composite Score",
         "Weighted sum of the three components, scaled to [0-100].",
         "CRITICAL >=70 | HIGH >=45 | MODERATE >=20 | LOW <20",
         ""),
    ]

    pdf.set_font("Courier", "", 8)
    pdf.set_text_color(201, 209, 217)
    for title, *lines in methodology:
        pdf.set_font("Courier", "B", 8)
        pdf.set_text_color(88, 166, 255)
        pdf.cell(0, 5, title, new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Courier", "", 8)
        pdf.set_text_color(201, 209, 217)
        for line in lines:
            if line:
                pdf.cell(0, 4, f"  {line}", new_x="LMARGIN", new_y="NEXT")
        pdf.ln(3)

    # ── Section 6: Data Sources ───────────────────────────────────
    _section_header(pdf, "06  DATA SOURCES")
    sources = [
        ("USGS Earthquake Hazards Program",
         "https://earthquake.usgs.gov/earthquakes/feed/v1.0/summary/",
         "Real-time GeoJSON feeds, updated every 1-5 minutes."),
        ("NASA EONET (Earth Observatory Natural Event Tracker)",
         "https://eonet.gsfc.nasa.gov/api/v3/events",
         "Wildfires, volcanoes, floods, severe storms, landslides."),
    ]
    pdf.set_font("Courier", "", 8)
    for name, url, desc in sources:
        pdf.set_text_color(88, 166, 255)
        pdf.set_font("Courier", "B", 8)
        pdf.cell(0, 5, name, new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Courier", "", 8)
        pdf.set_text_color(72, 79, 88)
        pdf.cell(0, 4, f"  {url}", new_x="LMARGIN", new_y="NEXT")
        pdf.set_text_color(201, 209, 217)
        pdf.cell(0, 4, f"  {desc}", new_x="LMARGIN", new_y="NEXT")
        pdf.ln(2)

    # Return bytes
    return bytes(pdf.output())


# ── Internal helpers ──────────────────────────────────────────────

def _section_header(pdf, title):
    pdf.set_fill_color(22, 27, 34)
    pdf.set_text_color(88, 166, 255)
    pdf.set_font("Courier", "B", 9)
    pdf.set_draw_color(33, 38, 45)
    pdf.cell(0, 7, f"  {title}", ln=True, fill=True, border="B")
    pdf.ln(2)


def _no_data(pdf, msg="No data available."):
    pdf.set_font("Courier", "", 8)
    pdf.set_text_color(72, 79, 88)
    pdf.cell(0, 5, f"  {msg}", new_x="LMARGIN", new_y="NEXT")


def _risk_table(pdf, df):
    headers = ["#", "TYPE", "PLACE", "MAG", "DEPTH", "RISK SCORE", "LEVEL"]
    widths  = [8, 22, 80, 14, 16, 24, 18]

    # Header row
    pdf.set_fill_color(22, 27, 34)
    pdf.set_text_color(72, 79, 88)
    pdf.set_font("Courier", "B", 7)
    for h, w in zip(headers, widths):
        pdf.cell(w, 5, h, border="B", fill=True)
    pdf.ln()

    pdf.set_font("Courier", "", 7)
    for i, (_, row) in enumerate(df.iterrows()):
        fill = i % 2 == 0
        pdf.set_fill_color(13, 17, 23) if fill else pdf.set_fill_color(22, 27, 34)

        risk_col = RISK_COLORS.get(row.get("risk_level", "LOW"), (170, 170, 170))
        place = str(row.get("place", ""))[:38]
        mag   = f"{row['magnitude']:.1f}" if row.get("category") == "earthquakes" else "N/A"
        depth = f"{row['depth_km']:.0f}km" if row.get("category") == "earthquakes" else "N/A"

        pdf.set_text_color(201, 209, 217)
        pdf.cell(widths[0], 5, str(i+1),                   fill=fill)
        pdf.cell(widths[1], 5, str(row.get("type",""))[:10], fill=fill)
        pdf.cell(widths[2], 5, place,                       fill=fill)
        pdf.cell(widths[3], 5, mag,                         fill=fill)
        pdf.cell(widths[4], 5, depth,                       fill=fill)

        pdf.set_text_color(*risk_col)
        pdf.cell(widths[5], 5, f"{row.get('risk_score', 0):.1f}/100", fill=fill)
        pdf.cell(widths[6], 5, str(row.get("risk_level",""))[:8],      fill=fill)
        pdf.ln()


def _aftershock_table(pdf, df):
    headers = ["LOCATION", "MAG", "DEPTH", "AFTERSHOCK PROB", "ZONE RADIUS"]
    widths  = [90, 14, 18, 36, 28]

    pdf.set_fill_color(22, 27, 34)
    pdf.set_text_color(72, 79, 88)
    pdf.set_font("Courier", "B", 7)
    for h, w in zip(headers, widths):
        pdf.cell(w, 5, h, border="B", fill=True)
    pdf.ln()

    pdf.set_font("Courier", "", 7)
    for i, (_, row) in enumerate(df.iterrows()):
        fill = i % 2 == 0
        pdf.set_fill_color(13, 17, 23) if fill else pdf.set_fill_color(22, 27, 34)

        prob   = row.get("aftershock_prob", 0) * 100
        radius = row.get("aftershock_radius_km", 0)
        place  = str(row.get("place", ""))[:44]

        # Highlight high-probability rows
        if prob >= 60:
            pdf.set_text_color(244, 67, 54)
        elif prob >= 30:
            pdf.set_text_color(255, 152, 0)
        else:
            pdf.set_text_color(201, 209, 217)

        pdf.cell(widths[0], 5, place,                        fill=fill)
        pdf.cell(widths[1], 5, f"M{row['magnitude']:.1f}",  fill=fill)
        pdf.cell(widths[2], 5, f"{row['depth_km']:.0f}km",  fill=fill)
        pdf.cell(widths[3], 5, f"{prob:.0f}%",              fill=fill)
        pdf.cell(widths[4], 5, f"{radius:.0f} km",          fill=fill)
        pdf.ln()


def _breakdown_table(pdf, df):
    headers = ["EVENT TYPE", "COUNT", "MAX RISK", "MEAN RISK"]
    widths  = [70, 20, 30, 30]

    pdf.set_fill_color(22, 27, 34)
    pdf.set_text_color(72, 79, 88)
    pdf.set_font("Courier", "B", 7)
    for h, w in zip(headers, widths):
        pdf.cell(w, 5, h, border="B", fill=True)
    pdf.ln()

    pdf.set_font("Courier", "", 7)
    for i, (_, row) in enumerate(df.iterrows()):
        fill = i % 2 == 0
        pdf.set_fill_color(13, 17, 23) if fill else pdf.set_fill_color(22, 27, 34)
        pdf.set_text_color(201, 209, 217)
        pdf.cell(widths[0], 5, str(row["type"])[:30],           fill=fill)
        pdf.cell(widths[1], 5, str(int(row["count"])),          fill=fill)
        pdf.cell(widths[2], 5, f"{row['max_risk']:.1f}/100",    fill=fill)
        pdf.cell(widths[3], 5, f"{row['mean_risk']:.1f}/100",   fill=fill)
        pdf.ln()