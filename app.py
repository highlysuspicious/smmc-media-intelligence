from __future__ import annotations

import hashlib
import html
import os
import re
import sqlite3
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st
from requests.auth import HTTPBasicAuth


# =============================================================================
# CONFIGURATION
# =============================================================================

BASE = Path(__file__).resolve().parent

# This SQLite database is ONLY for analyst reviews and audit history.
# Raw API responses/posts are NOT persisted to disk by this application.
DB = BASE / "data" / "smmc_reviews.db"
DB.parent.mkdir(parents=True, exist_ok=True)

APP_TITLE = "SMMC • Media Intelligence Command Center"

EMBEDDING_MODEL_NAME = os.getenv(
    "SMMC_EMBEDDING_MODEL",
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
)

SEMANTIC_THRESHOLD = float(
    os.getenv("SMMC_SEMANTIC_THRESHOLD", "0.62")
)

PAIR_THRESHOLD = float(
    os.getenv("SMMC_PAIR_THRESHOLD", "0.66")
)

FETCH_TIMEOUT = int(
    os.getenv("SMMC_API_TIMEOUT", "45")
)

DEFAULT_REFRESH_SECONDS = int(
    os.getenv("SMMC_REFRESH_SECONDS", "60")
)

MAX_AUTO_FETCH_SIZE = int(
    os.getenv("SMMC_MAX_FETCH_SIZE", "1000")
)

ENABLE_RISK_MODEL = os.getenv(
    "SMMC_ENABLE_RISK_MODEL",
    "0",
).lower() in {"1", "true", "yes", "on"}


# =============================================================================
# STREAMLIT PAGE
# =============================================================================

st.set_page_config(
    page_title=APP_TITLE,
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
)


# =============================================================================
# VISUAL SYSTEM
# =============================================================================
CSS = r"""
<style>

:root {
    --bg:#04070c;
    --bg2:#08111b;
    --panel:#0b1521;
    --panel2:#0d1a29;

    --line:rgba(156,190,218,.13);

    --text:#eef7ff;
    --muted:#7f94a7;

    --cyan:#58d8ff;
    --teal:#52dfb8;
    --amber:#f2c66d;
    --red:#ff7484;

    --violet:#9e9bff;
    --blue:#73a7ff;
}

html,
body,
[class*="css"] {
    font-family:
        Inter,
        system-ui,
        -apple-system,
        BlinkMacSystemFont,
        "Segoe UI",
        sans-serif;
}

.stApp {
    background:
        radial-gradient(
            circle at 83% 5%,
            rgba(74,194,244,.095),
            transparent 25%
        ),
        radial-gradient(
            circle at 8% 92%,
            rgba(93,88,223,.07),
            transparent 24%
        ),
        linear-gradient(
            180deg,
            #04070c 0%,
            #07111b 52%,
            #05090f 100%
        );
}

[data-testid="stHeader"] {
    background:rgba(4,7,12,.82);
}

[data-testid="stSidebar"] {
    background:
        linear-gradient(
            180deg,
            #07111c 0%,
            #050a10 100%
        );
    border-right:1px solid var(--line);
}

.block-container {
    padding:1rem 1.45rem 3rem;
    max-width:1850px;
}

section[data-testid="stSidebar"] .block-container {
    padding:.95rem .8rem;
}

footer {
    visibility:hidden;
}
.brand {
    padding:4px 5px 15px;
}

.brand-row {
    display:flex;
    gap:12px;
    align-items:center;
}

.brand-mark {
    width:43px;
    height:43px;

    border:1px solid rgba(88,216,255,.3);
    border-radius:13px;

    display:flex;
    align-items:center;
    justify-content:center;

    color:var(--cyan);

    background:
        linear-gradient(
            145deg,
            #0c2134,
            #081019
        );

    font-weight:900;

    box-shadow:
        0 12px 35px rgba(55,180,230,.1);
}

.brand-title {
    font-weight:850;
    color:var(--text);
    font-size:1.02rem;
    letter-spacing:-.02em;
}

.brand-sub {
    color:#6d8295;
    font-size:.61rem;
    letter-spacing:.17em;
    font-weight:800;
    text-transform:uppercase;
    margin-top:2px;
}

.hero {
    position:relative;
    overflow:hidden;

    padding:27px 29px;

    border-radius:24px;
    border:1px solid rgba(133,190,222,.14);

    background:
        radial-gradient(
            circle at 91% 8%,
            rgba(88,216,255,.15),
            transparent 25%
        ),
        radial-gradient(
            circle at 20% 110%,
            rgba(99,97,227,.09),
            transparent 32%
        ),
        linear-gradient(
            135deg,
            #0b1827,
            #07111c 72%
        );

    box-shadow:
        0 22px 65px rgba(0,0,0,.32);
}

.hero-grid {
    position:relative;
    z-index:1;

    display:grid;
    grid-template-columns:1fr auto;
    gap:22px;
    align-items:end;
}

.eyebrow {
    color:#69dcff;
    font-size:.66rem;
    font-weight:850;
    letter-spacing:.18em;
    text-transform:uppercase;
}

.hero h1 {
    margin:.32rem 0 .42rem;
    color:var(--text);

    font-size:2.05rem;
    line-height:1.05;
    letter-spacing:-.055em;
}

.hero p {
    margin:0;

    color:#8ca5b8;
    max-width:1050px;

    font-size:.88rem;
    line-height:1.6;
}

.hero-chip {
    border:1px solid rgba(88,216,255,.18);

    background:rgba(88,216,255,.055);

    padding:9px 11px;

    border-radius:12px;

    color:#b1cad9;

    font-size:.7rem;
    white-space:nowrap;
}

.section {
    color:#edf6fb;

    font-size:1rem;
    font-weight:850;

    letter-spacing:-.018em;

    margin:24px 0 10px;
}

.section-sub {
    color:#73899b;
    font-size:.73rem;

    margin-top:-7px;
    margin-bottom:10px;
}

.panel {
    border:1px solid var(--line);

    border-radius:18px;

    background:
        linear-gradient(
            180deg,
            rgba(12,23,36,.97),
            rgba(8,15,25,.98)
        );

    padding:16px;

    box-shadow:
        0 10px 30px rgba(0,0,0,.16);
}

.note {
    border-left:3px solid var(--cyan);

    padding:10px 13px;

    background:rgba(88,216,255,.043);

    border-radius:0 12px 12px 0;

    color:#a2b7c7;

    font-size:.76rem;
    line-height:1.55;
}

.note strong {
    color:#e2eff6;
}

.small {
    color:#71869a;
    font-size:.69rem;
    line-height:1.5;
}

.mono {
    font-family:
        "IBM Plex Mono",
        ui-monospace,
        monospace;
}

.muted {
    color:#738a9c;
}

.kpi {
    min-height:116px;

    padding:16px;

    border:1px solid var(--line);
    border-radius:17px;

    background:
        linear-gradient(
            145deg,
            #0c1928,
            #09121d
        );

    box-shadow:
        0 10px 31px rgba(0,0,0,.18);
}

.kpi-label {
    color:#71889a;

    font-size:.61rem;

    letter-spacing:.12em;
    font-weight:850;

    text-transform:uppercase;
}

.kpi-value {
    color:#f2f8fc;

    font-size:1.62rem;

    font-weight:850;

    margin-top:8px;

    letter-spacing:-.04em;
}

.kpi-note {
    color:#71899b;
    font-size:.68rem;
    margin-top:4px;
}

.pill {
    display:inline-flex;

    align-items:center;

    padding:4px 8px;

    border-radius:999px;

    border:1px solid rgba(255,255,255,.08);

    font-size:.61rem;
    font-weight:850;

    letter-spacing:.05em;

    text-transform:uppercase;
}

.pill-cyan {
    color:#95eaff;
    background:rgba(88,216,255,.07);
}

.pill-green {
    color:#8de7c9;
    background:rgba(82,223,184,.07);
}

.pill-amber {
    color:#f4d48a;
    background:rgba(242,198,109,.08);
}

.pill-red {
    color:#ffaab4;
    background:rgba(255,116,132,.08);
}

.pill-violet {
    color:#c1bfff;
    background:rgba(158,155,255,.08);
}

.signal {
    display:flex;

    justify-content:space-between;

    gap:12px;

    align-items:flex-start;

    padding:11px 0;

    border-bottom:
        1px solid rgba(255,255,255,.055);
}

.signal:last-child {
    border-bottom:0;
}

.signal-name {
    color:#dbe8f0;
    font-size:.78rem;
    font-weight:750;
}

.signal-value {
    color:#7be2ff;
    font-size:.71rem;
    font-weight:850;
    white-space:nowrap;
}

.signal-desc {
    color:#748b9d;
    font-size:.68rem;

    margin-top:3px;

    line-height:1.4;
}

.status {
    display:inline-flex;
    align-items:center;

    gap:6px;

    padding:5px 9px;

    border-radius:999px;

    border:1px solid rgba(255,255,255,.08);

    font-size:.61rem;

    font-weight:850;

    letter-spacing:.05em;

    text-transform:uppercase;
}

.dot {
    width:7px;
    height:7px;

    border-radius:50%;
}

.dot-green {
    background:#52dfb8;
    box-shadow:0 0 13px rgba(82,223,184,.5);
}

.dot-amber {
    background:#f2c66d;
    box-shadow:0 0 13px rgba(242,198,109,.45);
}

.dot-red {
    background:#ff7484;
    box-shadow:0 0 13px rgba(255,116,132,.45);
}

.timeline {
    position:relative;

    margin:4px 0 0 8px;

    padding-left:21px;

    border-left:
        1px solid rgba(88,216,255,.16);
}

.timeline-item {
    position:relative;

    padding:0 0 15px 2px;
}

.timeline-dot {
    position:absolute;

    width:8px;
    height:8px;

    border-radius:50%;

    background:var(--cyan);

    left:-25px;
    top:5px;

    box-shadow:
        0 0 0 4px rgba(88,216,255,.07),
        0 0 18px rgba(88,216,255,.22);
}

.timeline-time {
    color:#6e879b;

    font-family:
        "IBM Plex Mono",
        ui-monospace,
        monospace;

    font-size:.64rem;
}

.timeline-title {
    color:#e8f2f7;

    font-size:.77rem;
    font-weight:750;

    margin-top:3px;
}

.timeline-meta {
    color:#758c9e;

    font-size:.68rem;

    margin-top:3px;
}

.live-strip {
    display:flex;
    align-items:center;
    justify-content:space-between;

    gap:15px;

    padding:9px 13px;

    margin:0 0 14px;

    border:1px solid rgba(82,223,184,.12);

    background:
        linear-gradient(
            90deg,
            rgba(82,223,184,.06),
            rgba(88,216,255,.025)
        );

    border-radius:12px;

    color:#9eb7c7;

    font-size:.69rem;
}

.live-left {
    display:flex;
    gap:12px;
    align-items:center;
}

.live-dot {
    width:7px;
    height:7px;
    border-radius:50%;
    background:#52dfb8;
    box-shadow:0 0 15px rgba(82,223,184,.7);
}

[data-testid="stMetric"] {
    background:#0a1420;
    border:1px solid rgba(125,180,220,.1);
    padding:10px 12px;
    border-radius:14px;
}

[data-testid="stDataFrame"] {
    border:
        1px solid rgba(125,180,220,.08);

    border-radius:14px;

    overflow:hidden;
}

/* -------------------------------------------------------------------------
   PREMIUM COMMAND-CENTER SURFACE
   ------------------------------------------------------------------------- */

.stApp::before {
    content:"";
    position:fixed;
    inset:0;
    pointer-events:none;
    z-index:0;
    background-image:
        linear-gradient(rgba(88,216,255,.025) 1px, transparent 1px),
        linear-gradient(90deg, rgba(88,216,255,.025) 1px, transparent 1px);
    background-size:40px 40px;
    mask-image:linear-gradient(to bottom, rgba(0,0,0,.65), transparent 78%);
}

.block-container,
section[data-testid="stSidebar"] > div {
    position:relative;
    z-index:1;
}

/* Refined typography and spacing */
[data-testid="stMarkdownContainer"] p,
[data-testid="stCaptionContainer"] p,
label {
    letter-spacing:.005em;
}

/* Sidebar becomes a real operations rail */
section[data-testid="stSidebar"] {
    box-shadow:18px 0 60px rgba(0,0,0,.22);
}

section[data-testid="stSidebar"] .brand {
    position:relative;
    padding:7px 7px 15px;
}

section[data-testid="stSidebar"] .brand::after {
    content:"";
    display:block;
    height:1px;
    margin-top:15px;
    background:linear-gradient(90deg, rgba(88,216,255,.32), transparent);
}

.brand-copy { min-width:0; }

.brand-status {
    display:flex;
    align-items:center;
    gap:6px;
    margin:12px 1px 0;
    color:#6f899b;
    font-size:.55rem;
    font-weight:800;
    letter-spacing:.12em;
    text-transform:uppercase;
}

.brand-status-dot {
    width:6px;
    height:6px;
    flex:0 0 6px;
    border-radius:999px;
    background:#52dfb8;
    box-shadow:0 0 14px rgba(82,223,184,.7);
}

.brand-status-sep { color:#345162; }

section[data-testid="stSidebar"] [role="radiogroup"] {
    gap:4px;
}

section[data-testid="stSidebar"] [role="radiogroup"] > label {
    border:1px solid transparent;
    border-radius:12px;
    padding:7px 9px;
    margin:0;
    transition:all .18s ease;
    background:rgba(255,255,255,0);
}

section[data-testid="stSidebar"] [role="radiogroup"] > label:hover {
    background:rgba(88,216,255,.055);
    border-color:rgba(88,216,255,.10);
    transform:translateX(2px);
}

section[data-testid="stSidebar"] [role="radiogroup"] > label:has(input:checked) {
    background:linear-gradient(90deg, rgba(88,216,255,.12), rgba(82,223,184,.045));
    border-color:rgba(88,216,255,.18);
    box-shadow:inset 3px 0 0 #58d8ff, 0 8px 20px rgba(0,0,0,.14);
}

section[data-testid="stSidebar"] [role="radiogroup"] > label span {
    font-weight:700;
    font-size:.78rem;
}

/* Premium hero */
.hero {
    isolation:isolate;
}

.hero::before {
    content:"";
    position:absolute;
    width:380px;
    height:380px;
    right:-135px;
    top:-190px;
    border-radius:50%;
    border:1px solid rgba(88,216,255,.08);
    box-shadow:0 0 0 28px rgba(88,216,255,.025), 0 0 90px rgba(88,216,255,.06);
    z-index:-1;
}

.hero::after {
    content:"";
    position:absolute;
    left:0;
    right:0;
    bottom:0;
    height:1px;
    background:linear-gradient(90deg, transparent, rgba(88,216,255,.45), rgba(82,223,184,.28), transparent);
}

.hero-chip {
    box-shadow:inset 0 0 20px rgba(88,216,255,.035), 0 8px 25px rgba(0,0,0,.12);
    backdrop-filter:blur(10px);
}

/* KPI cards gain hierarchy and a subtle signal glow */
.kpi {
    position:relative;
    overflow:hidden;
}

.kpi::after {
    content:"";
    position:absolute;
    width:90px;
    height:90px;
    right:-44px;
    top:-46px;
    border-radius:50%;
    background:rgba(88,216,255,.09);
    filter:blur(10px);
}

.kpi:hover {
    transform:translateY(-2px);
    border-color:rgba(88,216,255,.18);
    box-shadow:0 16px 42px rgba(0,0,0,.24), inset 0 0 30px rgba(88,216,255,.025);
}

/* Live strip becomes a command telemetry ribbon */
.live-strip {
    position:relative;
    overflow:hidden;
    min-height:45px;
    background:
        linear-gradient(90deg, rgba(82,223,184,.085), rgba(88,216,255,.045) 55%, rgba(158,155,255,.035));
    box-shadow:0 8px 28px rgba(0,0,0,.12), inset 0 0 18px rgba(82,223,184,.025);
}

.live-strip::before {
    content:"";
    position:absolute;
    inset:0 auto 0 0;
    width:2px;
    background:linear-gradient(180deg, #52dfb8, #58d8ff);
    box-shadow:0 0 16px rgba(82,223,184,.55);
}

.live-left { min-width:0; }

.live-caption {
    display:block;
    color:#70899b;
    font-size:.62rem;
    margin-top:2px;
}

.live-meta {
    display:flex;
    align-items:center;
    gap:8px;
    white-space:nowrap;
}

.live-meta-label {
    color:#627d8f;
    font-size:.53rem;
    font-weight:850;
    letter-spacing:.14em;
}

.live-meta-value {
    color:#b7d6e3;
    font-family:"IBM Plex Mono", ui-monospace, monospace;
    font-size:.62rem;
}

/* Section labels feel like dashboard modules */
.section {
    display:flex;
    align-items:center;
    gap:9px;
}

.section::before {
    content:"";
    width:4px;
    height:16px;
    border-radius:4px;
    background:linear-gradient(180deg, #58d8ff, #52dfb8);
    box-shadow:0 0 12px rgba(88,216,255,.24);
}

.panel {
    backdrop-filter:blur(10px);
}

.note {
    box-shadow:inset 0 0 24px rgba(88,216,255,.018);
}

/* Inputs */
input, textarea {
    caret-color:#58d8ff;
}

[data-baseweb="input"] > div,
[data-baseweb="textarea"] > div,
[data-baseweb="select"] > div {
    border-radius:11px !important;
    border-color:rgba(125,180,220,.12) !important;
    background:rgba(6,13,22,.72) !important;
    transition:border-color .18s ease, box-shadow .18s ease, background .18s ease;
}

[data-baseweb="input"] > div:focus-within,
[data-baseweb="textarea"] > div:focus-within,
[data-baseweb="select"] > div:focus-within {
    border-color:rgba(88,216,255,.38) !important;
    box-shadow:0 0 0 3px rgba(88,216,255,.055) !important;
}

button[kind="primary"] {
    background:linear-gradient(135deg, #58d8ff 0%, #46c7df 56%, #52dfb8 100%) !important;
    color:#041019 !important;
    border:0 !important;
    box-shadow:0 10px 26px rgba(56,191,222,.18) !important;
    font-weight:850 !important;
}

button[kind="primary"]:hover {
    filter:brightness(1.06);
    transform:translateY(-1px);
}

/* Dataframes / tables */
[data-testid="stDataFrame"] {
    box-shadow:0 12px 32px rgba(0,0,0,.13);
}

[data-testid="stDataFrame"] table {
    background:transparent !important;
}

/* Plotly containers */
.stPlotlyChart {
    border:1px solid rgba(125,180,220,.06);
    border-radius:16px;
    background:linear-gradient(180deg, rgba(10,20,32,.42), rgba(5,10,17,.28));
    box-shadow:0 10px 28px rgba(0,0,0,.12);
    padding:4px;
}

/* Tabs, expanders and status widgets */
[data-testid="stExpander"] {
    border:1px solid rgba(125,180,220,.09) !important;
    border-radius:14px !important;
    background:rgba(8,15,25,.5) !important;
}

[data-testid="stMetricValue"] {
    letter-spacing:-.035em;
}

/* Scrollbar */
* {
    scrollbar-width:thin;
    scrollbar-color:rgba(88,216,255,.28) transparent;
}

*::-webkit-scrollbar { width:8px; height:8px; }
*::-webkit-scrollbar-track { background:transparent; }
*::-webkit-scrollbar-thumb {
    background:linear-gradient(180deg, rgba(88,216,255,.32), rgba(82,223,184,.22));
    border-radius:999px;
}

@media(max-width:800px) {
    .live-strip { align-items:flex-start; flex-direction:column; }
    .live-meta { width:100%; justify-content:space-between; }
}

button[kind="primary"],
button[kind="secondary"] {
    border-radius:10px;
}

@media(max-width:1150px) {

    .hero-grid {
        grid-template-columns:1fr;
    }
}

@media(max-width:650px) {

    .hero h1 {
        font-size:1.55rem;
    }
}

</style>
"""

st.html(CSS)


# =============================================================================
# GENERAL UTILITIES
# =============================================================================

def normalize_text(value: Any) -> str:
    text = str(value or "").lower()

    text = re.sub(
        r"https?://\S+",
        " ",
        text,
    )

    text = re.sub(
        r"[\u200b\u200c\u200d\ufeff]",
        "",
        text,
    )

    text = re.sub(
        r"\s+",
        " ",
        text,
    ).strip()

    return text


def content_hash(text: str) -> str:
    return hashlib.sha256(
        normalize_text(text).encode("utf-8")
    ).hexdigest()


def domain(value: str) -> str:
    try:
        return urlparse(
            value or ""
        ).netloc.lower()
    except Exception:
        return ""


def fmt_dt(value: Any) -> str:

    if value is None:
        return "—"

    try:
        if pd.isna(value):
            return "—"
    except Exception:
        pass

    try:
        return pd.Timestamp(value).strftime(
            "%d %b %Y • %H:%M UTC"
        )
    except Exception:
        return str(value)


def esc(value: Any) -> str:
    return html.escape(
        str(value or "")
    )


def kpi(
    label: str,
    value: str,
    note: str,
) -> None:

    st.html(
        f"""
        <div class="kpi">
            <div class="kpi-label">{esc(label)}</div>
            <div class="kpi-value">{esc(value)}</div>
            <div class="kpi-note">{esc(note)}</div>
        </div>
        """,
    )


def page_header(
    tag: str,
    title: str,
    subtitle: str,
    chip: str = "EVIDENCE-FIRST",
) -> None:

    st.html(
        f"""
        <div class="hero">
            <div class="hero-grid">
                <div>
                    <div class="eyebrow">{esc(tag)}</div>
                    <h1>{esc(title)}</h1>
                    <p>{esc(subtitle)}</p>
                </div>

                <div class="hero-chip">
                    ◈ {esc(chip)}
                </div>
            </div>
        </div>
        """
    )


def pill(
    label: str,
    kind: str = "cyan",
) -> str:

    return (
        f'<span class="pill pill-{kind}">'
        f'{esc(label)}'
        f'</span>'
    )


# =============================================================================
# API CONFIGURATION
# =============================================================================

def api_config_defaults() -> tuple[str, str, str]:
    url = ""
    username = ""
    password = os.getenv("SMMC_API_PASSWORD", "").strip()

    return url, username, password


# =============================================================================
# API
# =============================================================================

def build_api_query(
    query_text: str,
) -> dict[str, Any]:

    query = query_text.strip()

    if query:
        return {
            "match": {
                "content": query
            }
        }

    return {
        "match_all": {}
    }


def fetch_live_api(
    url: str,
    username: str,
    password: str,
    query_text: str,
    size: int,
    timeout: int = FETCH_TIMEOUT,
) -> tuple[dict[str, Any], int, str]:

    if not url.strip():
        raise ValueError(
            "API URL is empty."
        )

    payload = {
        "size": int(size),
        "query": build_api_query(
            query_text
        ),
    }

    auth = (
        HTTPBasicAuth(
            username,
            password,
        )
        if username
        else None
    )

    response = requests.post(
        url.strip(),
        auth=auth,
        json=payload,
        timeout=timeout,
    )

    if response.status_code != 200:

        raise RuntimeError(
            f"API returned HTTP "
            f"{response.status_code}: "
            f"{response.text[:800]}"
        )

    try:
        data = response.json()
    except ValueError as exc:
        raise RuntimeError(
            "API returned a non-JSON response."
        ) from exc

    if not isinstance(data, dict):
        raise RuntimeError(
            "API JSON response is not an object."
        )

    return (
        data,
        response.status_code,
        response.text,
    )


# =============================================================================
# DATA TRANSFORMATION
# =============================================================================

def flatten_payload(
    payload: dict[str, Any],
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:

    hits = (
        (payload.get("hits") or {})
        .get("hits")
        or []
    )

    rows: list[dict[str, Any]] = []
    media_rows: list[dict[str, Any]] = []

    for hit in hits:

        source = hit.get(
            "_source"
        ) or {}

        author = source.get(
            "author"
        ) or {}

        normalized = source.get(
            "normalized"
        ) or {}

        medias = source.get(
            "media_urls"
        ) or []

        row = {

            "es_id":
                hit.get("_id"),

            "es_index":
                hit.get("_index"),

            "internal_id":
                source.get("internal_id"),

            "post_id":
                str(
                    source.get("post_id")
                )
                if source.get("post_id")
                is not None
                else "",

            "content":
                source.get("content")
                or "",

            "url":
                source.get("url")
                or "",

            "created_at":
                source.get("created_at"),

            "received_at":
                source.get("received_at"),

            "updated_at":
                source.get("updated_at"),

            "post_source":
                source.get("post_source")
                or "unknown",

            "is_filtered":
                bool(
                    source.get(
                        "is_filtered",
                        False,
                    )
                ),

            "reactions_count":
                int(
                    source.get(
                        "reactions_count"
                    )
                    or 0
                ),

            "share_count":
                int(
                    source.get(
                        "share_count"
                    )
                    or 0
                ),

            "comment_count":
                int(
                    source.get(
                        "comment_count"
                    )
                    or 0
                ),

            "view_count":
                int(
                    source.get(
                        "view_count"
                    )
                    or 0
                ),

            "total_engagement":
                int(
                    source.get(
                        "total_engagement"
                    )
                    or 0
                ),

            "author_id":
                str(
                    author.get("id")
                )
                if author.get("id")
                is not None
                else "",

            "author_platform_id":
                str(
                    author.get(
                        "platform_id"
                    )
                )
                if author.get(
                    "platform_id"
                ) is not None
                else "",

            "author_name":
                author.get("name")
                or "Unknown",

            "author_platform":
                author.get("platform")
                or source.get("post_source")
                or "unknown",

            "followers_count":
                int(
                    author.get(
                        "followers_count"
                    )
                    or 0
                ),

            "verified":
                bool(
                    author.get(
                        "is_verified",
                        False,
                    )
                ),

            "profile_url":
                author.get(
                    "profile_url"
                )
                or "",

            "author_location":
                author.get("location"),

            "author_about":
                author.get("about"),

            "media_count":
                len(medias),

            "media_urls_csv":
                " || ".join(
                    [
                        str(
                            m.get("url")
                            or ""
                        )
                        for m in medias
                        if m.get("url")
                    ]
                ),

            "normalized_text":
                normalized.get("text")
                or "",

            "normalized_lang":
                normalized.get(
                    "lang"
                )
                or "und",

            "normalized_content_hash":
                normalized.get(
                    "content_hash"
                )
                or "",

            "normalized_canonical_id":
                normalized.get(
                    "canonical_id"
                ),

            "normalized_is_duplicate":
                bool(
                    normalized.get(
                        "is_duplicate",
                        False,
                    )
                ),

            "normalized_processed_at":
                normalized.get(
                    "processed_at"
                ),

            "normalized_url":
                normalized.get("url")
                or "",

            "upstream_normalized_present":
                bool(normalized),
        }

        row["text_norm"] = normalize_text(
            row["content"]
        )

        row["fallback_content_hash"] = (
            content_hash(
                row["content"]
            )
        )

        row["domain"] = domain(
            row["url"]
        )

        rows.append(row)

        for idx, media in enumerate(
            medias
        ):

            media_rows.append(
                {
                    "media_id":
                        f"{row['post_id']}-{idx}",

                    "post_id":
                        row["post_id"],

                    "author_name":
                        row["author_name"],

                    "platform":
                        row["post_source"],

                    "media_type":
                        media.get(
                            "media_type"
                        )
                        or "unknown",

                    "width":
                        media.get("width"),

                    "height":
                        media.get("height"),

                    "url":
                        media.get("url")
                        or "",
                }
            )

    df = pd.DataFrame(rows)

    if not df.empty:

        for column in [
            "created_at",
            "received_at",
            "updated_at",
            "normalized_processed_at",
        ]:

            df[column] = pd.to_datetime(
                df[column],
                errors="coerce",
                utc=True,
            )

        df["observation_delay_min"] = (
            (
                df["received_at"]
                - df["created_at"]
            )
            .dt.total_seconds()
            / 60
        )

        df["has_text"] = (
            df["text_norm"]
            .str.len()
            .gt(0)
        )

    return (
        df,
        media_rows,
    )


def api_total(
    payload: dict[str, Any],
) -> tuple[int, str]:

    total = (
        (payload.get("hits") or {})
        .get("total")
        or {}
    )

    if isinstance(total, dict):

        return (
            int(
                total.get(
                    "value"
                )
                or 0
            ),
            str(
                total.get(
                    "relation"
                )
                or ""
            ),
        )

    return (
        int(total or 0),
        "",
    )


# =============================================================================
# EMBEDDING MODEL
# =============================================================================

@st.cache_resource(
    show_spinner="Loading semantic embedding model…"
)
def load_embedding_model():

    try:

        from sentence_transformers import (
            SentenceTransformer
        )

        return SentenceTransformer(
            EMBEDDING_MODEL_NAME
        )

    except Exception:
        return None


# =============================================================================
# MULTI-SIGNAL SIMILARITY ENGINE
# =============================================================================

def _media_set(
    row: pd.Series,
) -> set[str]:

    value = str(
        row.get(
            "media_urls_csv",
            "",
        )
        or ""
    )

    return {
        x
        for x in value.split(" || ")
        if x
    }


def _top_distinctive_terms(
    texts: list[str],
) -> list[set[str]]:

    from sklearn.feature_extraction.text import (
        TfidfVectorizer
    )

    vectorizer = TfidfVectorizer(
        ngram_range=(1, 3),
        min_df=1,
        max_features=30000,
        sublinear_tf=True,
    )

    X = vectorizer.fit_transform(
        texts
    )

    features = np.asarray(
        vectorizer.get_feature_names_out()
    )

    dense = X.toarray()

    idf = np.asarray(
        vectorizer.idf_
    )

    output: list[set[str]] = []

    for row_index in range(
        dense.shape[0]
    ):

        scores = (
            dense[row_index]
            * idf
        )

        count = min(
            20,
            len(scores),
        )

        indices = np.argsort(
            scores
        )[-count:]

        terms = {
            str(features[i])
            for i in indices
            if scores[i] > 0
        }

        output.append(
            {
                term
                for term in terms
                if len(
                    term.replace(
                        " ",
                        "",
                    )
                )
                >= 4
            }
        )

    return output


@st.cache_data(
    show_spinner="Computing cross-post similarity and duplicate clusters…"
)
def compute_similarity_artifacts(
    df: pd.DataFrame,
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    str,
]:

    if df.empty:
        return (
            pd.DataFrame(),
            pd.DataFrame(),
            "No data.",
        )

    valid = (
        df[
            df["text_norm"]
            .fillna("")
            .str.len()
            .ge(16)
        ]
        .copy()
        .reset_index(drop=True)
    )

    if len(valid) < 2:

        return (
            pd.DataFrame(),
            pd.DataFrame(),
            "Fewer than two usable posts.",
        )

    texts = valid[
        "text_norm"
    ].tolist()

    model = load_embedding_model()

    semantic = None

    method = (
        "TF-IDF fallback; "
        "embedding model unavailable"
    )

    if model is not None:

        try:

            embeddings = np.asarray(
                model.encode(
                    texts,
                    normalize_embeddings=True,
                    show_progress_bar=False,
                )
            )

            semantic = (
                embeddings
                @ embeddings.T
            )

            method = (
                "384-dimensional "
                "multilingual sentence vectors "
                "+ lexical corroboration"
            )

        except Exception:

            semantic = None

    from sklearn.feature_extraction.text import (
        TfidfVectorizer
    )

    from sklearn.metrics.pairwise import (
        cosine_similarity
    )

    vectorizer = TfidfVectorizer(
        ngram_range=(1, 3),
        min_df=1,
        max_features=30000,
        sublinear_tf=True,
    )

    X = vectorizer.fit_transform(
        texts
    )

    lexical = cosine_similarity(
        X
    )

    distinctive_terms = (
        _top_distinctive_terms(
            texts
        )
    )

    rows: list[
        dict[str, Any]
    ] = []

    for i in range(
        len(valid)
    ):

        for j in range(
            i + 1,
            len(valid),
        ):

            a = valid.iloc[i]
            b = valid.iloc[j]

            sem = (
                float(
                    semantic[i, j]
                )
                if semantic is not None
                else 0.0
            )

            lex = float(
                lexical[i, j]
            )

            shared_terms = (
                distinctive_terms[i]
                &
                distinctive_terms[j]
            )

            phrase_overlap = min(
                1.0,
                len(shared_terms)
                / 3.0,
            )

            same_url = bool(
                a["url"]
                and b["url"]
                and a["url"]
                == b["url"]
            )

            same_media = bool(
                _media_set(a)
                &
                _media_set(b)
            )

            exact_text = bool(
                a["text_norm"]
                and b["text_norm"]
                and a["text_norm"]
                == b["text_norm"]
            )

            time_gap_hours = None

            close_in_time = False

            if (
                pd.notna(
                    a["created_at"]
                )
                and pd.notna(
                    b["created_at"]
                )
            ):

                time_gap_hours = (
                    abs(
                        (
                            a["created_at"]
                            - b["created_at"]
                        ).total_seconds()
                    )
                    / 3600.0
                )

                close_in_time = (
                    time_gap_hours
                    <= 6
                )

            lexical_gate = (
                lex >= 0.20
            )

            phrase_gate = (
                phrase_overlap > 0
            )

            corroborators = (
                int(lexical_gate)
                + int(phrase_gate)
                + int(same_url)
                + int(same_media)
                + int(exact_text)
            )

            # When a semantic embedding model is loaded, require the
            # semantic score to clear the threshold (its own signal).
            # When no embedding model is available (semantic is None),
            # fall back to a strong lexical/exact-text signal instead of
            # a hardcoded sem=0.0 — otherwise nothing would ever match,
            # silently defeating the documented "TF-IDF fallback".
            if semantic is not None:
                semantic_gate = (
                    sem
                    >= SEMANTIC_THRESHOLD
                )
            else:
                semantic_gate = (
                    lex >= SEMANTIC_THRESHOLD
                    or exact_text
                )

            if not semantic_gate:
                continue

            if corroborators < 1:
                continue

            if semantic is not None:

                score = (
                    0.55
                    * max(
                        0.0,
                        sem,
                    )
                    +
                    0.22
                    * min(
                        1.0,
                        lex,
                    )
                    +
                    0.08
                    * phrase_overlap
                    +
                    0.07
                    * int(
                        same_media
                    )
                    +
                    0.05
                    * int(
                        same_url
                    )
                    +
                    0.03
                    * int(
                        exact_text
                    )
                )

            else:

                # Fallback weighting: redistributes the semantic
                # signal's weight onto lexical similarity, since no
                # embedding vector is available to score with.
                score = (
                    0.55
                    * min(
                        1.0,
                        lex,
                    )
                    +
                    0.20
                    * phrase_overlap
                    +
                    0.12
                    * int(
                        same_media
                    )
                    +
                    0.08
                    * int(
                        same_url
                    )
                    +
                    0.05
                    * int(
                        exact_text
                    )
                )

            if close_in_time:
                score += 0.02

            score = min(
                1.0,
                score,
            )

            if score < PAIR_THRESHOLD:
                continue

            evidence = (
                [
                    f"semantic={sem:.3f}"
                ]
                if semantic is not None
                else [
                    "semantic=n/a (TF-IDF fallback)"
                ]
            )

            if lexical_gate:
                evidence.append(
                    f"lexical={lex:.3f}"
                )

            if phrase_gate:
                evidence.append(
                    f"distinctive_terms={len(shared_terms)}"
                )

            if exact_text:
                evidence.append(
                    "exact_normalized_text"
                )

            if same_url:
                evidence.append(
                    "same_url"
                )

            if same_media:
                evidence.append(
                    "same_media"
                )

            if close_in_time:
                evidence.append(
                    f"within_6h={time_gap_hours:.2f}h"
                )

            rows.append(
                {
                    "post_a":
                        str(a["post_id"]),

                    "post_b":
                        str(b["post_id"]),

                    "semantic_score":
                        sem,

                    "lexical_score":
                        lex,

                    "distinctive_terms":
                        ", ".join(
                            sorted(
                                shared_terms
                            )
                        )[:300],

                    "same_url":
                        same_url,

                    "same_media":
                        same_media,

                    "exact_text":
                        exact_text,

                    "close_in_time":
                        close_in_time,

                    "time_gap_hours":
                        time_gap_hours,

                    "independent_signals":
                        corroborators + 1,

                    "similarity_score":
                        round(
                            float(score),
                            4,
                        ),

                    "evidence":
                        " • ".join(
                            evidence
                        ),
                }
            )

    pairs = pd.DataFrame(
        rows
    )

    if pairs.empty:

        return (
            pairs,
            pd.DataFrame(),
            method,
        )

    nodes = (
        set(
            pairs["post_a"]
        )
        |
        set(
            pairs["post_b"]
        )
    )

    parent = {
        node: node
        for node in nodes
    }

    def find(
        node: str,
    ) -> str:

        while parent[node] != node:

            parent[node] = parent[
                parent[node]
            ]

            node = parent[node]

        return node

    def union(
        first: str,
        second: str,
    ) -> None:

        root_a = find(
            first
        )

        root_b = find(
            second
        )

        if root_a != root_b:
            parent[root_b] = root_a

    for _, pair in pairs.iterrows():

        union(
            pair["post_a"],
            pair["post_b"],
        )

    groups_map: dict[
        str,
        list[str],
    ] = defaultdict(list)

    for node in nodes:

        groups_map[
            find(node)
        ].append(
            node
        )

    group_records = []

    ordered_groups = sorted(
        groups_map.items(),
        key=lambda item: (
            -len(item[1]),
            str(item[0]),
        ),
    )

    for number, (
        _root,
        members,
    ) in enumerate(
        ordered_groups,
        start=1,
    ):

        group_id = (
            f"SIM-{number:03d}"
        )

        member_set = set(
            members
        )

        edge_frame = pairs[
            pairs["post_a"]
            .isin(member_set)
            &
            pairs["post_b"]
            .isin(member_set)
        ]

        member_df = df[
            df["post_id"]
            .isin(member_set)
        ]

        group_records.append(
            {
                "group_id":
                    group_id,

                "posts":
                    len(members),

                "edges":
                    len(edge_frame),

                "strongest_score":
                    float(
                        edge_frame[
                            "similarity_score"
                        ].max()
                    ),

                "mean_score":
                    float(
                        edge_frame[
                            "similarity_score"
                        ].mean()
                    ),

                "platforms":
                    ", ".join(
                        sorted(
                            member_df[
                                "post_source"
                            ]
                            .dropna()
                            .unique()
                        )
                    ),

                "authors":
                    int(
                        member_df[
                            "author_id"
                        ].nunique()
                    ),

                "first_created":
                    member_df[
                        "created_at"
                    ].min(),

                "last_created":
                    member_df[
                        "created_at"
                    ].max(),

                "first_received":
                    member_df[
                        "received_at"
                    ].min(),

                "members":
                    ",".join(
                        map(
                            str,
                            members,
                        )
                    ),
            }
        )

    return (
        pairs.sort_values(
            [
                "similarity_score",
                "independent_signals",
            ],
            ascending=False,
        ).reset_index(
            drop=True
        ),
        pd.DataFrame(
            group_records
        ),
        method,
    )


# =============================================================================
# TRACTION
# =============================================================================

def group_traction(
    member_df: pd.DataFrame,
) -> dict[str, Any]:

    if member_df.empty:

        return {
            "peak_bucket": None,
            "traction_onset": None,
            "growth": None,
            "series": pd.DataFrame(),
        }

    timeline = (
        member_df
        .dropna(
            subset=[
                "created_at"
            ]
        )
        .sort_values(
            "created_at"
        )
        .copy()
    )

    if timeline.empty:

        return {
            "peak_bucket": None,
            "traction_onset": None,
            "growth": None,
            "series": pd.DataFrame(),
        }

    timeline["bucket"] = (
        timeline[
            "created_at"
        ].dt.floor("6h")
    )

    series = (
        timeline
        .groupby("bucket")
        .agg(
            posts=(
                "post_id",
                "count",
            ),
            current_engagement=(
                "total_engagement",
                "sum",
            ),
        )
        .reset_index()
    )

    series[
        "rolling_posts"
    ] = (
        series["posts"]
        .rolling(
            2,
            min_periods=1,
        )
        .sum()
    )

    series[
        "previous_baseline"
    ] = (
        series[
            "rolling_posts"
        ]
        .shift(1)
        .rolling(
            4,
            min_periods=1,
        )
        .median()
    )

    series[
        "acceleration"
    ] = np.where(
        series[
            "previous_baseline"
        ]
        > 0,
        (
            series[
                "rolling_posts"
            ]
            /
            series[
                "previous_baseline"
            ]
        ),
        np.nan,
    )

    onset = series[
        (
            series[
                "rolling_posts"
            ]
            >= 2
        )
        &
        (
            series[
                "acceleration"
            ]
            >= 2
        )
    ]

    peak = (
        series.loc[
            series[
                "posts"
            ].idxmax()
        ]
        if not series.empty
        else None
    )

    growth = None

    if len(series) >= 2:

        first = float(
            series[
                "posts"
            ].iloc[0]
        )

        last = float(
            series[
                "posts"
            ].iloc[-1]
        )

        growth = (
            last - first
        ) / max(
            first,
            1.0,
        )

    return {
        "peak_bucket":
            (
                peak["bucket"]
                if peak is not None
                else None
            ),

        "traction_onset":
            (
                onset[
                    "bucket"
                ].iloc[0]
                if not onset.empty
                else None
            ),

        "growth":
            growth,

        "series":
            series,
    }


# =============================================================================
# OPTIONAL CONTENT-RISK MODEL
# =============================================================================

CONTENT_LABELS = [
    "content indicating or promoting imminent violence",
    "content threatening public safety or critical infrastructure",
    "content promoting communal hatred or hostility",
    "content organizing blockades, riots, or property destruction",
    "peaceful civic advocacy journalism or commentary",
]


@st.cache_resource(
    show_spinner="Loading content-risk classifier…"
)
def load_content_risk_pipeline():

    if not ENABLE_RISK_MODEL:
        return None

    try:

        from transformers import pipeline

        return pipeline(
            "zero-shot-classification",
            model=(
                "MoritzLaurer/"
                "multilingual-MiniLMv2-L6-mnli-xnli"
            ),
            device=-1,
        )

    except Exception:
        return None


def content_indicator(
    text: str,
) -> dict[str, Any]:

    pipeline_model = (
        load_content_risk_pipeline()
    )

    if (
        pipeline_model is None
        or not text.strip()
    ):

        return {
            "available":
                False,

            "label":
                None,

            "confidence":
                None,

            "scores":
                {},
        }

    clipped = text[
        :5000
    ]

    try:

        result = pipeline_model(
            clipped,
            CONTENT_LABELS,
            multi_label=True,
        )

        scores = {
            label:
                float(score)

            for label, score
            in zip(
                result[
                    "labels"
                ],
                result[
                    "scores"
                ],
                strict=True,
            )
        }

        return {
            "available":
                True,

            "label":
                result[
                    "labels"
                ][0],

            "confidence":
                float(
                    result[
                        "scores"
                    ][0]
                ),

            "scores":
                scores,
        }

    except Exception:

        return {
            "available":
                False,

            "label":
                None,

            "confidence":
                None,

            "scores":
                {},
        }


# =============================================================================
# IMPACT INDICATOR
# =============================================================================

def percentile_score(
    series: pd.Series,
    value: float,
    ceiling: float,
) -> float:

    numeric = (
        pd.to_numeric(
            series,
            errors="coerce",
        )
        .fillna(0)
    )

    if (
        len(numeric) < 2
        or float(
            numeric.max()
        )
        ==
        float(
            numeric.min()
        )
    ):

        return min(
            ceiling,
            0.0
            if value <= 0
            else ceiling * 0.55,
        )

    return float(
        np.clip(
            (
                (
                    value
                    -
                    numeric.min()
                )
                /
                (
                    numeric.max()
                    -
                    numeric.min()
                )
                * ceiling
            ),
            0,
            ceiling,
        )
    )


def impact_assessment(
    member_df: pd.DataFrame,
    all_groups: pd.DataFrame,
) -> dict[str, Any]:

    traction = group_traction(
        member_df
    )

    posts = len(
        member_df
    )

    platforms = int(
        member_df[
            "post_source"
        ].nunique()
    )

    engagement = int(
        member_df[
            "total_engagement"
        ].sum()
    )

    growth = (
        traction["growth"]
        or 0.0
    )

    propagation_points = min(
        25.0,
        posts * 2.2,
    )

    platform_points = min(
        15.0,
        platforms * 5.0,
    )

    growth_points = min(
        20.0,
        max(
            0.0,
            growth,
        )
        * 18.0,
    )

    if (
        not all_groups.empty
        and "engagement_sum"
        in all_groups.columns
    ):

        engagement_points = (
            percentile_score(
                all_groups[
                    "engagement_sum"
                ],
                engagement,
                10.0,
            )
        )

    else:
        engagement_points = 0.0

    combined_content = "\n".join(
        member_df
        .sort_values(
            "created_at"
        )[
            "content"
        ]
        .head(5)
        .tolist()
    )

    content = content_indicator(
        combined_content
    )

    content_points = 0.0

    if (
        content["available"]
        and content["label"]
        != CONTENT_LABELS[-1]
    ):

        content_points = (
            (
                content[
                    "confidence"
                ]
                or 0.0
            )
            * 30.0
        )

    total = min(
        100.0,
        propagation_points
        + platform_points
        + growth_points
        + engagement_points
        + content_points,
    )

    if total >= 75:
        level = "HIGH"

    elif total >= 50:
        level = "ELEVATED"

    elif total >= 25:
        level = "GUARDED"

    else:
        level = "LOW"

    return {

        "score":
            round(
                total,
                1,
            ),

        "level":
            level,

        "propagation":
            round(
                propagation_points,
                1,
            ),

        "breadth":
            round(
                platform_points,
                1,
            ),

        "growth":
            round(
                growth_points,
                1,
            ),

        "engagement":
            round(
                engagement_points,
                1,
            ),

        "content":
            round(
                content_points,
                1,
            ),

        "content_indicator":
            content,

        "traction":
            traction,
    }


# =============================================================================
# GROUP SUMMARY
# =============================================================================

def build_group_summary(
    df: pd.DataFrame,
    groups: pd.DataFrame,
) -> pd.DataFrame:

    if groups.empty:
        return groups

    records = []

    for _, group in groups.iterrows():

        members = str(
            group["members"]
        ).split(",")

        member_df = df[
            df["post_id"]
            .isin(members)
        ]

        traction = group_traction(
            member_df
        )

        records.append(
            {
                **group.to_dict(),

                "engagement_sum":
                    int(
                        member_df[
                            "total_engagement"
                        ].sum()
                    ),

                "peak_bucket":
                    traction[
                        "peak_bucket"
                    ],

                "traction_onset":
                    traction[
                        "traction_onset"
                    ],
            }
        )

    return pd.DataFrame(
        records
    )


# =============================================================================
# REVIEW / AUDIT
# =============================================================================

def ensure_review_db() -> None:

    connection = sqlite3.connect(
        DB
    )

    try:

        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS reviews (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                object_type TEXT NOT NULL,
                object_id TEXT NOT NULL,
                decision TEXT NOT NULL,
                rationale TEXT NOT NULL,
                reviewer TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS audit_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                actor TEXT NOT NULL,
                action TEXT NOT NULL,
                object_type TEXT NOT NULL,
                object_id TEXT NOT NULL,
                details TEXT
            );
            """
        )

        connection.commit()

    finally:

        connection.close()


def record_review(
    object_type: str,
    object_id: str,
    decision: str,
    rationale: str,
    reviewer: str,
) -> None:

    now = datetime.now(
        timezone.utc
    ).isoformat()

    connection = sqlite3.connect(
        DB
    )

    try:

        connection.execute(
            """
            INSERT INTO reviews
            (
                object_type,
                object_id,
                decision,
                rationale,
                reviewer,
                created_at
            )
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                object_type,
                object_id,
                decision,
                rationale,
                reviewer,
                now,
            ),
        )

        connection.execute(
            """
            INSERT INTO audit_log
            (
                timestamp,
                actor,
                action,
                object_type,
                object_id,
                details
            )
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                now,
                reviewer,
                "review_decision",
                object_type,
                object_id,
                rationale,
            ),
        )

        connection.commit()

    finally:

        connection.close()


def read_reviews() -> pd.DataFrame:

    connection = sqlite3.connect(
        DB
    )

    try:

        return pd.read_sql_query(
            """
            SELECT *
            FROM reviews
            ORDER BY id DESC
            """,
            connection,
        )

    finally:

        connection.close()


def read_audit() -> pd.DataFrame:

    connection = sqlite3.connect(
        DB
    )

    try:

        return pd.read_sql_query(
            """
            SELECT *
            FROM audit_log
            ORDER BY id DESC
            LIMIT 200
            """,
            connection,
        )

    finally:

        connection.close()


ensure_review_db()


# =============================================================================
# SESSION / LIVE INGESTION STATE
# =============================================================================

if "payload" not in st.session_state:
    st.session_state["payload"] = None

if "last_fetch_monotonic" not in st.session_state:
    st.session_state[
        "last_fetch_monotonic"
    ] = 0.0

if "last_fetch_at" not in st.session_state:
    st.session_state[
        "last_fetch_at"
    ] = None

if "last_fetch_status" not in st.session_state:
    st.session_state[
        "last_fetch_status"
    ] = "NOT FETCHED"

if "last_fetch_error" not in st.session_state:
    st.session_state[
        "last_fetch_error"
    ] = None


# =============================================================================
# SIDEBAR
# =============================================================================

default_url, default_user, default_pass = (
    api_config_defaults()
)


with st.sidebar:

    st.html("""
    <div class='brand'>
        <div class='brand-row'>
            <div class='brand-mark'>◈</div>
            <div class='brand-copy'>
                <div class='brand-title'>SMMC Intelligence</div>
                <div class='brand-sub'>SOCIAL MEDIA MONITORING CELL</div>
            </div>
        </div>
        <div class='brand-status'>
            <span class='brand-status-dot'></span>
            <span>LIVE ANALYTICS</span>
            <span class='brand-status-sep'>•</span>
            <span>EVIDENCE FIRST</span>
        </div>
    </div>
    """)

    st.html(
        '<div class="section-sub">OPERATIONS</div>',
    )

    pages = [
        "Command Center",
        "Claim Lineage",
        "Similarity Groups",
        "Traction & Impact",
        "Posts",
        "Propagation",
        "Media Intelligence",
        "Trends",
        "Review Queue",
    ]

    page = st.radio(
        "NAV",
        pages,
        label_visibility="collapsed",
    )

    st.divider()

    st.markdown(
        "**LIVE API**"
    )

    api_url = st.text_input(
        "Endpoint",
        value=st.session_state.get(
            "api_url",
            default_url,
        ),
        placeholder=(
            "http://host:9200/index/_search"
        ),
    )

    api_user = st.text_input(
        "Username",
        value=st.session_state.get(
            "api_user",
            default_user,
        ),
    )

    api_pass = st.text_input(
        "Password",
        value=st.session_state.get(
            "api_pass",
            default_pass,
        ),
        type="password",
    )

    api_query = st.text_input(
        "Investigation search",
        value=st.session_state.get(
            "api_query",
            "",
        ),
        placeholder=(
            "Optional. Blank = match_all"
        ),
    )

    api_size = st.number_input(
        "Records per request",
        min_value=1,
        max_value=10000,
        value=int(
            st.session_state.get(
                "api_size",
                100,
            )
        ),
        step=10,
    )

    st.html(
        '<div class="section-sub">REFRESH</div>',
    )

    live_mode = st.toggle(
        "Live refresh",
        value=True,
        help=(
            "When enabled the dashboard "
            "refreshes its in-memory API "
            "response at the selected interval."
        ),
    )

    refresh_seconds = st.selectbox(
        "Refresh interval",
        [15, 30, 60, 120, 300],
        index=2,
    )

    manual_fetch = st.button(
        "↻ Fetch now",
        width="stretch",
        type="primary",
    )


# =============================================================================
# LIVE FETCH DECISION
# =============================================================================

now_monotonic = time.monotonic()

last_fetch_monotonic = float(
    st.session_state[
        "last_fetch_monotonic"
    ]
)

auto_fetch_due = (
    st.session_state["payload"]
    is None
    or (
        live_mode
        and (
            now_monotonic
            - last_fetch_monotonic
            >= refresh_seconds
        )
    )
)

should_fetch = (
    manual_fetch
    or auto_fetch_due
)


# =============================================================================
# LIVE API FETCH
# =============================================================================

if should_fetch:

    try:

        fetch_size = min(
            int(api_size),
            MAX_AUTO_FETCH_SIZE
            if live_mode
            else int(api_size),
        )

        payload, status_code, _raw_text = (
            fetch_live_api(
                api_url,
                api_user,
                api_pass,
                api_query,
                fetch_size,
            )
        )

        st.session_state[
            "payload"
        ] = payload

        st.session_state[
            "last_fetch_monotonic"
        ] = time.monotonic()

        st.session_state[
            "last_fetch_at"
        ] = datetime.now(
            timezone.utc
        )

        st.session_state[
            "last_fetch_status"
        ] = (
            f"CONNECTED • HTTP "
            f"{status_code}"
        )

        st.session_state[
            "last_fetch_error"
        ] = None

        st.session_state[
            "api_url"
        ] = api_url

        st.session_state[
            "api_user"
        ] = api_user

        st.session_state[
            "api_pass"
        ] = api_pass

        st.session_state[
            "api_query"
        ] = api_query

        st.session_state[
            "api_size"
        ] = api_size

    except Exception as exc:

        st.session_state[
            "last_fetch_status"
        ] = (
            "NOT_CONFIGURED"
            if not api_url.strip()
            else "DEGRADED"
        )

        st.session_state[
            "last_fetch_error"
        ] = str(exc)


# =============================================================================
# CURRENT IN-MEMORY DATA ONLY
# =============================================================================

payload = st.session_state.get(
    "payload"
)

if payload is None:

    df = pd.DataFrame()
    media_rows = []

    reported = 0
    relation = ""

else:

    df, media_rows = (
        flatten_payload(
            payload
        )
    )

    reported, relation = (
        api_total(
            payload
        )
    )


# =============================================================================
# SIDEBAR STATUS
# =============================================================================

with st.sidebar:

    st.divider()

    if (
        st.session_state[
            "last_fetch_status"
        ]
        .startswith("CONNECTED")
    ):

        st.html(
            """
            <div class="status">
                <span class="dot dot-green"></span>
                LIVE API CONNECTED
            </div>
            """,
        )

    elif (
        st.session_state[
            "last_fetch_status"
        ]
        == "DEGRADED"
    ):

        st.html(
            """
            <div class="status">
                <span class="dot dot-red"></span>
                API DEGRADED
            </div>
            """,
        )

    elif (
        st.session_state[
            "last_fetch_status"
        ]
        == "NOT_CONFIGURED"
    ):

        st.html(
            """
            <div class="status">
                <span class="dot dot-amber"></span>
                NOT CONFIGURED
            </div>
            """,
        )

    else:

        st.html(
            """
            <div class="status">
                <span class="dot dot-amber"></span>
                NOT FETCHED
            </div>
            """,
        )

    if st.session_state[
        "last_fetch_at"
    ] is not None:

        st.caption(
            "Last successful fetch: "
            +
            fmt_dt(
                st.session_state[
                    "last_fetch_at"
                ]
            )
        )

    if (
        st.session_state[
            "last_fetch_error"
        ]
    ):

        if not api_url.strip():
            # First run / not configured yet — this isn't a real failure,
            # so don't greet the user with a red error box.
            st.info(
                "Enter an API endpoint above to start fetching live data."
            )
        else:
            st.error(
                st.session_state[
                    "last_fetch_error"
                ]
            )

    st.caption(
        f"Returned: {len(df):,} posts"
    )

    st.caption(
        "API matches: "
        f"{reported:,}"
        +
        (
            "+"
            if relation
            == "gte"
            else ""
        )
    )

    st.html(
        pill(
            "Raw API data not stored",
            "green",
        ),
    )

    st.caption(
        "Only analyst review/audit "
        "records are persisted locally."
    )


# =============================================================================
# LIVE STATUS STRIP
# =============================================================================

if payload is not None:

    last_fetch_text = (
        fmt_dt(
            st.session_state["last_fetch_at"]
        )
        if st.session_state["last_fetch_at"]
        else "—"
    )

    live_html = (
        f'<div class="live-strip">'
        f'<div class="live-left">'
        f'<span class="live-dot"></span>'
        f'<div>'
        f'<strong>LIVE SOURCE</strong>'
        f'<span class="live-caption">Current API response is held in memory only</span>'
        f'</div>'
        f'</div>'
        f'<div class="live-meta">'
        f'<span class="live-meta-label">LAST FETCH</span>'
        f'<span class="live-meta-value">{esc(last_fetch_text)}</span>'
        f'</div>'
        f'</div>'
    )

    st.html(
        live_html,
    )


# =============================================================================
# SIMILARITY ARTIFACTS
# =============================================================================

pairs = pd.DataFrame()
groups = pd.DataFrame()
similarity_method = ""

if (
    not df.empty
    and len(df) >= 2
):

    pairs, groups, similarity_method = (
        compute_similarity_artifacts(
            df
        )
    )

summary_groups = (
    build_group_summary(
        df,
        groups,
    )
    if not groups.empty
    else pd.DataFrame()
)


# =============================================================================
# COMMAND CENTER
# =============================================================================

if page == "Command Center":

    page_header(
        "COMMAND CENTER",
        "SMMC Media Intelligence Command Center",
        (
            "Live operating picture for "
            "source acquisition, narrative "
            "similarity, propagation, media "
            "signals and analyst review."
        ),
    )

    if df.empty:

        st.warning(
            "No live API data is currently "
            "available. Configure the API "
            "connection in the sidebar."
        )

    else:

        st.html(
            f"""
            <div class="note">
                <strong>Data boundary:</strong>
                Elasticsearch reports
                {reported:,}
                {"+" if relation == "gte" else ""}
                matching records.
                This request returned
                {len(df):,}
                records. All current
                findings are bounded by
                the records returned in
                this live response.
            </div>
            """,
        )

        cards = st.columns(
            6
        )

        values = [
            (
                "RETURNED POSTS",
                f"{len(df):,}",
                "current API response",
            ),

            (
                "SIMILARITY GROUPS",
                f"{len(groups):,}",
                "multi-signal groups",
            ),

            (
                "GROUPED POSTS",
                (
                    f"{int(summary_groups.posts.sum()):,}"
                    if not summary_groups.empty
                    else "0"
                ),
                "posts in qualified groups",
            ),

            (
                "PLATFORMS",
                f"{df.post_source.nunique():,}",
                "represented in response",
            ),

            (
                "MEDIA ITEMS",
                f"{len(media_rows):,}",
                "source metadata",
            ),

            (
                "ENGAGEMENT",
                f"{int(df.total_engagement.sum()):,}",
                "source-reported snapshot",
            ),
        ]

        for column, value in zip(
            cards,
            values,
            strict=True,
        ):

            with column:
                kpi(
                    *value
                )

        left, right = st.columns(
            [1.3, 0.7]
        )

        with left:

            st.html(
                """
                <div class="section">
                    Activity / propagation volume
                </div>
                """,
            )

            timeline = (
                df
                .dropna(
                    subset=[
                        "created_at"
                    ]
                )
                .copy()
            )

            if not timeline.empty:

                timeline["bucket"] = (
                    timeline[
                        "created_at"
                    ].dt.floor("6h")
                )

                activity = (
                    timeline
                    .groupby(
                        "bucket"
                    )
                    .size()
                    .reset_index(
                        name="posts"
                    )
                )

                fig = px.area(
                    activity,
                    x="bucket",
                    y="posts",
                    template="plotly_dark",
                )

                fig.update_traces(
                    line=dict(
                        color="#58d8ff",
                        width=2,
                    ),
                    fillcolor=(
                        "rgba(88,216,255,.11)"
                    ),
                )

                fig.update_layout(
                    height=320,
                    margin=dict(
                        l=0,
                        r=0,
                        t=4,
                        b=0,
                    ),
                    paper_bgcolor=(
                        "rgba(0,0,0,0)"
                    ),
                    plot_bgcolor=(
                        "rgba(0,0,0,0)"
                    ),
                    xaxis_title=None,
                    yaxis_title=None,
                )

                st.plotly_chart(
                    fig,
                    width="stretch",
                )

        with right:

            st.html(
                """
                <div class="section">
                    Platform mix
                </div>
                """,
            )

            platform_counts = (
                df
                .groupby(
                    "post_source"
                )
                .size()
                .reset_index(
                    name="posts"
                )
            )

            fig = px.pie(
                platform_counts,
                names="post_source",
                values="posts",
                hole=0.68,
                template="plotly_dark",
            )

            fig.update_traces(
                textposition="outside",
                textinfo="label+percent",
            )

            fig.update_layout(
                height=320,
                margin=dict(
                    l=0,
                    r=0,
                    t=0,
                    b=0,
                ),
                paper_bgcolor=(
                    "rgba(0,0,0,0)"
                ),
                showlegend=False,
            )

            st.plotly_chart(
                fig,
                width="stretch",
            )

        left, right = st.columns(
            2
        )

        with left:

            st.html(
                """
                <div class="section">
                    Emerging similarity groups
                </div>
                """,
            )

            if summary_groups.empty:

                st.info(
                    "No multi-signal "
                    "similarity groups "
                    "crossed the current rule."
                )

            else:

                table = (
                    summary_groups
                    .sort_values(
                        [
                            "posts",
                            "mean_score",
                        ],
                        ascending=False,
                    )
                    .head(10)
                    .copy()
                )

                table["window"] = (
                    table.apply(
                        lambda row:
                        f"{fmt_dt(row['first_created'])}"
                        f" → "
                        f"{fmt_dt(row['last_created'])}",
                        axis=1,
                    )
                )

                table["mean_score"] = (
                    table[
                        "mean_score"
                    ]
                    .map(
                        lambda value:
                        f"{value:.3f}"
                    )
                )

                st.dataframe(
                    table[
                        [
                            "group_id",
                            "posts",
                            "platforms",
                            "engagement_sum",
                            "window",
                            "mean_score",
                        ]
                    ],
                    width="stretch",
                    hide_index=True,
                    height=300,
                )

        with right:

            st.html(
                """
                <div class="section">
                    Newest observed records
                </div>
                """,
            )

            newest = (
                df
                .sort_values(
                    "received_at",
                    ascending=False,
                )
                .head(10)
                [
                    [
                        "author_name",
                        "post_source",
                        "received_at",
                        "content",
                    ]
                ]
                .copy()
            )

            newest[
                "received_at"
            ] = newest[
                "received_at"
            ].map(
                fmt_dt
            )

            newest[
                "content"
            ] = (
                newest[
                    "content"
                ]
                .str.replace(
                    r"\s+",
                    " ",
                    regex=True,
                )
                .str.slice(
                    0,
                    110,
                )
            )

            st.dataframe(
                newest,
                width="stretch",
                hide_index=True,
                height=300,
            )


# =============================================================================
# CLAIM LINEAGE
# =============================================================================

elif page == "Claim Lineage":

    page_header(
        "CLAIM INTELLIGENCE",
        "Claim & Narrative Lineage",
        (
            "Trace observable narrative "
            "variation through time without "
            "mistaking earliest available "
            "evidence for original authorship."
        ),
        "ORIGIN ≠ EARLIEST",
    )

    st.html(
        """
        <div class="note">
            <strong>Attribution rule:</strong>
            “Earliest available” means the
            earliest matching record available
            in the live API response.
            It is not proof of origin.
        </div>
        """,
    )

    query = st.text_input(
        "Investigate a claim or phrase",
        placeholder=(
            "Enter a distinctive phrase, "
            "sentence, hashtag or claim..."
        ),
    )

    work = df.copy()

    if query.strip():

        normalized_query = (
            normalize_text(
                query
            )
        )

        work = work[
            work[
                "text_norm"
            ].str.contains(
                re.escape(
                    normalized_query
                ),
                na=False,
            )
        ]

    if work.empty:

        st.info(
            "No matching records "
            "in the current live response."
        )

    else:

        metric_columns = st.columns(
            4
        )

        metric_columns[
            0
        ].metric(
            "Matching posts",
            len(work),
        )

        metric_columns[
            1
        ].metric(
            "Authors",
            int(
                work[
                    "author_id"
                ].nunique()
            ),
        )

        metric_columns[
            2
        ].metric(
            "Platforms",
            int(
                work[
                    "post_source"
                ].nunique()
            ),
        )

        metric_columns[
            3
        ].metric(
            "Media-backed",
            int(
                work[
                    "media_count"
                ]
                .gt(0)
                .sum()
            ),
        )

        created = work[
            work[
                "created_at"
            ].notna()
        ]

        received = work[
            work[
                "received_at"
            ].notna()
        ]

        earliest = (
            created.loc[
                created[
                    "created_at"
                ].idxmin()
            ]
            if not created.empty
            else None
        )

        first_received = (
            received.loc[
                received[
                    "received_at"
                ].idxmin()
            ]
            if not received.empty
            else None
        )

        x1, x2, x3 = st.columns(
            3
        )

        with x1:

            st.html(
                f"""
                <div class="panel">
                    <div class="kpi-label">
                        EARLIEST CREATED AVAILABLE
                    </div>

                    <div style="
                        font-weight:850;
                        margin-top:7px;
                    ">
                        {
                            fmt_dt(
                                earliest["created_at"]
                            )
                            if earliest is not None
                            else "—"
                        }
                    </div>

                    <div class="small">
                        Post:
                        {
                            esc(
                                earliest["post_id"]
                            )
                            if earliest is not None
                            else "—"
                        }
                    </div>
                </div>
                """,
            )

        with x2:

            st.html(
                f"""
                <div class="panel">
                    <div class="kpi-label">
                        FIRST RECEIVED / OBSERVED
                    </div>

                    <div style="
                        font-weight:850;
                        margin-top:7px;
                    ">
                        {
                            fmt_dt(
                                first_received["received_at"]
                            )
                            if first_received is not None
                            else "—"
                        }
                    </div>

                    <div class="small">
                        Post:
                        {
                            esc(
                                first_received["post_id"]
                            )
                            if first_received is not None
                            else "—"
                        }
                    </div>
                </div>
                """,
            )

        with x3:

            st.html(
                """
                <div class="panel">
                    <div class="kpi-label">
                        ORIGIN STATUS
                    </div>

                    <div style="
                        font-weight:850;
                        margin-top:7px;
                    ">
                        NOT ESTABLISHED
                    </div>

                    <div class="small">
                        Available API fields do
                        not prove original
                        authorship or origin.
                    </div>
                </div>
                """,
            )

        st.html(
            """
            <div class="section">
                Observable lineage
            </div>
            """,
        )

        items = []

        for _, row in (
            work
            .sort_values(
                [
                    "created_at",
                    "received_at",
                ],
                na_position="last",
            )
            .head(100)
            .iterrows()
        ):

            snippet = re.sub(
                r"\s+",
                " ",
                str(
                    row[
                        "content"
                    ]
                ),
            )[:140]

            items.append(
                f"""
                <div class="timeline-item">

                    <div class="timeline-dot"></div>

                    <div class="timeline-time">
                        {fmt_dt(row["created_at"])}
                    </div>

                    <div class="timeline-title">
                        {esc(row["author_name"])}
                        ·
                        {esc(row["post_source"])}
                    </div>

                    <div class="timeline-meta">
                        {esc(snippet)}
                    </div>

                    <div class="timeline-meta">
                        Received:
                        {fmt_dt(row["received_at"])}
                        ·
                        Engagement snapshot:
                        {int(row["total_engagement"]):,}
                    </div>

                </div>
                """
            )

        st.html(
            '<div class="panel"><div class="timeline">'
            + "".join(items)
            + "</div></div>",
        )

        st.html(
            """
            <div class="section">
                Similarity evidence
            </div>
            """,
        )

        local_pairs, _, method = (
            compute_similarity_artifacts(
                work
            )
        )

        st.caption(
            f"Vector method: {method}. "
            "Links require semantic similarity "
            "plus at least one corroborating "
            "signal."
        )

        if local_pairs.empty:

            st.info(
                "No qualified multi-signal "
                "similarity relationship."
            )

        else:

            st.dataframe(
                local_pairs.head(50),
                width="stretch",
                hide_index=True,
            )


# =============================================================================
# SIMILARITY GROUPS
# =============================================================================

elif page == "Similarity Groups":

    page_header(
        "NARRATIVE MAPPING",
        "Vector Similarity Groups",
        (
            "Group posts by overall meaning "
            "and multiple independent evidence "
            "signals. Shared generic words cannot "
            "create a relationship."
        ),
        "VECTOR + EVIDENCE",
    )

    st.html(
        f"""
        <div class="note">
            <strong>Current method:</strong>
            {esc(similarity_method)}.
            Semantic similarity comes primarily
            from post-body vectors. Lexical,
            phrase, URL, media and exact-text
            signals corroborate the relationship.
            Time proximity is supporting evidence
            only.
        </div>
        """,
    )

    metrics = st.columns(
        4
    )

    metrics[
        0
    ].metric(
        "Similarity edges",
        len(pairs),
    )

    metrics[
        1
    ].metric(
        "Groups",
        len(groups),
    )

    metrics[
        2
    ].metric(
        "Grouped posts",
        (
            int(
                groups[
                    "posts"
                ].sum()
            )
            if not groups.empty
            else 0
        ),
    )

    metrics[
        3
    ].metric(
        "Mean edge score",
        (
            f"{float(pairs['similarity_score'].mean()):.3f}"
            if not pairs.empty
            else "—"
        ),
    )

    if groups.empty:

        st.info(
            "No qualified multi-signal "
            "similarity groups."
        )

    else:

        st.html(
            """
            <div class="section">
                Narrative map
            </div>
            """,
        )

        view = summary_groups.copy()

        view["window"] = (
            view.apply(
                lambda row:
                f"{fmt_dt(row['first_created'])}"
                f" → "
                f"{fmt_dt(row['last_created'])}",
                axis=1,
            )
        )

        view["score"] = (
            view["mean_score"]
            .map(
                lambda value:
                f"{value:.3f}"
            )
        )

        view[
            "engagement_sum"
        ] = (
            view[
                "engagement_sum"
            ]
            .astype(int)
        )

        st.dataframe(
            view[
                [
                    "group_id",
                    "posts",
                    "edges",
                    "platforms",
                    "authors",
                    "score",
                    "engagement_sum",
                    "window",
                ]
            ],
            width="stretch",
            hide_index=True,
            height=330,
        )

        group_options = (
            summary_groups[
                "group_id"
            ]
            .tolist()
        )

        selected_group = st.selectbox(
            "Inspect narrative group",
            group_options,
        )

        group = summary_groups[
            summary_groups[
                "group_id"
            ]
            == selected_group
        ].iloc[0]

        members = (
            str(
                group[
                    "members"
                ]
            )
            .split(",")
        )

        member_df = (
            df[
                df[
                    "post_id"
                ].isin(members)
            ]
            .sort_values(
                "created_at"
            )
        )

        edge_df = (
            pairs[
                pairs[
                    "post_a"
                ].isin(members)
                &
                pairs[
                    "post_b"
                ].isin(members)
            ]
            .sort_values(
                "similarity_score",
                ascending=False,
            )
        )
        st.html(
            f"""
            <div class="section">
                {esc(selected_group)}
                · {len(member_df)} posts
            </div>
            """,
        )

        table = member_df[
            [
                "post_id",
                "created_at",
                "post_source",
                "author_name",
                "total_engagement",
                "content",
            ]
        ].copy()

        table[
            "created_at"
        ] = table[
            "created_at"
        ].map(fmt_dt)

        table[
            "content"
        ] = (
            table[
                "content"
            ]
            .str.replace(
                r"\s+",
                " ",
                regex=True,
            )
            .str.slice(
                0,
                160,
            )
        )

        st.dataframe(
            table,
            width="stretch",
            hide_index=True,
            height=420,
        )
# =============================================================================
# SIMILARITY EDGE KNOWLEDGE GRAPH
# =============================================================================

    def render_similarity_knowledge_graph(
        member_df: pd.DataFrame,
        edge_df: pd.DataFrame,
        height: int = 680,
    ) -> None:
        """
        Render an interactive knowledge graph for qualified similarity edges.

        Nodes = posts
        Edges = qualified similarity relationships

        Important:
        This graph visualizes observable similarity relationships only.
        An edge does NOT imply coordination, maliciousness, falsehood, or intent.
        """

        if member_df.empty or edge_df.empty:
            st.info("No qualified similarity edges are available for this graph.")
            return

        # -------------------------------------------------------------------------
        # Build node metadata
        # -------------------------------------------------------------------------

        node_df = member_df.copy()

        node_df["post_id"] = node_df["post_id"].astype(str)

        node_map = {
            str(row["post_id"]): row
            for _, row in node_df.iterrows()
        }

        # Only retain edges whose endpoints exist in the selected group.
        graph_edges = edge_df[
            edge_df["post_a"].astype(str).isin(node_map)
            & edge_df["post_b"].astype(str).isin(node_map)
        ].copy()

        if graph_edges.empty:
            st.info("No graphable similarity edges were found.")
            return
        
        # ---------------------------------------------------------
        # TRACTION DETECTION
        # ---------------------------------------------------------
        member_df = member_df.copy()

        member_df["created_at"] = pd.to_datetime(
            member_df["created_at"],
            errors="coerce",
            utc=True,
        )

        member_df["received_at"] = pd.to_datetime(
            member_df["received_at"],
            errors="coerce",
            utc=True,
        )

        member_df["total_engagement"] = pd.to_numeric(
            member_df["total_engagement"],
            errors="coerce",
        ).fillna(0)

        # Sort observations chronologically
        history = member_df.sort_values(
            ["post_id", "received_at"]
        ).copy()

        # Engagement change between observations of the same post
        history["engagement_delta"] = (
            history
            .groupby("post_id")["total_engagement"]
            .diff()
        )

        # Posts that actually gained engagement
        traction_nodes = set(
            history.loc[
                history["engagement_delta"] > 0,
                "post_id"
            ].astype(str)
        )
        # -------------------------------------------------------------------------
        # Node degree
        # -------------------------------------------------------------------------

        degree = defaultdict(int)

        for _, edge in graph_edges.iterrows():
            a = str(edge["post_a"])
            b = str(edge["post_b"])

            degree[a] += 1
            degree[b] += 1

        # -------------------------------------------------------------------------
        # Choose a deterministic layout.
        #
        # We use NetworkX when available because it produces a genuine graph
        # layout rather than arbitrary coordinates.
        # -------------------------------------------------------------------------

        try:
            import networkx as nx
        except ImportError:
            st.error(
                "Knowledge graph requires NetworkX. "
                "Install it with: pip install networkx"
            )
            return

        graph = nx.Graph()

        for post_id in node_map:
            graph.add_node(post_id)

        for _, edge in graph_edges.iterrows():
            graph.add_edge(
                str(edge["post_a"]),
                str(edge["post_b"]),
                weight=float(edge["similarity_score"]),
            )

        # Similar posts gravitate toward one another.
        positions = nx.spring_layout(
            graph,
            seed=42,
            weight="weight",
            k=1.8,
            iterations=120,
            scale=1.0,
        )

        # -------------------------------------------------------------------------
        # Edge traces
        # -------------------------------------------------------------------------

        edge_x = []
        edge_y = []

        edge_midpoints = []

        for _, edge in graph_edges.iterrows():

            source = str(edge["post_a"])
            target = str(edge["post_b"])

            x0, y0 = positions[source]
            x1, y1 = positions[target]

            edge_x.extend([x0, x1, None])
            edge_y.extend([y0, y1, None])

            edge_midpoints.append(
                {
                    "x": (x0 + x1) / 2,
                    "y": (y0 + y1) / 2,
                    "score": float(edge["similarity_score"]),
                    "semantic": edge.get("semantic_score"),
                    "lexical": edge.get("lexical_score"),
                    "signals": edge.get("independent_signals", 0),
                    "evidence": edge.get("evidence", ""),
                }
            )

        edge_trace = go.Scatter(
            x=edge_x,
            y=edge_y,
            mode="lines",
            line=dict(
                width=1.2,
                color="rgba(88,216,255,0.25)",
            ),
            hoverinfo="skip",
        )



        # -------------------------------------------------------------------------
        # Edge labels for stronger connections
        # -------------------------------------------------------------------------

        strong_edges = [
            item
            for item in edge_midpoints
            if item["score"] >= 0.80
        ]

        edge_label_trace = go.Scatter(
            x=[
                item["x"]
                for item in strong_edges
            ],
            y=[
                item["y"]
                for item in strong_edges
            ],
            mode="text",
            text=[
                f'{item["score"]:.2f}'
                for item in strong_edges
            ],
            textfont=dict(
                size=9,
                color="rgba(170,220,235,0.72)",
            ),
            hovertext=[
                (
                    f"<b>Similarity edge</b><br>"
                    f"Score: {item['score']:.3f}<br>"
                    f"Semantic: {float(item['semantic']):.3f}<br>"
                    f"Lexical: {float(item['lexical']):.3f}<br>"
                    f"Independent signals: {item['signals']}<br>"
                    f"<br>{esc(str(item['evidence']))}"
                )
                if (
                    item["semantic"] is not None
                    and not pd.isna(item["semantic"])
                )
                else (
                    f"<b>Similarity edge</b><br>"
                    f"Score: {item['score']:.3f}<br>"
                    f"Independent signals: {item['signals']}<br>"
                    f"<br>{esc(str(item['evidence']))}"
                )
                for item in strong_edges
            ],
            hoverinfo="text",
            showlegend=False,
        )

        # -------------------------------------------------------------------------
        # Node styling
        # -------------------------------------------------------------------------

        node_x = []
        node_y = []
        node_size = []
        node_text = []
        node_hover = []

        max_degree = max(degree.values()) if degree else 1

        for post_id, row in node_map.items():

            x, y = positions[post_id]

            d = degree.get(post_id, 0)

            # Larger hubs = larger nodes.
            size = (
                18
                + (d / max_degree) * 30
            )

            node_x.append(x)
            node_y.append(y)
            node_size.append(size)

            author = str(
                row.get("author_name", "Unknown")
            )

            platform = str(
                row.get("post_source", "Unknown")
            )

            engagement = row.get(
                "total_engagement",
                0,
            )

            created = fmt_dt(
                row.get("created_at")
            )

            content = str(
                row.get("content", "")
            ).strip()

            if len(content) > 180:
                content = content[:180] + "…"

            node_text.append(
                f"{author[:24]}"
            )

            node_hover.append(
                "<b>POST</b>"
                f"<br><b>ID:</b> {esc(post_id)}"
                f"<br><b>Author:</b> {esc(author)}"
                f"<br><b>Platform:</b> {esc(platform)}"
                f"<br><b>Created:</b> {esc(created)}"
                f"<br><b>Connections:</b> {d}"
                f"<br><b>Engagement snapshot:</b> "
                f"{int(engagement):,}"
            )

                # -------------------------------------------------------------------------
        # Identify the root node
        #
        # Root = the earliest observed post in the selected similarity graph,
        # based on the source post creation time (created_at).
        #
        # This means the root represents the post that was posted first among
        # the records available to this graph. It does NOT establish that the
        # post was the original source outside the available dataset.
        # -------------------------------------------------------------------------

        created_times = {}

        for post_id, row in node_map.items():
            timestamp = pd.to_datetime(
                row.get("created_at"),
                errors="coerce",
                utc=True,
            )

            if not pd.isna(timestamp):
                created_times[post_id] = timestamp

        if created_times:
            root_node = min(
                created_times,
                key=lambda node: (
                    created_times[node],
                    str(node),
                ),
            )
        else:
            # Deterministic fallback when no valid creation timestamp exists.
            root_node = sorted(node_map.keys())[0]

        # Different colour for root node.
        node_colors = [
            "#ffb84d" if post_id == root_node else "#58d8ff"
            for post_id in node_map.keys()
        ]

        node_line_colors = [
            "#fff0c7" if post_id == root_node else "#d5f7ff"
            for post_id in node_map.keys()
        ]
        root_index = list(node_map.keys()).index(root_node)

        root_halo = go.Scatter(
            x=[node_x[root_index]],
            y=[node_y[root_index]],
            mode="markers",
            marker=dict(
                size=node_size[root_index] + 22,
                color="rgba(255,184,77,0.12)",
                line=dict(
                    width=2,
                    color="rgba(255,184,77,0.35)",
                ),
            ),
            hoverinfo="skip",
            showlegend=False,
        )
        node_trace = go.Scatter(
            x=node_x,
            y=node_y,
            mode="markers+text",
            text=node_text,
            textposition="bottom center",

            textfont=dict(
                size=9,
                color="#a7c5d3",
            ),

            hovertext=node_hover,
            hoverinfo="text",

            marker=dict(
                size=node_size,
                color=node_colors,
                opacity=0.98,

                line=dict(
                    width=2,
                    color=node_line_colors,
                ),
            ),

            showlegend=False,
        )

        # -------------------------------------------------------------------------
        # Plot
        # -------------------------------------------------------------------------

        fig = go.Figure(
            data=[
                edge_trace,
                edge_label_trace,
                node_trace,
            ]
        )

        fig.update_layout(
            height=height,
            margin=dict(
                l=15,
                r=15,
                t=15,
                b=15,
            ),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",

            xaxis=dict(
                visible=False,
                showgrid=False,
                zeroline=False,
            ),

            yaxis=dict(
                visible=False,
                showgrid=False,
                zeroline=False,
            ),

            hoverlabel=dict(
                bgcolor="#07121d",
                bordercolor="#244354",
                font=dict(
                    color="#d8f5ff",
                    size=12,
                ),
            ),

            dragmode="pan",

            showlegend=False,
        )

        st.plotly_chart(
            fig,
            width="stretch",
            config={
                "displaylogo": False,
                "scrollZoom": True,
                "displayModeBar": True,
                "modeBarButtonsToRemove": [
                    "lasso2d",
                    "select2d",
                ],
            },
        )

        # -------------------------------------------------------------------------
        # Graph legend / interpretation strip
        # -------------------------------------------------------------------------

        st.html(
            """
            <div class="note" style="
                margin-top:-8px;
                display:flex;
                gap:18px;
                align-items:center;
                flex-wrap:wrap;
            ">
                <span>
                    <strong>● Root</strong>
                    = earliest observed post<br>
                    <strong>● Node</strong>
                    = post
                </span>

                <span>
                    <strong>━ Edge</strong>
                    = qualified similarity relationship
                </span>

                <span>
                    <strong>Larger node</strong>
                    = more similarity connections
                </span>

                <span>
                    <strong>Edge score</strong>
                    = similarity strength
                </span>
            </div>
            """
        )

        st.caption(
            "Interpretation boundary: this graph shows observable "
            "similarity relationships. Similarity alone does not establish "
            "coordination, malicious intent, truth or falsity."
        ) 


    render_similarity_knowledge_graph(
        member_df=member_df,
        edge_df=edge_df,
        height=680,
    )

    # IMPORTANT: call render_similarity_knowledge_graph(...) from the
    # Similarity Groups page, after member_df and edge_df are defined.

# =============================================================================
# TRACTION & IMPACT
# =============================================================================

elif page == "Traction & Impact":

    page_header(
        "PROPAGATION IMPACT",
        "Traction, Popularity & Public-Safety Impact",
        (
            "Observe narrative propagation, "
            "volume acceleration, platform breadth "
            "and current engagement snapshots."
        ),
        "ANALYST ASSIST",
    )

    st.html(
        """
        <div class="note">
            <strong>Interpretation boundary:</strong>
            propagation volume and source-reported
            engagement are observable. Historical
            engagement growth requires repeated
            observations of the same post with
            different engagement snapshots.
            The impact indicator is group-level
            analyst support, not a person-level
            threat score or automated enforcement
            decision.
        </div>
        """,
    )

    if summary_groups.empty:

        st.info(
            "No similarity groups are "
            "available for impact analysis."
        )

    else:

        selected_group = st.selectbox(
            "Select narrative group",
            summary_groups[
                "group_id"
            ].tolist(),
        )

        group = summary_groups[
            summary_groups[
                "group_id"
            ]
            == selected_group
        ].iloc[0]

        member_df = (
            df[
                df[
                    "post_id"
                ].isin(
                    str(
                        group[
                            "members"
                        ]
                    ).split(",")
                )
            ]
            .sort_values(
                "created_at"
            )
        )

        assessment = impact_assessment(
            member_df,
            summary_groups,
        )

        traction = (
            assessment[
                "traction"
            ]
        )

        cards = st.columns(
            5
        )

        cards[
            0
        ].metric(
            "Impact indicator",
            f"{assessment['score']:.0f}/100",
        )

        cards[
            1
        ].metric(
            "Level",
            assessment[
                "level"
            ],
        )

        cards[
            2
        ].metric(
            "Posts",
            len(
                member_df
            ),
        )

        cards[
            3
        ].metric(
            "Platforms",
            int(
                member_df[
                    "post_source"
                ].nunique()
            ),
        )

        cards[
            4
        ].metric(
            "Engagement snapshot",
            f"{int(member_df['total_engagement'].sum()):,}",
        )

        level_kind = (
            "red"
            if assessment[
                "level"
            ] == "HIGH"
            else
            "amber"
            if assessment[
                "level"
            ] == "ELEVATED"
            else "cyan"
        )

        st.html(
            f"""
            <div class="panel">

                <div style="
                    display:flex;
                    justify-content:space-between;
                    align-items:center;
                ">

                    <div>

                        <div class="kpi-label">
                            PUBLIC-SAFETY IMPACT INDICATOR
                        </div>

                        <div style="
                            font-size:1.65rem;
                            font-weight:900;
                            margin-top:7px;
                        ">
                            {assessment["score"]:.1f}/100
                        </div>

                    </div>

                    {pill(
                        assessment["level"],
                        level_kind,
                    )}

                </div>

                <div style="
                    margin-top:12px;
                    height:8px;
                    border-radius:999px;
                    background:#101d2b;
                    overflow:hidden;
                ">

                    <div style="
                        width:{min(
                            100,
                            assessment["score"]
                        )}%;
                        height:100%;
                        background:
                            linear-gradient(
                                90deg,
                                #58d8ff,
                                #f2c66d,
                                #ff7484
                            );
                        border-radius:999px;
                    ">
                    </div>

                </div>

                <div class="small" style="margin-top:8px">
                    Propagation:
                    {assessment["propagation"]:.1f}
                    · Platform breadth:
                    {assessment["breadth"]:.1f}
                    · Volume acceleration:
                    {assessment["growth"]:.1f}
                    · Engagement snapshot:
                    {assessment["engagement"]:.1f}
                    · Content model indicator:
                    {assessment["content"]:.1f}
                </div>

            </div>
            """,
        )

        left, right = st.columns(
            [1.35, 0.65]
        )

        with left:

            st.html(
                """
                <div class="section">
                    Observed traction timeline
                </div>
                """,
            )

            series = (
                traction[
                    "series"
                ]
            )

            if series.empty:

                st.info(
                    "No usable created_at "
                    "timestamps."
                )

            else:

                fig = go.Figure()

                fig.add_trace(
                    go.Scatter(
                        x=series[
                            "bucket"
                        ],
                        y=series[
                            "posts"
                        ],
                        mode=(
                            "lines+markers"
                        ),
                        name="Posts",
                        line=dict(
                            color="#58d8ff",
                            width=3,
                        ),
                        fill="tozeroy",
                        fillcolor=(
                            "rgba(88,216,255,.09)"
                        ),
                    )
                )

                fig.add_trace(
                    go.Scatter(
                        x=series[
                            "bucket"
                        ],
                        y=series[
                            "rolling_posts"
                        ],
                        mode="lines",
                        name=(
                            "2-bucket rolling posts"
                        ),
                        line=dict(
                            color="#9e9bff",
                            width=2,
                            dash="dot",
                        ),
                    )
                )

                if (
                    traction[
                        "traction_onset"
                    ]
                    is not None
                ):
                    x_val = pd.to_datetime(traction["traction_onset"]).timestamp() * 1000
                    fig.add_vline(
                        x= x_val,
                        line_dash="dash",
                        line_color="#f2c66d",
                        annotation_text=(
                            "Observed acceleration"
                        ),
                    )

                fig.update_layout(
                    template="plotly_dark",
                    height=345,
                    margin=dict(
                        l=0,
                        r=0,
                        t=8,
                        b=0,
                    ),
                    paper_bgcolor=(
                        "rgba(0,0,0,0)"
                    ),
                    plot_bgcolor=(
                        "rgba(0,0,0,0)"
                    ),
                    xaxis_title=None,
                    yaxis_title=(
                        "Posts per 6h bucket"
                    ),
                )

                st.plotly_chart(
                    fig,
                    width="stretch",
                )

        with right:

            st.html(
                """
                <div class="section">
                    Key findings
                </div>
                """,
            )

            findings = [
                (
                    "Earliest available",
                    fmt_dt(
                        member_df[
                            "created_at"
                        ].min()
                    ),
                    "TIME",
                ),
                (
                    "Peak propagation bucket",
                    (
                        fmt_dt(
                            traction[
                                "peak_bucket"
                            ]
                        )
                        if traction[
                            "peak_bucket"
                        ]
                        is not None
                        else "Not established"
                    ),
                    "VOLUME",
                ),
                (
                    "Traction onset",
                    (
                        fmt_dt(
                            traction[
                                "traction_onset"
                            ]
                        )
                        if traction[
                            "traction_onset"
                        ]
                        is not None
                        else "Not established"
                    ),
                    "DERIVED",
                ),
            ]

            for name, desc, value in findings:

                st.html(
                    f"""
                    <div class="signal">

                        <div>

                            <div class="signal-name">
                                {esc(name)}
                            </div>

                            <div class="signal-desc">
                                {esc(desc)}
                            </div>

                        </div>

                        <div class="signal-value">
                            {esc(value)}
                        </div>

                    </div>
                    """,
                )

            indicator = (
                assessment[
                    "content_indicator"
                ]
            )

            if indicator[
                "available"
            ]:

                st.html(
                    f"""
                    <div class="signal">

                        <div>

                            <div class="signal-name">
                                Content model indicator
                            </div>

                            <div class="signal-desc">
                                {esc(
                                    indicator["label"]
                                )}
                                · model confidence
                                {
                                    indicator["confidence"]
                                    :.2f
                                }
                            </div>

                        </div>

                        <div class="signal-value">
                            MODEL
                        </div>

                    </div>
                    """,
                )

            else:

                st.html(
                    """
                    <div class="signal">

                        <div>

                            <div class="signal-name">
                                Content model
                            </div>

                            <div class="signal-desc">
                                Not enabled or
                                unavailable.
                                No content-risk
                                conclusion is asserted.
                            </div>

                        </div>

                        <div class="signal-value">
                            N/A
                        </div>

                    </div>
                    """,
                )

        st.html(
            """
            <div class="note">
                <strong>Human review:</strong>
                impact indicators are intended
                for analyst triage only.
                Patterns get flagged and not
                viewpoints, and lawful advocacy
                and journalism remain distinguishable
                from deceptive or violent activity.
            </div>
            """,
        )


# =============================================================================
# POSTS
# =============================================================================

elif page == "Posts":

    page_header(
        "POST INTELLIGENCE",
        "Search & Inspect Posts",
        (
            "Inspect the live API records with "
            "created/received timing and "
            "source-reported engagement."
        ),
    )

    if df.empty:

        st.info(
            "No live API records."
        )

    else:

        c1, c2, c3, c4 = st.columns(
            [
                1.6,
                1,
                1,
                1,
            ]
        )

        query = c1.text_input(
            "Search",
            placeholder=(
                "text / author / post id / URL"
            ),
        )

        platforms = c2.multiselect(
            "Platform",
            sorted(
                df[
                    "post_source"
                ].unique()
            ),
        )

        media_filter = c3.selectbox(
            "Media",
            [
                "All",
                "Has media",
                "No media",
            ],
        )

        verification = c4.selectbox(
            "Verification",
            [
                "All",
                "Verified",
                "Not verified",
            ],
        )

        view = df.copy()

        if query:

            search_query = normalize_text(
                query
            )

            view = view[
                view[
                    "text_norm"
                ].str.contains(
                    re.escape(
                        search_query
                    ),
                    na=False,
                )
                |
                view[
                    "author_name"
                ]
                .map(
                    normalize_text
                )
                .str.contains(
                    re.escape(
                        search_query
                    ),
                    na=False,
                )
                |
                view[
                    "post_id"
                ].str.contains(
                    re.escape(
                        search_query
                    ),
                    na=False,
                )
                |
                view[
                    "url"
                ].str.contains(
                    re.escape(
                        search_query
                    ),
                    na=False,
                )
            ]

        if platforms:

            view = view[
                view[
                    "post_source"
                ].isin(
                    platforms
                )
            ]

        if (
            media_filter
            == "Has media"
        ):

            view = view[
                view[
                    "media_count"
                ].gt(0)
            ]

        elif (
            media_filter
            == "No media"
        ):

            view = view[
                view[
                    "media_count"
                ].eq(0)
            ]

        if verification == "Verified":

            view = view[
                view[
                    "verified"
                ]
            ]

        elif verification == "Not verified":

            view = view[
                ~view[
                    "verified"
                ]
            ]

        st.caption(
            f"{len(view):,} returned records "
            "match current filters."
        )

        table = view[
            [
                "post_id",
                "author_name",
                "post_source",
                "created_at",
                "received_at",
                "total_engagement",
                "media_count",
                "normalized_lang",
                "content",
            ]
        ].copy()

        table[
            "created_at"
        ] = table[
            "created_at"
        ].map(
            fmt_dt
        )

        table[
            "received_at"
        ] = table[
            "received_at"
        ].map(
            fmt_dt
        )

        table[
            "content"
        ] = (
            table[
                "content"
            ]
            .str.replace(
                r"\s+",
                " ",
                regex=True,
            )
            .str.slice(
                0,
                150,
            )
        )

        st.dataframe(
            table,
            width="stretch",
            hide_index=True,
            height=430,
        )

        if not view.empty:

            selected_post = st.selectbox(
                "Inspect post",
                view[
                    "post_id"
                ].tolist(),
            )

            row = view[
                view[
                    "post_id"
                ]
                == selected_post
            ].iloc[0]

            left, right = st.columns(
                [1.2, 0.8]
            )

            with left:

                st.html(
                    """
                    <div class="section">
                        Content
                    </div>
                    """,
                )

                content_html = esc(
                    row[
                        "content"
                    ]
                ).replace(
                    "\n",
                    "<br>",
                )

                st.html(
                    f"""
                    <div class="panel"
                         style="
                             line-height:1.65;
                             white-space:normal;
                         ">
                        {content_html}
                    </div>
                    """,
                )

            with right:

                st.html(
                    """
                    <div class="section">
                        Evidence record
                    </div>
                    """,
                )

                st.json(
                    {
                        "post_id":
                            row["post_id"],

                        "platform":
                            row["post_source"],

                        "author":
                            row["author_name"],

                        "created_at":
                            fmt_dt(
                                row[
                                    "created_at"
                                ]
                            ),

                        "received_at":
                            fmt_dt(
                                row[
                                    "received_at"
                                ]
                            ),

                        "updated_at":
                            fmt_dt(
                                row[
                                    "updated_at"
                                ]
                            ),

                        "observation_delay_min":
                            (
                                None
                                if pd.isna(
                                    row[
                                        "observation_delay_min"
                                    ]
                                )
                                else round(
                                    float(
                                        row[
                                            "observation_delay_min"
                                        ]
                                    ),
                                    2,
                                )
                            ),

                        "reactions":
                            int(
                                row[
                                    "reactions_count"
                                ]
                            ),

                        "shares":
                            int(
                                row[
                                    "share_count"
                                ]
                            ),

                        "comments":
                            int(
                                row[
                                    "comment_count"
                                ]
                            ),

                        "views":
                            int(
                                row[
                                    "view_count"
                                ]
                            ),

                        "total_engagement":
                            int(
                                row[
                                    "total_engagement"
                                ]
                            ),

                        "followers_count":
                            int(
                                row[
                                    "followers_count"
                                ]
                            ),

                        "verified":
                            bool(
                                row[
                                    "verified"
                                ]
                            ),

                        "normalized_lang":
                            row[
                                "normalized_lang"
                            ],

                        "normalized_hash":
                            (
                                row[
                                    "normalized_content_hash"
                                ]
                                or None
                            ),
                    }
                )


# =============================================================================
# PROPAGATION
# =============================================================================

elif page == "Propagation":

    page_header(
        "PROPAGATION",
        "Propagation & Behavioral Signals",
        (
            "Map repeated content, URLs, media "
            "and timing. Observable similarity "
            "is not itself a declaration of "
            "coordination or intent."
        ),
    )

    if df.empty:

        st.info(
            "No live API records available."
        )

    else:

        st.html(
            """
            <div class="note">
                <strong>Behavioral telemetry:</strong>
                Identifies duplicate content hashes, domain sharing patterns,
                and high-frequency content propagation across platforms.
            </div>
            """,
        )

        col1, col2 = st.columns(2)

        with col1:

            st.html(
                """
                <div class="section">
                    Top Shared Domains
                </div>
                """,
            )

            domain_df = (
                df[df["domain"] != ""]
                .groupby("domain")
                .size()
                .reset_index(name="count")
                .sort_values("count", ascending=False)
                .head(10)
            )

            if not domain_df.empty:

                fig = px.bar(
                    domain_df,
                    x="count",
                    y="domain",
                    orientation="h",
                    template="plotly_dark",
                    color_discrete_sequence=["#58d8ff"],
                )

                fig.update_layout(
                    height=300,
                    margin=dict(l=0, r=0, t=8, b=0),
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    yaxis=dict(autorange="reversed"),
                )

                st.plotly_chart(
                    fig,
                    width="stretch",
                )

            else:

                st.info(
                    "No external domain links detected."
                )

        with col2:

            st.html(
                """
                <div class="section">
                    Exact Duplicate Text Batches
                </div>
                """,
            )

            dup_df = (
                df[df["text_norm"].str.len().gt(10)]
                .groupby("text_norm")
                .agg(
                    count=("post_id", "count"),
                    sample_author=("author_name", "first"),
                    platforms=("post_source", lambda x: ", ".join(sorted(x.unique()))),
                )
                .reset_index()
                .query("count > 1")
                .sort_values("count", ascending=False)
                .head(10)
            )

            if not dup_df.empty:

                dup_df["snippet"] = dup_df["text_norm"].str.slice(0, 80) + "..."

                st.dataframe(
                    dup_df[["count", "sample_author", "platforms", "snippet"]],
                    width="stretch",
                    hide_index=True,
                    height=300,
                )

            else:

                st.info(
                    "No exact duplicate content text blocks detected."
                )


# =============================================================================
# MEDIA INTELLIGENCE
# =============================================================================

elif page == "Media Intelligence":

    page_header(
        "MEDIA INTELLIGENCE",
        "Media Artifact & Visual Telemetry",
        (
            "Analyze image and video URLs, format distributions, "
            "and cross-post media reuse."
        ),
        "VISUAL ASSETS",
    )

    media_df = pd.DataFrame(media_rows)

    if media_df.empty:

        st.info(
            "No media artifacts found in the current API snapshot."
        )

    else:

        m1, m2, m3 = st.columns(3)

        m1.metric("Total Media Files", len(media_df))
        m2.metric("Distinct Media Types", media_df["media_type"].nunique())
        m3.metric("Posts with Media", media_df["post_id"].nunique())

        c1, c2 = st.columns([1, 1])

        with c1:

            st.html(
                """
                <div class="section">
                    Media Types
                </div>
                """,
            )

            type_counts = media_df["media_type"].value_counts().reset_index()
            type_counts.columns = ["media_type", "count"]

            fig = px.pie(
                type_counts,
                names="media_type",
                values="count",
                hole=0.6,
                template="plotly_dark",
            )

            fig.update_layout(
                height=300,
                margin=dict(l=0, r=0, t=0, b=0),
                paper_bgcolor="rgba(0,0,0,0)",
            )

            st.plotly_chart(fig, width="stretch")

        with c2:

            st.html(
                """
                <div class="section">
                    Reused Media URLs
                </div>
                """,
            )

            reused = (
                media_df.groupby("url")
                .agg(
                    occurrences=("post_id", "count"),
                    platforms=("platform", lambda x: ", ".join(sorted(x.unique()))),
                )
                .reset_index()
                .query("occurrences > 1")
                .sort_values("occurrences", ascending=False)
            )

            if not reused.empty:

                st.dataframe(
                    reused,
                    width="stretch",
                    hide_index=True,
                    height=300,
                )

            else:

                st.info(
                    "No cross-post media URL reuse detected in this batch."
                )

        st.html(
            """
            <div class="section">
                Media Index
            </div>
            """,
        )

        st.dataframe(
            media_df[
                [
                    "media_id",
                    "post_id",
                    "author_name",
                    "platform",
                    "media_type",
                    "url",
                ]
            ],
            width="stretch",
            hide_index=True,
            height=350,
        )


# =============================================================================
# TRENDS
# =============================================================================

elif page == "Trends":

    page_header(
        "VOLUME & TRENDS",
        "Platform Volume & Author Activity Trends",
        "Track volume dynamics, top active authors, and language distribution over time.",
        "ACTIVITY DYNAMICS",
    )

    if df.empty:

        st.info("No live API data available.")

    else:

        st.html(
            """
            <div class="section">
                   Top Active Authors
            </div>
            """,
        )

        authors = (
            df.groupby(["author_name", "post_source"])
            .agg(
                posts=("post_id", "count"),
                total_engagement=("total_engagement", "sum"),
            )
            .reset_index()
            .sort_values("posts", ascending=False)
            .head(10)
        )

        st.dataframe(
            authors,
            width="stretch",
            hide_index=True,
            height=320,
        )

        


# =============================================================================
# REVIEW QUEUE
# =============================================================================

elif page == "Review Queue":

    page_header(
        "ANALYST REVIEW",
        "Analyst Review & Decision Log",
        "Submit human triage reviews and maintain audit compliance.",
        "GOVERNANCE",
    )

    st.html(
        """
        <div class="section">
            Submit Triage Decision
        </div>
        """,
    )

    with st.form("review_form", clear_on_submit=True):

        col1, col2 = st.columns(2)

        object_type = col1.selectbox(
            "Target Type",
            ["Group", "Post", "Author", "Media"],
        )

        object_id = col2.text_input(
            "Target ID",
            placeholder="e.g. SIM-001 or Post ID",
        )

        decision = col1.selectbox(
            "Decision",
            [
                "Flagged for Escalation",
                "Cleared / Low Risk",
                "Needs Further Monitoring",
                "False Positive",
            ],
        )

        reviewer = col2.text_input(
            "Reviewer Name",
            value="Analyst",
        )

        rationale = st.text_area(
            "Rationale & Evidence Notes",
            placeholder="Provide context for audit record...",
        )

        submitted = st.form_submit_button(
            "Record Decision",
            type="primary",
        )

        if submitted:

            if not object_id.strip() or not rationale.strip():

                st.error("Target ID and Rationale are required.")

            else:

                record_review(
                    object_type,
                    object_id,
                    decision,
                    rationale,
                    reviewer,
                )

                st.success(
                    f"Review decision for {object_id} recorded successfully."
                )

    st.html(
        """
        <div class="section">
            Historical Review Decisions
        </div>
        """,
    )

    reviews = read_reviews()

    if reviews.empty:

        st.info("No reviews recorded yet in local database.")

    else:

        st.dataframe(
            reviews,
            width="stretch",
            hide_index=True,
            height=350,
        )
