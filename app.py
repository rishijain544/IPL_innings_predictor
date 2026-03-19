"""
IPL 1st Innings Score Predictor — Stadium Edition
===================================================
Full cricket-stadium UI overhaul with all ML logic unchanged.
"""

import random
import numpy as np
import streamlit as st
from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor,
    ExtraTreesRegressor,
)
from sklearn.preprocessing import LabelEncoder
from scipy.optimize import nnls

# ─────────────────────────────────────────────────────────────────────────────
#  Page config
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="IPL Score Predictor",
    page_icon="🏏",
    layout="wide",
)

# ─────────────────────────────────────────────────────────────────────────────
#  TEAM COLORS & METADATA
# ─────────────────────────────────────────────────────────────────────────────
IPL_TEAMS = [
    "Mumbai Indians", "Chennai Super Kings", "Royal Challengers Bengaluru",
    "Kolkata Knight Riders", "Sunrisers Hyderabad", "Delhi Capitals",
    "Rajasthan Royals", "Punjab Kings", "Lucknow Super Giants", "Gujarat Titans",
]

TEAM_META = {
    "Mumbai Indians":              {"primary":"#004BA0","secondary":"#D1AB3E","abbr":"MI",  "emoji":"🔵"},
    "Chennai Super Kings":         {"primary":"#F9CD05","secondary":"#00224E","abbr":"CSK", "emoji":"🟡"},
    "Royal Challengers Bengaluru": {"primary":"#EC1C24","secondary":"#000000","abbr":"RCB", "emoji":"🔴"},
    "Kolkata Knight Riders":       {"primary":"#3A225D","secondary":"#B3A123","abbr":"KKR", "emoji":"🟣"},
    "Sunrisers Hyderabad":         {"primary":"#FF822A","secondary":"#1B1F24","abbr":"SRH", "emoji":"🟠"},
    "Delhi Capitals":              {"primary":"#0078BC","secondary":"#EF1B23","abbr":"DC",  "emoji":"🔵"},
    "Rajasthan Royals":            {"primary":"#EA1A85","secondary":"#254AA5","abbr":"RR",  "emoji":"🩷"},
    "Punjab Kings":                {"primary":"#ED1B24","secondary":"#A7A9AC","abbr":"PBKS","emoji":"🔴"},
    "Lucknow Super Giants":        {"primary":"#A72056","secondary":"#FFCC00","abbr":"LSG", "emoji":"🩷"},
    "Gujarat Titans":              {"primary":"#1C4494","secondary":"#B5B5B5","abbr":"GT",  "emoji":"🔵"},
}

TEAM_STATS = {
    "Mumbai Indians":              {"avg":168,"pp":7.80,"mid":7.55,"dth":10.20,"wkts":6.4,"bowl_avg":163},
    "Chennai Super Kings":         {"avg":165,"pp":7.50,"mid":7.40,"dth": 9.80,"wkts":6.6,"bowl_avg":161},
    "Royal Challengers Bengaluru": {"avg":170,"pp":8.10,"mid":7.90,"dth":10.50,"wkts":7.0,"bowl_avg":168},
    "Kolkata Knight Riders":       {"avg":163,"pp":7.40,"mid":7.30,"dth": 9.70,"wkts":6.8,"bowl_avg":160},
    "Sunrisers Hyderabad":         {"avg":161,"pp":7.20,"mid":7.10,"dth": 9.55,"wkts":6.5,"bowl_avg":158},
    "Delhi Capitals":              {"avg":162,"pp":7.30,"mid":7.25,"dth": 9.80,"wkts":6.7,"bowl_avg":161},
    "Rajasthan Royals":            {"avg":164,"pp":7.60,"mid":7.50,"dth": 9.90,"wkts":6.5,"bowl_avg":162},
    "Punjab Kings":                {"avg":167,"pp":7.90,"mid":7.70,"dth":10.10,"wkts":7.1,"bowl_avg":166},
    "Lucknow Super Giants":        {"avg":160,"pp":7.10,"mid":7.20,"dth": 9.50,"wkts":6.3,"bowl_avg":159},
    "Gujarat Titans":              {"avg":161,"pp":7.20,"mid":7.30,"dth": 9.60,"wkts":6.4,"bowl_avg":157},
}

FEATURE_NAMES = [
    "Score × Innings%","Balls Remaining","Current Score",
    "CRR × Wkts Left","Wickets Fallen","Current Run Rate",
    "Innings Progress","Wkts Remaining","Balls Bowled",
    "Wkt-Fall Velocity","Accel (RR delta)","Bat Team Avg",
    "Bowl Team Avg","Phase PP RR","Phase Mid RR",
    "Phase Dth RR","Last-3 Over RR","Expected RR",
    "RR vs Expected","Wkts × Progress","CRR²",
    "Balls² nonlinear","Is Powerplay","Is Middle",
    "Is Death","Bat Team Enc.","Bowl Team Enc.",
    "Runs per Wicket","Pressure Index","Accel Index",
    "Scoring Momentum","Wkt Suppress",
]

# ─────────────────────────────────────────────────────────────────────────────
#  STADIUM CSS
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Black+Han+Sans&family=Barlow+Condensed:wght@400;600;700;800&family=Share+Tech+Mono&display=swap');

/* ══════════════════════════════════════════
   GLOBAL RESET & BASE
══════════════════════════════════════════ */
html, body, [class*="css"], .stApp {
    font-family: 'Barlow Condensed', sans-serif !important;
    background-color: #04080f !important;
    color: #c8d8e8;
}
.stApp { background-color: #04080f !important; }

/* Hide streamlit chrome */
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding-top: 0 !important; max-width: 1100px !important; }

/* ══════════════════════════════════════════
   ANIMATED STADIUM BACKGROUND
══════════════════════════════════════════ */
.stadium-bg {
    position: relative;
    width: 100%;
    overflow: hidden;
    background:
        radial-gradient(ellipse 80% 40% at 50% 100%, #0a2a0a 0%, transparent 70%),
        radial-gradient(ellipse 120% 60% at 50% 110%, #051505 0%, transparent 60%),
        linear-gradient(180deg, #04080f 0%, #060d1a 40%, #04080f 100%);
    padding: 0 0 20px;
}

/* Stadium floodlights effect */
.stadium-bg::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0; height: 300px;
    background:
        radial-gradient(ellipse 30% 60% at 10% 0%, rgba(255,220,100,0.06) 0%, transparent 70%),
        radial-gradient(ellipse 30% 60% at 90% 0%, rgba(255,220,100,0.06) 0%, transparent 70%),
        radial-gradient(ellipse 20% 40% at 50% 0%, rgba(200,230,255,0.04) 0%, transparent 60%);
    pointer-events: none;
    z-index: 0;
}

/* Animated pitch strip at bottom of hero */
.pitch-strip {
    width: 180px;
    height: 10px;
    margin: 8px auto 0;
    background: linear-gradient(90deg,
        transparent 0%,
        #c8a86444 20%,
        #d4b97088 40%,
        #d4b970cc 50%,
        #d4b97088 60%,
        #c8a86444 80%,
        transparent 100%);
    border-radius: 3px;
    position: relative;
    overflow: hidden;
}
.pitch-strip::after {
    content: '';
    position: absolute;
    top: 0; left: -100%;
    width: 60%;
    height: 100%;
    background: linear-gradient(90deg, transparent, rgba(255,255,255,0.4), transparent);
    animation: pitchShimmer 3s infinite ease-in-out;
}
@keyframes pitchShimmer {
    0%   { left: -60%; }
    100% { left: 160%; }
}

/* ══════════════════════════════════════════
   HERO / MASTHEAD
══════════════════════════════════════════ */
.hero-wrap {
    position: relative;
    text-align: center;
    padding: 36px 20px 28px;
    z-index: 1;
}
.hero-eyebrow {
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.7rem;
    letter-spacing: 5px;
    color: #e8a020;
    text-transform: uppercase;
    margin-bottom: 10px;
    opacity: 0.9;
}
.hero-title {
    font-family: 'Black Han Sans', sans-serif;
    font-size: clamp(2.4rem, 6vw, 4.2rem);
    line-height: 0.95;
    color: #ffffff;
    letter-spacing: -1px;
    text-transform: uppercase;
    margin: 0;
}
.hero-title .ipl { color: #e8a020; }
.hero-title .score { color: #00e5ff; }
.hero-subtitle {
    font-size: 1rem;
    color: #607080;
    letter-spacing: 2px;
    text-transform: uppercase;
    margin-top: 8px;
    font-weight: 600;
}
.hero-badge-row {
    display: flex;
    justify-content: center;
    gap: 8px;
    margin-top: 14px;
    flex-wrap: wrap;
}
.hero-badge {
    background: rgba(0,229,255,0.07);
    border: 1px solid rgba(0,229,255,0.2);
    border-radius: 4px;
    padding: 3px 10px;
    font-size: 0.6rem;
    letter-spacing: 2px;
    color: #00e5ff;
    font-family: 'Share Tech Mono', monospace;
    text-transform: uppercase;
}

/* ══════════════════════════════════════════
   SECTION DIVIDERS
══════════════════════════════════════════ */
.sec-head {
    display: flex;
    align-items: center;
    gap: 10px;
    margin: 24px 0 14px;
}
.sec-head .line {
    flex: 1;
    height: 1px;
    background: linear-gradient(90deg, #e8a02033, transparent);
}
.sec-head .line.right {
    background: linear-gradient(90deg, transparent, #e8a02033);
}
.sec-head .label {
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.65rem;
    letter-spacing: 4px;
    color: #e8a020;
    text-transform: uppercase;
    white-space: nowrap;
}

/* ══════════════════════════════════════════
   TEAM SELECTOR CARDS
══════════════════════════════════════════ */
.team-selector-wrap {
    background: rgba(255,255,255,0.02);
    border: 1px solid rgba(255,255,255,0.06);
    border-radius: 12px;
    padding: 16px 18px;
}
.team-label {
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.6rem;
    letter-spacing: 3px;
    text-transform: uppercase;
    margin-bottom: 6px;
}
.team-label.bat { color: #44dd88; }
.team-label.bowl { color: #ff5566; }

/* Streamlit selectbox override */
div[data-baseweb="select"] > div {
    background: rgba(10,20,35,0.9) !important;
    border: 1px solid rgba(255,255,255,0.1) !important;
    border-radius: 8px !important;
    font-family: 'Barlow Condensed', sans-serif !important;
    font-size: 1rem !important;
    font-weight: 600 !important;
    color: #dde6f5 !important;
}
div[data-baseweb="select"] > div:focus-within {
    border-color: #e8a020 !important;
    box-shadow: 0 0 0 2px rgba(232,160,32,0.15) !important;
}

/* ══════════════════════════════════════════
   MATCH SITUATION INPUTS  — scoreboard style
══════════════════════════════════════════ */
.scoreboard {
    background:
        linear-gradient(135deg, #0a1520 0%, #060e18 100%);
    border: 1px solid #1a3050;
    border-radius: 14px;
    padding: 20px 22px;
    position: relative;
    overflow: hidden;
}
.scoreboard::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0; height: 2px;
    background: linear-gradient(90deg, transparent, #e8a020, transparent);
}
.scoreboard::after {
    content: 'LIVE';
    position: absolute;
    top: 12px; right: 16px;
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.55rem;
    letter-spacing: 3px;
    color: #ff3344;
    animation: livePulse 1.5s infinite;
}
@keyframes livePulse {
    0%, 100% { opacity: 1; }
    50%       { opacity: 0.3; }
}

/* Number input override */
div[data-testid="stNumberInput"] input {
    background: rgba(0,0,0,0.4) !important;
    border: 1px solid #1a3050 !important;
    border-radius: 8px !important;
    font-family: 'Share Tech Mono', monospace !important;
    font-size: 1.8rem !important;
    font-weight: 700 !important;
    color: #ffffff !important;
    text-align: center !important;
    letter-spacing: 2px;
}
div[data-testid="stNumberInput"] input:focus {
    border-color: #e8a020 !important;
    box-shadow: 0 0 0 3px rgba(232,160,32,0.1) !important;
}
div[data-testid="stNumberInput"] label {
    font-family: 'Share Tech Mono', monospace !important;
    font-size: 0.62rem !important;
    letter-spacing: 3px !important;
    color: #607080 !important;
    text-transform: uppercase !important;
}
div[data-testid="stNumberInput"] button {
    background: rgba(232,160,32,0.1) !important;
    border: 1px solid rgba(232,160,32,0.2) !important;
    color: #e8a020 !important;
    border-radius: 6px !important;
}
div[data-testid="stNumberInput"] button:hover {
    background: rgba(232,160,32,0.2) !important;
}

/* ══════════════════════════════════════════
   WICKET DOTS
══════════════════════════════════════════ */
.wicket-track {
    display: flex;
    gap: 6px;
    align-items: center;
    justify-content: center;
    padding: 8px 0 4px;
}
.wicket-dot {
    width: 16px; height: 16px;
    border-radius: 50%;
    border: 2px solid #1a3050;
    background: #0a1520;
    transition: all 0.3s ease;
    position: relative;
}
.wicket-dot.fallen {
    background: #cc2233;
    border-color: #ff4455;
    box-shadow: 0 0 8px rgba(255,68,85,0.5);
}
.wicket-dot.remaining {
    background: #1a4020;
    border-color: #2a6030;
}
.wicket-label {
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.6rem;
    letter-spacing: 2px;
    color: #405060;
    text-align: center;
    margin-top: 4px;
}

/* ══════════════════════════════════════════
   OVER PROGRESS BAR
══════════════════════════════════════════ */
.over-track-wrap { margin: 10px 0 6px; }
.over-track-label {
    display: flex;
    justify-content: space-between;
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.58rem;
    letter-spacing: 2px;
    color: #405060;
    margin-bottom: 4px;
}
.over-track {
    height: 6px;
    background: #0a1520;
    border-radius: 3px;
    border: 1px solid #1a3050;
    overflow: hidden;
    position: relative;
}
.over-pp   { height: 100%; float: left; background: linear-gradient(90deg, #1a8040, #22cc60); }
.over-mid  { height: 100%; float: left; background: linear-gradient(90deg, #cc8800, #ffaa00); }
.over-dth  { height: 100%; float: left; background: linear-gradient(90deg, #cc2200, #ff4400); }

/* ══════════════════════════════════════════
   PREDICT BUTTON
══════════════════════════════════════════ */
.stButton > button {
    font-family: 'Black Han Sans', sans-serif !important;
    font-size: 1.25rem !important;
    letter-spacing: 4px !important;
    text-transform: uppercase !important;
    background: linear-gradient(135deg, #cc7700 0%, #e8a020 50%, #cc7700 100%) !important;
    color: #000 !important;
    border: none !important;
    border-radius: 10px !important;
    padding: 16px 28px !important;
    width: 100% !important;
    cursor: pointer !important;
    position: relative !important;
    overflow: hidden !important;
    transition: all 0.2s ease !important;
    box-shadow: 0 4px 24px rgba(232,160,32,0.3) !important;
}
.stButton > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 32px rgba(232,160,32,0.5) !important;
    background: linear-gradient(135deg, #dd8800 0%, #ffbb30 50%, #dd8800 100%) !important;
}
.stButton > button:active {
    transform: translateY(0) !important;
}

/* ══════════════════════════════════════════
   VS MATCHUP BANNER
══════════════════════════════════════════ */
.matchup-banner {
    display: flex;
    align-items: center;
    justify-content: center;
    gap: 0;
    margin: 20px 0 16px;
    position: relative;
}
.team-pill {
    display: flex;
    align-items: center;
    gap: 10px;
    padding: 10px 20px;
    border-radius: 50px;
    font-family: 'Barlow Condensed', sans-serif;
    font-size: 1rem;
    font-weight: 700;
    letter-spacing: 1px;
    text-transform: uppercase;
    position: relative;
    flex: 1;
    justify-content: center;
    max-width: 280px;
}
.team-pill.bat-pill {
    background: rgba(68,221,136,0.08);
    border: 1px solid rgba(68,221,136,0.3);
    color: #44dd88;
}
.team-pill.bowl-pill {
    background: rgba(255,85,102,0.08);
    border: 1px solid rgba(255,85,102,0.3);
    color: #ff7788;
}
.team-abbr {
    font-family: 'Black Han Sans', sans-serif;
    font-size: 1.4rem;
    opacity: 0.4;
}
.vs-diamond {
    width: 36px; height: 36px;
    background: #0a1520;
    border: 1px solid #1a3050;
    transform: rotate(45deg);
    display: flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
    margin: 0 8px;
    position: relative;
    z-index: 1;
}
.vs-diamond span {
    transform: rotate(-45deg);
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.65rem;
    color: #607080;
    letter-spacing: 1px;
}

/* ══════════════════════════════════════════
   PREDICTED SCORE — MAIN DISPLAY
══════════════════════════════════════════ */
.pred-card {
    position: relative;
    border-radius: 16px;
    padding: 32px 24px 26px;
    text-align: center;
    overflow: hidden;
    margin: 10px 0 20px;
}
.pred-card.live {
    background: linear-gradient(135deg, #08182e 0%, #041018 60%, #08182e 100%);
    border: 1px solid rgba(0,229,255,0.25);
    box-shadow:
        0 0 40px rgba(0,229,255,0.06),
        inset 0 1px 0 rgba(0,229,255,0.1);
}
.pred-card.over {
    background: linear-gradient(135deg, #1a0e04 0%, #0f0802 60%, #1a0e04 100%);
    border: 1px solid rgba(255,136,0,0.3);
    box-shadow: 0 0 40px rgba(255,136,0,0.08);
}
/* Corner decorations */
.pred-card::before, .pred-card::after {
    content: '';
    position: absolute;
    width: 20px; height: 20px;
}
.pred-card.live::before {
    top: 8px; left: 8px;
    border-top: 2px solid rgba(0,229,255,0.4);
    border-left: 2px solid rgba(0,229,255,0.4);
}
.pred-card.live::after {
    bottom: 8px; right: 8px;
    border-bottom: 2px solid rgba(0,229,255,0.4);
    border-right: 2px solid rgba(0,229,255,0.4);
}
.pred-card.over::before {
    top: 8px; left: 8px;
    border-top: 2px solid rgba(255,136,0,0.4);
    border-left: 2px solid rgba(255,136,0,0.4);
}
.pred-card.over::after {
    bottom: 8px; right: 8px;
    border-bottom: 2px solid rgba(255,136,0,0.4);
    border-right: 2px solid rgba(255,136,0,0.4);
}
.pred-eyebrow {
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.62rem;
    letter-spacing: 4px;
    text-transform: uppercase;
    margin-bottom: 6px;
}
.pred-card.live .pred-eyebrow { color: #607080; }
.pred-card.over .pred-eyebrow { color: #806040; }

.pred-score {
    font-family: 'Black Han Sans', sans-serif;
    font-size: clamp(4rem, 10vw, 7rem);
    line-height: 1;
    margin: 0;
    letter-spacing: -2px;
}
.pred-card.live .pred-score { color: #00e5ff; text-shadow: 0 0 40px rgba(0,229,255,0.4); }
.pred-card.over .pred-score { color: #ff8800; text-shadow: 0 0 40px rgba(255,136,0,0.35); }

.pred-range {
    font-family: 'Barlow Condensed', sans-serif;
    font-size: 1.05rem;
    font-weight: 700;
    letter-spacing: 1px;
    margin-top: 8px;
}
.pred-card.live .pred-range { color: #e8a020; }
.pred-card.over .pred-range { color: #cc6600; }

/* Scanning line animation */
.scan-line {
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 2px;
    background: linear-gradient(90deg, transparent 0%, #00e5ff 50%, transparent 100%);
    animation: scan 3s linear infinite;
    opacity: 0.3;
}
@keyframes scan {
    0%   { top: 0; }
    100% { top: 100%; }
}

/* ══════════════════════════════════════════
   STAT GRID
══════════════════════════════════════════ */
.stat-grid {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 8px;
    margin: 12px 0;
}
.stat-tile {
    background: rgba(255,255,255,0.02);
    border: 1px solid rgba(255,255,255,0.05);
    border-radius: 10px;
    padding: 12px 8px;
    text-align: center;
    position: relative;
    overflow: hidden;
    transition: border-color 0.2s;
}
.stat-tile:hover { border-color: rgba(232,160,32,0.2); }
.stat-tile::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0; height: 1px;
    background: linear-gradient(90deg, transparent, rgba(232,160,32,0.3), transparent);
}
.stat-val {
    font-family: 'Black Han Sans', sans-serif;
    font-size: 1.6rem;
    color: #e8a020;
    line-height: 1;
    letter-spacing: -1px;
}
.stat-lbl {
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.55rem;
    letter-spacing: 2px;
    color: #405060;
    text-transform: uppercase;
    margin-top: 4px;
}
.stat-tile.highlight .stat-val { color: #00e5ff; }
.stat-tile.danger   .stat-val { color: #ff5566; }
.stat-tile.good     .stat-val { color: #44dd88; }

/* ══════════════════════════════════════════
   MODEL BREAKDOWN
══════════════════════════════════════════ */
.model-grid {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 8px;
    margin: 10px 0;
}
.model-tile {
    background: rgba(4,8,15,0.8);
    border: 1px solid rgba(255,255,255,0.05);
    border-radius: 10px;
    padding: 12px 10px;
    text-align: center;
    transition: all 0.2s;
}
.model-tile:hover {
    border-color: rgba(0,229,255,0.2);
    transform: translateY(-1px);
}
.model-tile.final-tile {
    border-color: rgba(0,229,255,0.3);
    background: rgba(0,229,255,0.04);
}
.model-icon { font-size: 1.1rem; margin-bottom: 2px; }
.model-name {
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.55rem;
    letter-spacing: 2px;
    color: #405060;
    text-transform: uppercase;
    margin-bottom: 4px;
}
.model-val {
    font-family: 'Black Han Sans', sans-serif;
    font-size: 1.5rem;
    color: #7799cc;
    letter-spacing: -1px;
}
.model-tile.final-tile .model-val { color: #00e5ff; }
.model-weight {
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.5rem;
    color: #304050;
    margin-top: 2px;
    letter-spacing: 1px;
}

/* ══════════════════════════════════════════
   BLEND BAR
══════════════════════════════════════════ */
.blend-wrap { margin: 14px 0 8px; }
.blend-label-row {
    display: flex;
    justify-content: space-between;
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.58rem;
    letter-spacing: 2px;
    color: #405060;
    margin-bottom: 5px;
}
.blend-bar {
    height: 12px;
    border-radius: 6px;
    overflow: hidden;
    background: #050d18;
    border: 1px solid #1a3050;
    display: flex;
}
.blend-seg-ml  { background: linear-gradient(90deg, #0044aa, #0088ee); transition: width 0.5s; }
.blend-seg-phy { background: linear-gradient(90deg, #aa4400, #ee8800); transition: width 0.5s; }

/* ══════════════════════════════════════════
   CONFIDENCE METER
══════════════════════════════════════════ */
.conf-wrap { margin: 14px 0; }
.conf-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 6px;
}
.conf-label {
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.6rem;
    letter-spacing: 3px;
    color: #405060;
    text-transform: uppercase;
}
.conf-pct {
    font-family: 'Black Han Sans', sans-serif;
    font-size: 1.1rem;
    color: #e8a020;
}
.conf-track {
    height: 8px;
    background: #050d18;
    border: 1px solid #1a3050;
    border-radius: 4px;
    overflow: hidden;
}
.conf-fill {
    height: 100%;
    border-radius: 4px;
    transition: width 0.6s ease;
}

/* ══════════════════════════════════════════
   FEATURE IMPORTANCE
══════════════════════════════════════════ */
.feat-row {
    display: flex;
    align-items: center;
    gap: 10px;
    margin: 5px 0;
}
.feat-name {
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.58rem;
    letter-spacing: 1px;
    color: #607080;
    width: 160px;
    flex-shrink: 0;
    text-transform: uppercase;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
}
.feat-bar-bg {
    flex: 1;
    height: 6px;
    background: #0a1520;
    border-radius: 3px;
    overflow: hidden;
    border: 1px solid #1a3050;
}
.feat-bar-fill {
    height: 100%;
    border-radius: 3px;
    background: linear-gradient(90deg, #e8a020, #ffcc44);
}
.feat-pct {
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.58rem;
    color: #e8a020;
    width: 32px;
    text-align: right;
    flex-shrink: 0;
}

/* ══════════════════════════════════════════
   INSIGHT CHIPS
══════════════════════════════════════════ */
.chips-row { display: flex; flex-wrap: wrap; gap: 6px; margin: 10px 0; }
.i-chip {
    background: rgba(255,255,255,0.03);
    border: 1px solid rgba(255,255,255,0.07);
    border-radius: 6px;
    padding: 5px 12px;
    font-family: 'Barlow Condensed', sans-serif;
    font-size: 0.82rem;
    font-weight: 600;
    color: #8899bb;
    letter-spacing: 0.5px;
}

/* ══════════════════════════════════════════
   ALERT BANNERS
══════════════════════════════════════════ */
.alert {
    border-radius: 10px;
    padding: 12px 16px;
    font-family: 'Barlow Condensed', sans-serif;
    font-size: 0.95rem;
    font-weight: 600;
    letter-spacing: 0.3px;
    margin: 12px 0;
    border-left: 3px solid;
    display: flex;
    align-items: center;
    gap: 8px;
}
.alert.info  { background: rgba(0,200,100,0.05); border-color: #22aa55; color: #66cc88; }
.alert.warn  { background: rgba(255,160,0,0.05);  border-color: #cc8800; color: #ffaa33; }
.alert.error { background: rgba(220,50,50,0.07);  border-color: #aa2222; color: #ff6677; }
.alert.fire  { background: rgba(255,100,0,0.06);  border-color: #dd5500; color: #ff8833; }

/* ══════════════════════════════════════════
   FOOTER
══════════════════════════════════════════ */
.stadium-footer {
    text-align: center;
    padding: 24px 0 16px;
    border-top: 1px solid rgba(255,255,255,0.04);
    margin-top: 32px;
}
.stadium-footer p {
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.58rem;
    letter-spacing: 3px;
    color: #203040;
    text-transform: uppercase;
    margin: 0;
}

/* ══════════════════════════════════════════
   LAYOUT COLUMNS
══════════════════════════════════════════ */
div[data-testid="column"] { padding: 0 6px !important; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
#  ML ENGINE (unchanged)
# ─────────────────────────────────────────────────────────────────────────────
def _make_features(bat_team, bowl_team, score, balls_bowled, wickets,
                   over, last3_rr, le_bat, le_bowl):
    b  = TEAM_STATS[bat_team];  bw = TEAM_STATS[bowl_team]
    bf = bw["bowl_avg"] / 163.0
    balls_remaining = max(0, 120 - balls_bowled)
    wkts_remaining  = 10 - wickets
    innings_prog    = balls_bowled / 120.0
    crr             = (score / balls_bowled * 6) if balls_bowled > 0 else 0.0
    if over <= 6:    exp_rr = b["pp"]  / bf
    elif over <= 15: exp_rr = b["mid"] / bf
    else:            exp_rr = b["dth"] / bf
    accel        = last3_rr - crr
    wkt_velocity = wickets / max(1, over)
    rr_vs_exp    = crr - exp_rr
    pressure     = (wickets * 10 + balls_bowled) / 120.0
    runs_per_wkt = score / max(1, wickets)
    wkt_suppress = wkts_remaining / 10.0
    momentum     = crr * wkt_suppress
    accel_index  = accel * (1.0 - innings_prog)
    return [
        score * innings_prog, float(balls_remaining), float(score),
        crr * wkts_remaining, float(wickets), crr,
        innings_prog, float(wkts_remaining), float(balls_bowled),
        wkt_velocity, accel, float(b["avg"]), float(bw["bowl_avg"]),
        float(b["pp"]), float(b["mid"]), float(b["dth"]),
        last3_rr, exp_rr, rr_vs_exp,
        float(wickets) * innings_prog, crr * crr, float(balls_remaining ** 2),
        float(over <= 6), float(6 < over <= 15), float(over > 15),
        float(le_bat.transform([bat_team])[0]),
        float(le_bowl.transform([bowl_team])[0]),
        runs_per_wkt, pressure, accel_index, momentum, wkt_suppress,
    ]


def _physics_projection(bat_team, bowl_team, score, balls_bowled, wickets_fallen, crr):
    b  = TEAM_STATS[bat_team];  bw = TEAM_STATS[bowl_team]
    bf = bw["bowl_avg"] / 163.0
    balls_remaining = max(0, 120 - balls_bowled)
    wkts_remaining  = 10 - wickets_fallen
    if balls_remaining == 0 or wkts_remaining == 0:
        return float(score)
    wkt_factor = wkts_remaining / 10.0
    projected_additional = 0.0
    balls_left = balls_remaining
    for phase_start, phase_end, phase_rr_key in [(0,36,"pp"),(36,90,"mid"),(90,120,"dth")]:
        ba_in_phase   = max(0, min(balls_bowled, phase_end) - phase_start)
        br_in_phase   = max(0, (phase_end - phase_start) - ba_in_phase)
        br_in_phase   = min(br_in_phase, balls_left)
        if br_in_phase <= 0: continue
        phase_exp_rr   = b[phase_rr_key] / bf
        innings_prog   = balls_bowled / 120.0
        mw = max(0.3, 1.0 - innings_prog * 0.8)
        blended_rr = (crr * mw + phase_exp_rr * (1-mw)) * wkt_factor
        blended_rr = max(4.0 * wkt_factor, blended_rr)
        projected_additional += (blended_rr / 6.0) * br_in_phase
        balls_left -= br_in_phase
    return score + projected_additional


def _simulate_innings(bat_team, bowl_team, rng, le_bat, le_bowl):
    b  = TEAM_STATS[bat_team];  bw = TEAM_STATS[bowl_team]
    bf = bw["bowl_avg"] / 163.0
    pp_rr  = max(4.0, min(rng.gauss(b["pp"],  1.5) / bf, 22.0))
    mid_rr = max(3.5, min(rng.gauss(b["mid"], 1.2) / bf, 18.0))
    dth_rr = max(4.5, min(rng.gauss(b["dth"], 1.8) / bf, 24.0))
    if rng.random() < 0.05: pp_rr = rng.uniform(14.0, 22.0)
    total_wkts = max(2, min(10, int(rng.gauss(b["wkts"], 1.5))))
    pp_wkts  = rng.randint(0, min(3, total_wkts))
    mid_wkts = rng.randint(0, min(4, total_wkts - pp_wkts))
    dth_wkts = min(10 - pp_wkts - mid_wkts, total_wkts - pp_wkts - mid_wkts)
    score, wickets = 0, 0
    over_scores = [];  rows = [];  targets = []
    for over in range(1, 21):
        if wickets >= 10: break
        if over <= 6:    base_rr, wphase, pn = pp_rr, pp_wkts, 6
        elif over <= 15: base_rr, wphase, pn = mid_rr, mid_wkts, 9
        else:            base_rr, wphase, pn = dth_rr, dth_wkts, 5
        rr = max(1.5, min(base_rr * rng.gauss(1.0, 0.10), 24.0))
        wkt_p = (wphase / pn) * rng.gauss(1.0, 0.15) if pn > 0 else 0
        if wickets < 10 and rng.random() < max(0, min(wkt_p, 0.95)):
            wickets = min(10, wickets + 1)
            if wickets >= 8:   rr *= rng.uniform(0.60, 0.78)
            elif wickets >= 6: rr *= rng.uniform(0.80, 0.90)
        over_runs = max(0, int(round(rr)));  score += over_runs
        over_scores.append(over_runs)
        balls_bowled = over * 6
        last3_n  = min(3, len(over_scores))
        last3_rr = (sum(over_scores[-3:]) / (last3_n * 6)) * 6
        rows.append(_make_features(bat_team, bowl_team, score, balls_bowled,
                                   wickets, over, last3_rr, le_bat, le_bowl))
    return rows, [float(score)] * len(rows)


@st.cache_resource(show_spinner=False)
def build_ensemble():
    rng = random.Random(2024);  teams = IPL_TEAMS
    le_bat  = LabelEncoder().fit(teams)
    le_bowl = LabelEncoder().fit(teams)
    all_rows, all_targets = [], []
    for _ in range(1200):
        bat  = rng.choice(teams)
        bowl = rng.choice([t for t in teams if t != bat])
        rows, targets = _simulate_innings(bat, bowl, rng, le_bat, le_bowl)
        all_rows.extend(rows);  all_targets.extend(targets)
    X = np.array(all_rows, dtype=np.float32)
    y = np.array(all_targets, dtype=np.float32)
    rf = RandomForestRegressor(n_estimators=300, max_depth=18, min_samples_leaf=2,
                               max_features="sqrt", random_state=42, n_jobs=-1)
    gb = GradientBoostingRegressor(n_estimators=400, learning_rate=0.05, max_depth=6,
                                   min_samples_leaf=3, subsample=0.75,
                                   max_features="sqrt", random_state=42)
    et = ExtraTreesRegressor(n_estimators=200, max_depth=20, min_samples_leaf=2,
                             max_features="sqrt", random_state=42, n_jobs=-1)
    n = len(y);  fold = n // 5
    oof_rf = np.zeros(n, dtype=np.float32)
    oof_gb = np.zeros(n, dtype=np.float32)
    oof_et = np.zeros(n, dtype=np.float32)
    for k in range(5):
        val   = np.arange(k*fold, (k+1)*fold)
        train = np.concatenate([np.arange(0,k*fold), np.arange((k+1)*fold,n)])
        _rf = RandomForestRegressor(n_estimators=100, max_depth=16,
                                    max_features="sqrt", random_state=k, n_jobs=-1)
        _gb = GradientBoostingRegressor(n_estimators=150, learning_rate=0.07,
                                        max_depth=6, subsample=0.8, random_state=k)
        _et = ExtraTreesRegressor(n_estimators=80, max_depth=18,
                                  max_features="sqrt", random_state=k, n_jobs=-1)
        _rf.fit(X[train], y[train]);  _gb.fit(X[train], y[train]);  _et.fit(X[train], y[train])
        oof_rf[val] = _rf.predict(X[val])
        oof_gb[val] = _gb.predict(X[val])
        oof_et[val] = _et.predict(X[val])
    meta_X   = np.column_stack([oof_rf, oof_gb, oof_et])
    raw_w, _ = nnls(meta_X, y)
    weights  = raw_w / raw_w.sum() if raw_w.sum() > 0 else np.array([1/3,1/3,1/3])
    rf.fit(X, y);  gb.fit(X, y);  et.fit(X, y)
    return rf, gb, et, weights, le_bat, le_bowl


def predict(bat_team, bowl_team, current_score, overs_comp, wickets_fallen,
            rf, gb, et, weights, le_bat, le_bowl):
    b  = TEAM_STATS[bat_team];  bw = TEAM_STATS[bowl_team]
    bf = bw["bowl_avg"] / 163.0
    balls_bowled    = int(round(overs_comp * 6))
    balls_remaining = max(0, 120 - balls_bowled)
    wkts_remaining  = 10 - wickets_fallen
    innings_prog    = balls_bowled / 120.0
    crr             = (current_score / balls_bowled * 6) if balls_bowled > 0 else 0.0
    over_num        = max(1, int(np.ceil(overs_comp)) if overs_comp > 0 else 1)
    if overs_comp <= 6:    exp_rr = b["pp"]  / bf
    elif overs_comp <= 15: exp_rr = b["mid"] / bf
    else:                  exp_rr = b["dth"] / bf

    if balls_bowled == 0 and wickets_fallen == 0:
        base = round((b["avg"] + bw["bowl_avg"]) / 2)
        return dict(predicted=base, low=base-22, high=base+22,
                    rf_pred=base, gb_pred=base, et_pred=base, ml_pred=base, phy_pred=base,
                    ml_weight=0.5, phy_weight=0.5,
                    w_rf=weights[0], w_gb=weights[1], w_et=weights[2],
                    crr=0.0, exp_rr=round(exp_rr,2), rr_vs_exp=0.0,
                    balls_remaining=120, wkts_remaining=10,
                    confidence=5, phase="Pre-match", momentum_tag="—",
                    proj_rr=0.0, std_dev=0.0, pressure_pct=0,
                    innings_over=False, all_out=False)

    all_out       = (wickets_fallen >= 10)
    overs_done    = (balls_remaining <= 0)
    innings_ended = all_out or overs_done
    if innings_ended:
        cs = int(current_score);  reason = "ALL OUT" if all_out else "INNINGS COMPLETE"
        return dict(predicted=cs, low=cs, high=cs,
                    rf_pred=cs, gb_pred=cs, et_pred=cs, ml_pred=cs, phy_pred=cs,
                    ml_weight=0.0, phy_weight=0.0,
                    w_rf=weights[0], w_gb=weights[1], w_et=weights[2],
                    crr=round(crr,2), exp_rr=0.0, rr_vs_exp=0.0,
                    balls_remaining=0, wkts_remaining=wkts_remaining,
                    confidence=100, phase="Innings Over",
                    momentum_tag=f"🏁 {reason}",
                    proj_rr=0.0, std_dev=0.0, pressure_pct=100,
                    innings_over=True, all_out=all_out)

    fv = _make_features(bat_team, bowl_team, current_score, balls_bowled,
                        wickets_fallen, over_num, crr, le_bat, le_bowl)
    X  = np.array([fv], dtype=np.float32)
    rf_p = float(rf.predict(X)[0])
    gb_p = float(gb.predict(X)[0])
    et_p = float(et.predict(X)[0])
    ml_pred = float(weights[0]*rf_p + weights[1]*gb_p + weights[2]*et_p)
    phy_pred = _physics_projection(bat_team, bowl_team, current_score,
                                   balls_bowled, wickets_fallen, crr)
    rr_deviation   = abs(crr - exp_rr)
    physics_weight = float(np.clip(1.0/(1.0+np.exp(-(rr_deviation-2.5)*1.2)), 0.10, 0.92))
    ml_weight      = 1.0 - physics_weight
    final = ml_weight * ml_pred + physics_weight * phy_pred
    wkt_factor = wkts_remaining / 10.0
    final = max(final, float(current_score))
    max_ceil  = current_score + (balls_remaining * 20.0 / 6) * wkt_factor
    final = min(final, max_ceil)
    min_floor = current_score + (balls_remaining * 3.0 / 6) * wkt_factor
    final = max(final, min_floor)
    rf_p  = float(np.clip(rf_p,  current_score, max_ceil))
    gb_p  = float(np.clip(gb_p,  current_score, max_ceil))
    et_p  = float(np.clip(et_p,  current_score, max_ceil))
    ml_c  = float(np.clip(ml_pred,  current_score, max_ceil))
    phy_c = float(np.clip(phy_pred, current_score, max_ceil))
    tree_preds = np.array([t.predict(X)[0] for t in rf.estimators_])
    std_dev    = float(np.std(tree_preds))
    extreme_bonus = min(20, int(rr_deviation * 3))
    spread = max(5, min(40, int(std_dev * 1.3 * (1-innings_prog*0.55)) + extreme_bonus))
    base_conf   = 18 + innings_prog * 70
    agree_bonus = max(0.0, 10.0-(max(rf_p,gb_p,et_p)-min(rf_p,gb_p,et_p))/5)
    wkt_bonus   = max(0.0, 3.0-wickets_fallen*0.3)
    extreme_pen = min(15, int(rr_deviation * 2))
    confidence  = max(10, min(94, int(base_conf+agree_bonus+wkt_bonus-extreme_pen)))
    if overs_comp <= 6:    phase = "Powerplay"
    elif overs_comp <= 15: phase = "Middle Overs"
    else:                  phase = "Death Overs"
    proj_rr = max(0.0, round(((final-current_score)/balls_remaining*6) if balls_remaining>0 else 0.0, 2))
    pressure_pct = int(min(100,(wickets_fallen*10+balls_bowled)/120*100))
    if crr >= 14:    mtag = "🚀 EXPLOSIVE!"
    elif crr >= 11:  mtag = "🔥 ON FIRE"
    elif crr >= 9:   mtag = "⚡ AGGRESSIVE"
    elif crr >= 7.5: mtag = "✅ GOOD PACE"
    elif crr >= 6.0: mtag = "🔄 STEADY"
    elif crr >= 4.5: mtag = "🐢 SLOW"
    else:            mtag = "🚨 STRUGGLING"
    low = max(int(current_score), round(final)-spread)
    return dict(
        predicted=round(final), low=low, high=round(final)+spread,
        rf_pred=round(rf_p), gb_pred=round(gb_p), et_pred=round(et_p),
        ml_pred=round(ml_c), phy_pred=round(phy_c),
        ml_weight=round(ml_weight,2), phy_weight=round(physics_weight,2),
        w_rf=weights[0], w_gb=weights[1], w_et=weights[2],
        crr=round(crr,2), exp_rr=round(exp_rr,2), rr_vs_exp=round(crr-exp_rr,2),
        balls_remaining=balls_remaining, wkts_remaining=wkts_remaining,
        confidence=confidence, phase=phase, momentum_tag=mtag,
        proj_rr=proj_rr, std_dev=round(std_dev,1), pressure_pct=pressure_pct,
        innings_over=False, all_out=False,
    )


# ─────────────────────────────────────────────────────────────────────────────
#  TRAIN
# ─────────────────────────────────────────────────────────────────────────────
with st.spinner("🏏 Warming up the stadium… training ML models (~12 sec)"):
    rf_m, gb_m, et_m, weights_m, le_bat_m, le_bowl_m = build_ensemble()


# ─────────────────────────────────────────────────────────────────────────────
#  RENDER UI
# ─────────────────────────────────────────────────────────────────────────────

# ── HERO ──────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="stadium-bg">
  <div class="hero-wrap">
    <div class="hero-eyebrow">◆ Indian Premier League ◆ Forecasting Engine ◆</div>
    <h1 class="hero-title">
      <span class="ipl">IPL</span> <span class="score">SCORE</span><br>PREDICTOR
    </h1>
    <div class="hero-subtitle">1st Innings · Live AI Forecasting</div>
    <div class="hero-badge-row">
      <span class="hero-badge">🌳 Random Forest</span>
      <span class="hero-badge">📈 Gradient Boosting</span>
      <span class="hero-badge">🌲 Extra Trees</span>
      <span class="hero-badge">⚡ Physics Hybrid</span>
      <span class="hero-badge">32 Features</span>
    </div>
    <div class="pitch-strip"></div>
  </div>
</div>
""", unsafe_allow_html=True)

# ── TEAM SELECTION ─────────────────────────────────────────────────────────────
st.markdown("""
<div class="sec-head">
  <div class="line"></div>
  <div class="label">⚔ Select Teams</div>
  <div class="line right"></div>
</div>
""", unsafe_allow_html=True)

col1, spacer, col2 = st.columns([5, 1, 5])
with col1:
    st.markdown('<div class="team-label bat">🏏 Batting Team</div>', unsafe_allow_html=True)
    batting_team = st.selectbox("Batting", IPL_TEAMS, index=0, label_visibility="collapsed")
with spacer:
    st.markdown('<div style="text-align:center;padding-top:28px;font-family:\'Black Han Sans\',sans-serif;font-size:1.2rem;color:#304050;">VS</div>', unsafe_allow_html=True)
with col2:
    st.markdown('<div class="team-label bowl">🎯 Bowling Team</div>', unsafe_allow_html=True)
    bowling_options = [t for t in IPL_TEAMS if t != batting_team]
    bowling_team = st.selectbox("Bowling", bowling_options, index=0, label_visibility="collapsed")

# ── MATCH SITUATION ─────────────────────────────────────────────────────────────
st.markdown("""
<div class="sec-head" style="margin-top:20px">
  <div class="line"></div>
  <div class="label">📊 Live Match Situation</div>
  <div class="line right"></div>
</div>
<div class="scoreboard">
""", unsafe_allow_html=True)

c1, c2, c3 = st.columns(3)
with c1:
    current_score = st.number_input("CURRENT SCORE (RUNS)", min_value=0, max_value=400, value=0, step=1)
with c2:
    overs_raw = st.number_input("OVERS COMPLETED (e.g. 7.3)", min_value=0.0, max_value=20.0, value=0.0, step=0.1, format="%.1f")
with c3:
    wickets = st.number_input("WICKETS FALLEN", min_value=0, max_value=10, value=0, step=1)

# Over validation
over_int   = int(overs_raw)
over_balls = round((overs_raw - over_int) * 10)
if over_balls > 5:
    st.warning("⚠️ Ball digit can't exceed 5. Use e.g. 7.5 not 7.6.")
    over_balls = 5
overs_completed = over_int + over_balls / 6.0
balls_done = int(round(overs_completed * 6))

# Wicket dots visual
wkt_dots = ""
for i in range(10):
    if i < wickets:
        wkt_dots += '<div class="wicket-dot fallen"></div>'
    else:
        wkt_dots += '<div class="wicket-dot remaining"></div>'

# Over progress visual
pp_balls  = min(balls_done, 36)
mid_balls = max(0, min(balls_done - 36, 54))
dth_balls = max(0, min(balls_done - 90, 30))
pp_w  = round(pp_balls  / 1.2, 1)
mid_w = round(mid_balls / 0.54, 1)
dth_w = round(dth_balls / 0.30, 1)

st.markdown(f"""
<div class="wicket-track">{wkt_dots}</div>
<div class="wicket-label">WICKETS — {wickets} FALLEN · {10-wickets} REMAINING</div>
<div class="over-track-wrap" style="margin-top:10px;">
  <div class="over-track-label"><span>OVER 1</span><span>POWERPLAY ▸</span><span>MIDDLE ▸</span><span>DEATH ▸</span><span>OVER 20</span></div>
  <div class="over-track">
    <div class="over-pp"  style="width:{pp_w}%"></div>
    <div class="over-mid" style="width:{mid_w}%"></div>
    <div class="over-dth" style="width:{dth_w}%"></div>
  </div>
</div>
</div>
""", unsafe_allow_html=True)

# Pre-predict alerts
if wickets >= 10:
    st.markdown('<div class="alert error">🏁 <b>10 wickets fallen — innings is over.</b> Final score = current score.</div>', unsafe_allow_html=True)
elif wickets >= 7:
    st.markdown('<div class="alert warn">⚠️ 7+ wickets fallen — tail order batting. Score projection will be conservative.</div>', unsafe_allow_html=True)

st.markdown("")

# ── PREDICT BUTTON ──────────────────────────────────────────────────────────────
predict_btn = st.button("🏏  PREDICT FINAL SCORE  →", use_container_width=True)

# ─────────────────────────────────────────────────────────────────────────────
#  RESULTS
# ─────────────────────────────────────────────────────────────────────────────
if predict_btn or current_score > 0:
    R = predict(batting_team, bowling_team,
                current_score, overs_completed, wickets,
                rf_m, gb_m, et_m, weights_m, le_bat_m, le_bowl_m)

    bat_meta  = TEAM_META[batting_team]
    bowl_meta = TEAM_META[bowling_team]

    # ── VS BANNER ───────────────────────────────────────────────────────────
    st.markdown(f"""
    <div class="matchup-banner">
      <div class="team-pill bat-pill">
        <span style="font-size:1.3rem">{bat_meta['emoji']}</span>
        <span>{batting_team}</span>
        <span class="team-abbr">{bat_meta['abbr']}</span>
      </div>
      <div class="vs-diamond"><span>VS</span></div>
      <div class="team-pill bowl-pill">
        <span class="team-abbr">{bowl_meta['abbr']}</span>
        <span>{bowling_team}</span>
        <span style="font-size:1.3rem">{bowl_meta['emoji']}</span>
      </div>
    </div>
    """, unsafe_allow_html=True)

    # ── MAIN SCORE CARD ──────────────────────────────────────────────────────
    if R["innings_over"]:
        card_cls  = "over"
        card_lbl  = "FINAL SCORE — ALL OUT" if R["all_out"] else "INNINGS COMPLETE"
        range_txt = "Innings ended — no further runs possible"
    else:
        card_cls  = "live"
        card_lbl  = "PREDICTED FINAL SCORE"
        range_txt = f"Projected Range  {R['low']} — {R['high']}"

    scan = '<div class="scan-line"></div>' if not R["innings_over"] else ""
    st.markdown(f"""
    <div class="pred-card {card_cls}">
      {scan}
      <div class="pred-eyebrow">{card_lbl}</div>
      <div class="pred-score">{R['predicted']}</div>
      <div class="pred-range">{range_txt}</div>
    </div>
    """, unsafe_allow_html=True)

    # ── MODEL BREAKDOWN ──────────────────────────────────────────────────────
    if R["innings_over"]:
        st.markdown(f"""<div class="alert error" style="justify-content:center">
            🏁 Innings ended. All models return final score: <b>{R['predicted']}</b>
        </div>""", unsafe_allow_html=True)
    else:
        st.markdown("""
        <div class="sec-head">
          <div class="line"></div>
          <div class="label">🧠 Model Breakdown</div>
          <div class="line right"></div>
        </div>
        """, unsafe_allow_html=True)

        w_rf_pct = round(R["w_rf"] * 100, 1)
        w_gb_pct = round(R["w_gb"] * 100, 1)
        w_et_pct = round(R["w_et"] * 100, 1)
        ml_pct   = round(R["ml_weight"]  * 100)
        phy_pct  = round(R["phy_weight"] * 100)

        st.markdown(f"""
        <div class="model-grid">
          <div class="model-tile">
            <div class="model-icon">🌳</div>
            <div class="model-name">Random Forest</div>
            <div class="model-val">{R['rf_pred']}</div>
            <div class="model-weight">NNLS WT {w_rf_pct}%</div>
          </div>
          <div class="model-tile">
            <div class="model-icon">📈</div>
            <div class="model-name">Grad. Boosting</div>
            <div class="model-val">{R['gb_pred']}</div>
            <div class="model-weight">NNLS WT {w_gb_pct}%</div>
          </div>
          <div class="model-tile">
            <div class="model-icon">🌲</div>
            <div class="model-name">Extra Trees</div>
            <div class="model-val">{R['et_pred']}</div>
            <div class="model-weight">NNLS WT {w_et_pct}%</div>
          </div>
        </div>
        <div class="model-grid" style="grid-template-columns:1fr 1fr 1fr">
          <div class="model-tile">
            <div class="model-icon">🤖</div>
            <div class="model-name">ML Ensemble</div>
            <div class="model-val">{R['ml_pred']}</div>
            <div class="model-weight">WEIGHT {ml_pct}%</div>
          </div>
          <div class="model-tile">
            <div class="model-icon">⚡</div>
            <div class="model-name">Physics Model</div>
            <div class="model-val">{R['phy_pred']}</div>
            <div class="model-weight">WEIGHT {phy_pct}%</div>
          </div>
          <div class="model-tile final-tile">
            <div class="model-icon">🎯</div>
            <div class="model-name">Hybrid Final</div>
            <div class="model-val">{R['predicted']}</div>
            <div class="model-weight">FINAL OUTPUT</div>
          </div>
        </div>
        """, unsafe_allow_html=True)

        # Blend bar
        st.markdown(f"""
        <div class="blend-wrap">
          <div class="blend-label-row">
            <span>🤖 ML ENSEMBLE · {ml_pct}%</span>
            <span>RR DEV: {R['rr_vs_exp']:+.2f} RPO</span>
            <span>⚡ PHYSICS · {phy_pct}%</span>
          </div>
          <div class="blend-bar">
            <div class="blend-seg-ml"  style="width:{ml_pct}%"></div>
            <div class="blend-seg-phy" style="width:{phy_pct}%"></div>
          </div>
        </div>
        """, unsafe_allow_html=True)

    # ── STAT TILES ────────────────────────────────────────────────────────────
    st.markdown("""
    <div class="sec-head">
      <div class="line"></div>
      <div class="label">📡 Live Stats</div>
      <div class="line right"></div>
    </div>
    """, unsafe_allow_html=True)

    rr_vs_str = f"{'+' if R['rr_vs_exp'] >= 0 else ''}{R['rr_vs_exp']}"
    crr_cls   = "danger" if R['crr'] < 6 else ("good" if R['crr'] >= 9 else "")
    wkt_cls   = "danger" if R['wkts_remaining'] <= 3 else ("good" if R['wkts_remaining'] >= 8 else "")

    st.markdown(f"""
    <div class="stat-grid">
      <div class="stat-tile {crr_cls}">
        <div class="stat-val">{R['crr']}</div>
        <div class="stat-lbl">Current RR</div>
      </div>
      <div class="stat-tile">
        <div class="stat-val">{R['exp_rr']}</div>
        <div class="stat-lbl">Expected RR</div>
      </div>
      <div class="stat-tile highlight">
        <div class="stat-val">{R['proj_rr']}</div>
        <div class="stat-lbl">Projected RR</div>
      </div>
      <div class="stat-tile">
        <div class="stat-val">{rr_vs_str}</div>
        <div class="stat-lbl">RR vs Hist</div>
      </div>
    </div>
    <div class="stat-grid">
      <div class="stat-tile {wkt_cls}">
        <div class="stat-val">{R['wkts_remaining']}</div>
        <div class="stat-lbl">Wkts Left</div>
      </div>
      <div class="stat-tile">
        <div class="stat-val">{R['balls_remaining']}</div>
        <div class="stat-lbl">Balls Left</div>
      </div>
      <div class="stat-tile">
        <div class="stat-val">±{R['std_dev']}</div>
        <div class="stat-lbl">RF Uncertainty</div>
      </div>
      <div class="stat-tile">
        <div class="stat-val">{R['pressure_pct']}%</div>
        <div class="stat-lbl">Pressure Idx</div>
      </div>
    </div>
    """, unsafe_allow_html=True)

    # ── CONFIDENCE ────────────────────────────────────────────────────────────
    conf = R['confidence']
    if conf >= 80:   conf_color = "#44dd88"
    elif conf >= 55: conf_color = "#e8a020"
    else:            conf_color = "#ff5566"
    conf_label = "INNINGS OVER — CERTAINTY" if R["innings_over"] else "PREDICTION CONFIDENCE"
    st.markdown(f"""
    <div class="conf-wrap">
      <div class="conf-header">
        <span class="conf-label">{conf_label}</span>
        <span class="conf-pct">{conf}%</span>
      </div>
      <div class="conf-track">
        <div class="conf-fill" style="width:{conf}%;background:linear-gradient(90deg,{conf_color}88,{conf_color})"></div>
      </div>
    </div>
    """, unsafe_allow_html=True)

    # ── FEATURE IMPORTANCE ────────────────────────────────────────────────────
    if not R["innings_over"]:
        st.markdown("""
        <div class="sec-head">
          <div class="line"></div>
          <div class="label">🔬 Feature Importance</div>
          <div class="line right"></div>
        </div>
        """, unsafe_allow_html=True)
        importances = rf_m.feature_importances_
        top_idx     = np.argsort(importances)[::-1][:8]
        max_imp     = importances[top_idx[0]]
        feat_html   = ""
        for idx in top_idx:
            pct   = round(importances[idx] * 100, 1)
            bar_w = int(importances[idx] / max_imp * 100)
            name  = FEATURE_NAMES[idx] if idx < len(FEATURE_NAMES) else f"Feature {idx}"
            feat_html += f"""
            <div class="feat-row">
              <div class="feat-name">{name}</div>
              <div class="feat-bar-bg"><div class="feat-bar-fill" style="width:{bar_w}%"></div></div>
              <div class="feat-pct">{pct}%</div>
            </div>"""
        st.markdown(feat_html, unsafe_allow_html=True)

    # ── INSIGHT CHIPS ─────────────────────────────────────────────────────────
    b  = TEAM_STATS[batting_team]
    bw = TEAM_STATS[bowling_team]
    st.markdown(f"""
    <div class="sec-head" style="margin-top:18px">
      <div class="line"></div>
      <div class="label">💡 Match Insights</div>
      <div class="line right"></div>
    </div>
    <div class="chips-row">
      <span class="i-chip">📍 {R['phase']}</span>
      <span class="i-chip">{R['momentum_tag']}</span>
      <span class="i-chip">🏏 {batting_team} avg: {b['avg']}</span>
      <span class="i-chip">🎯 {bowling_team} concedes avg: {bw['bowl_avg']}</span>
      <span class="i-chip">PP avg RR: {b['pp']}</span>
      <span class="i-chip">Death avg RR: {b['dth']}</span>
    </div>
    """, unsafe_allow_html=True)

    # ── CONTEXTUAL ALERTS ─────────────────────────────────────────────────────
    if R["innings_over"] and R["all_out"]:
        st.markdown(f'<div class="alert error">🏁 All Out! {batting_team} bowled out for <b>{R["predicted"]}</b>.</div>', unsafe_allow_html=True)
    elif R["innings_over"]:
        st.markdown(f'<div class="alert info">🏁 Innings complete! {batting_team} finished on <b>{R["predicted"]}</b>.</div>', unsafe_allow_html=True)
    elif R['rr_vs_exp'] > 5:
        st.markdown(f'<div class="alert fire">🚀 <b>Explosive innings!</b> CRR {R["crr"]} is {R["rr_vs_exp"]:+.1f} above expected. Physics model dominates at {round(R["phy_weight"]*100)}% weight.</div>', unsafe_allow_html=True)
    elif R['rr_vs_exp'] > 2.5:
        st.markdown('<div class="alert info">🔥 Batting well above historical rate — predicted score weighted upward.</div>', unsafe_allow_html=True)
    elif R['rr_vs_exp'] < -2.5:
        st.markdown('<div class="alert warn">📉 Below expectation — strong bowling performance. Projection revised down.</div>', unsafe_allow_html=True)
    elif overs_completed < 3:
        st.markdown('<div class="alert warn">⚠️ Fewer than 3 overs — high early uncertainty. Prediction stabilises after powerplay.</div>', unsafe_allow_html=True)
    elif overs_completed >= 17:
        st.markdown('<div class="alert info">✅ Deep innings — all models converging. High-confidence zone.</div>', unsafe_allow_html=True)

# ── FOOTER ─────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="stadium-footer">
  <p>IPL Score Predictor · Physics-ML Hybrid · RF + GB + ET → NNLS Stacking · 32 Features · Wicket-Aware</p>
</div>
""", unsafe_allow_html=True)

st.markdown('<div style="text-align:right; color:#607080; font-size:0.8rem;">Made by Rishi Jain</div>', unsafe_allow_html=True)
