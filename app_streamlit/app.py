# app.py
import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go

# =================== Setup ===================
st.set_page_config(page_title="DMD Prognosis – Prototype", layout="wide")
st.title("DMD Prognosis – Joint-Model Prototype (Demo)")

# Hinweis: Platzhalterkurven fürs UI. Später durch echte Vorhersagen ersetzen
# (multivariate Mixed/Joint-Modelle + altersadjustierte Z-Scores/Perzentile).

# =================== Sidebar: Inputs ===================
with st.sidebar:
    st.header("Inputs")

    # Basis
    age_now = st.number_input("Age (years)", min_value=3.0, max_value=25.0, value=8.5, step=0.1)
    weight_kg = st.number_input("Weight (kg)", min_value=10.0, max_value=120.0, value=28.0, step=0.5)

    # Funktion (aktueller Status)
    sixmwt_now = st.number_input("6MWT (meters)", min_value=0, max_value=800, value=420, step=5)
    nsaa_now   = st.number_input("NSAA (points)",  min_value=0, max_value=34,  value=26, step=1)
    climb4     = st.selectbox("Climb 4 stairs independently?", ["Yes", "No"])
    rtf_now    = st.number_input("Time to stand from floor (s)", min_value=1.0, max_value=120.0, value=7.0, step=0.1)
    pul_now    = st.number_input("PUL total (points)", min_value=0, max_value=74, value=60, step=1)

    # Therapie / Kovariaten
    steroid_start_age = st.number_input("Steroid start age (years)", min_value=0.0, max_value=20.0, value=6.5, step=0.1)

    # Genotyp
    st.subheader("Genotype")
    var_type   = st.selectbox("Type of variant (mutation)",
                              ["deletion","duplication","nonsense","missense","frameshift","in-frame"])
    exon_start = st.text_input("Exon start", value="")
    exon_stop  = st.text_input("Exon stop",  value="")
    cdna       = st.text_input("cDNA (HGVS c.)", value="c.1234delG")
    protein    = st.text_input("Protein (HGVS p.)", value="p.Arg412*")

    # Ansicht
    st.subheader("View")
    view_mode = st.radio("View mode", ["Overlay (standardised 0–100)", "Single outcome (original units)"])
    outcome_single = st.selectbox("Single outcome", ["NSAA", "6MWT", "Rise from Floor (s)", "PUL"])

# =================== Zeitachse ===================
age_min = max(3.0, age_now - 1.0)
age_max = min(20.0, age_now + 8.0)
age_grid = np.linspace(age_min, age_max, 240)

# =================== Helpers ===================
def clamp(v, lo, hi):
    return np.minimum(np.maximum(v, lo), hi)

def logistic(x, x0, L=1.0, k=1.0):
    return L / (1.0 + np.exp(-k * (x - x0)))

def decay_curve(x, peak_age, start, floor, k):
    # Sigmoid-ähnlich: Peak früh, dann Abfall
    return floor + (start - floor) / (1 + np.exp(k * (x - peak_age)))

def std01(series, lo, hi, invert=False):
    s = (series - lo) / (hi - lo + 1e-9)
    s = np.clip(s, 0, 1)
    if invert:
        s = 1 - s
    return 100 * s

# =================== Demo-Vorhersagen (Platzhalter) ===================
# Ziel: RTF am frühesten runter (Overlay ~12y ≈ 0), 6MWT mit Knick, NSAA & PUL später.

# NSAA (Punkte): Peak ~6.3y, dann Abfall
nsaa_pred = decay_curve(
    age_grid,
    peak_age=6.3,
    start=clamp(nsaa_now, 0, 34),
    floor=0,
    k=0.70
)

# 6MWT (Meter) mit sichtbarem "Knick"
base_6mwt = decay_curve(
    age_grid,
    peak_age=7.5,
    start=clamp(sixmwt_now, 0, 800),
    floor=60,       # nicht bis 0, reiner Anzeige-Floor
    k=0.45
)
kink_age = 9.0   # Position des Knicks
alpha    = 0.25  # Tiefe der Beschleunigung nach dem Knick (0..1)
beta     = 2.2   # Steilheit des Übergangs
kink_factor = 1.0 - alpha * logistic(age_grid, kink_age, L=1.0, k=beta)
sixmwt_pred = base_6mwt * kink_factor

# Normierung am aktuellen Punkt (sanft)
idx_now = np.argmin(np.abs(age_grid - age_now))
val_now = max(sixmwt_pred[idx_now], 1e-6)
scale_6mwt = sixmwt_now / val_now if val_now > 0 else 1.0
scale_6mwt = float(clamp(scale_6mwt, 0.5, 1.6))
sixmwt_pred = clamp(sixmwt_pred * scale_6mwt, 0, 800)

# Rise from Floor (Sek.): frühester Verlust → um ~12y Overlay≈0
# Modell: logistischer ANSTIEG der Sekunden (mehr = schlechter) mit frühem Wendepunkt.
rtf_floor   = 2.0     # Best case Sekunden
rtf_ceiling = 40.0    # "schlecht" – Anzeigeobergrenze
t0_rtf      = 8.7     # Wendepunkt (früh)
steep_rtf   = 1.85    # Steilheit (früh und stark)
base_rtf = rtf_floor + (rtf_ceiling - rtf_floor) / (1.0 + np.exp(-steep_rtf * (age_grid - t0_rtf)))
# Am aktuellen Punkt verankern (Skalierung begrenzen, damit Form stabil bleibt)
base_rtf_now = rtf_floor + (rtf_ceiling - rtf_floor) / (1.0 + np.exp(-steep_rtf * (age_now - t0_rtf)))
scale_rtf = rtf_now / max(base_rtf_now, 1e-6)
scale_rtf = float(clamp(scale_rtf, 0.5, 2.0))
rtf_pred = clamp(scale_rtf * base_rtf, 1.5, 60.0)

# PUL (Punkte): späterer Abfall
pul_pred = decay_curve(
    age_grid,
    peak_age=9.8,
    start=clamp(pul_now, 0, 74),
    floor=0,
    k=0.38
)

# Datenrahmen
df = pd.DataFrame({
    "age": age_grid,
    "NSAA": nsaa_pred,
    "6MWT": sixmwt_pred,
    "Rise from Floor (s)": rtf_pred,
    "PUL": pul_pred
})

# =================== Standardisierung für Overlay (0–100) ===================
# Nur Anzeige-Standardisierung. Später ersetzen durch Z-Scores/Perzentile.
df_std = pd.DataFrame({
    "age": df["age"],
    "NSAA (std)": std01(df["NSAA"], 0, 34),
    "6MWT (std)": std01(df["6MWT"], 0, 600),
    "RTF (std)":  std01(df["Rise from Floor (s)"], 1.5, 40, invert=True),  # viele Sekunden = schlecht -> 0
    "PUL (std)":  std01(df["PUL"], 0, 74),
})

# ---- Pin RTF(std) auf 0 bei exakt 12 Jahren ----
age_target = 12.0
# Index der Stelle im Grid, die 12 Jahren am nächsten ist
idx12 = int(np.argmin(np.abs(df_std["age"].values - age_target)))

# Roh-Standardisierung an 12y abziehen → wird dort 0
rtf_std_raw = df_std["RTF (std)"].values.astype(float)
offset = float(rtf_std_raw[idx12])
rtf_std_adj = rtf_std_raw - offset

# Negative Werte kappen (wir wollen nicht < 0)
rtf_std_adj = np.clip(rtf_std_adj, 0.0, None)

# Auf 0–100 renormalisieren (Form bleibt erhalten, 12y bleibt exakt 0)
mx = float(rtf_std_adj.max())
if mx > 0:
    rtf_std_adj = 100.0 * rtf_std_adj / mx

# Zurückschreiben
df_std["RTF (std)"] = rtf_std_adj

# =================== Milestones (Demo) ===================
# RTF früh → Stairs↓ relativ nahe; LoA später; Upper-limb später.
milestones = [
    {"label": "Stairs↓",        "start": age_now + 0.7, "end": age_now + 1.3},
    {"label": "LoA likely",     "start": age_now + 2.0, "end": age_now + 2.8},
    {"label": "Upper-limb aid", "start": age_now + 3.0, "end": age_now + 4.0},
]

# =================== Plot ===================
fig = go.Figure()

def add_band(fig, x0, x1, label):
    fig.add_vrect(x0=x0, x1=x1, fillcolor="lightgray", opacity=0.25, line_width=0)
    fig.add_annotation(x=(x0 + x1) / 2, y=98, text=label, showarrow=False, yanchor="top", font=dict(size=12))

if view_mode.startswith("Overlay"):
    # mehrere farbige Kurven (0–100)
    fig.add_trace(go.Scatter(x=df_std["age"], y=df_std["NSAA (std)"], mode="lines", name="NSAA"))
    fig.add_trace(go.Scatter(x=df_std["age"], y=df_std["6MWT (std)"], mode="lines", name="6MWT (kink)"))
    fig.add_trace(go.Scatter(x=df_std["age"], y=df_std["RTF (std)"],  mode="lines", name="Rise from Floor"))
    fig.add_trace(go.Scatter(x=df_std["age"], y=df_std["PUL (std)"],  mode="lines", name="PUL"))
    fig.update_yaxes(title_text="Standardised scale (0–100)", range=[0, 100])
    fig.update_xaxes(title_text="Age (years)")
    for m in milestones:
        add_band(fig, m["start"], m["end"], m["label"])
else:
    # Einzel-Outcome in Originaleinheiten
    y = df[outcome_single]
    fig.add_trace(go.Scatter(x=df["age"], y=y, mode="lines", name=outcome_single))
    fig.update_yaxes(title_text=outcome_single)
    fig.update_xaxes(title_text="Age (years)")
    for m in milestones:
        add_band(fig, m["start"], m["end"], m["label"])

st.plotly_chart(fig, use_container_width=True)

# =================== Tiles (Demo) ===================
col1, col2, col3, col4 = st.columns(4)
col1.metric("Stairs become difficult", "8–16 mo",  "p≈0.60")
col2.metric("Loss of ambulation likely", "24–34 mo", "p≈0.55")
col3.metric("Upper-limb aid needed", "36–48 mo", "p≈0.45")
climb_txt = "Yes" if climb4 == "Yes" else "No"
col4.metric("Current status", f"Age {age_now:.1f}", f"Climb 4 stairs: {climb_txt}")

# =================== Fußnote ===================
st.caption(
    "Demo-Vorhersagen – Platzhalterkurven. "
    "Final ersetzen wir diese durch kalibrierte Vorhersagen (multivariate Mixed/Joint-Modelle) "
    "und altersadjustierte Z-Scores/Perzentilen. Genotyp/Kovariaten sind bereits als Inputs vorgesehen."
)
