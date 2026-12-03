import streamlit as st
import pandas as pd
import pickle
import plotly.express as px
import plotly.graph_objects as go

# 1. Configuration générale de la page
st.set_page_config(
    page_title="GreenRAN AI Optimizer",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Style CSS léger pour améliorer l'esthétique des cartes
st.markdown("""
    <style>
    .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
    h1 { color: #0E1117; font-weight: 700; }
    </style>
""", unsafe_allow_html=True)

# 2. Chargement des données et du modèle (avec mise en cache pour plus de rapidité)
@st.cache_data
def load_data():
    df = pd.read_csv("telecom_traffic.csv")
    df["traffic_lag_1h"] = df["traffic_load"].shift(1)
    df["traffic_lag_2h"] = df["traffic_load"].shift(2)
    return df.dropna().reset_index(drop=True)

@st.cache_resource
def load_model():
    with open("traffic_model.pkl", "rb") as f:
        return pickle.load(f)

df = load_data()
model = load_model()

# Prédictions de l'IA
X = df[["hour", "day_of_week", "traffic_lag_1h", "traffic_lag_2h"]]
df["predicted_traffic"] = model.predict(X)

# 3. Barre latérale (Paramètres de simulation)
st.sidebar.image("https://img.icons8.com/fluency/96/radio-tower.png", width=64)
st.sidebar.title("Paramètres Réseau")
st.sidebar.markdown("Ajustez les réglages de l'algorithme **Cell Sleep Mode** :")

threshold = st.sidebar.slider(
    "Seuil de mise en veille 5G (%)",
    min_value=10, max_value=50, value=25, step=1,
    help="Si le trafic prédit est inférieur à ce seuil, la cellule 5G passe en veille."
)

num_antennas = st.sidebar.number_input(
    "Nombre de stations de base (gNodeB)",
    min_value=1, max_value=5000, value=10, step=1
)

electricity_price = st.sidebar.number_input(
    "Prix du kWh (DT)",
    min_value=0.05, max_value=2.00, value=0.35, step=0.05
)

st.sidebar.divider()
st.sidebar.info(
    "**Modèle actif :** Random Forest\n\n"
    "**Architecture :** 4G (Couverture) + 5G (Capacité à la demande)"
)

# 4. Moteur de décision énergétique
def calculate_ai_power(row):
    if row["predicted_traffic"] < threshold:
        return 200 + 40 + (row["traffic_load"] * 3.5)  # 5G en veille (40W)
    return row["power_without_ai_W"]

df["power_with_ai_W"] = df.apply(calculate_ai_power, axis=1)
df["sleep_active"] = df["predicted_traffic"] < threshold
df["qos_risk"] = (df["predicted_traffic"] < threshold) & (df["traffic_load"] >= threshold)

# Calcul des KPI sur 30 jours
kwh_without = (df["power_without_ai_W"].sum() / 1000) * num_antennas
kwh_with = (df["power_with_ai_W"].sum() / 1000) * num_antennas
saved_kwh = kwh_without - kwh_with
saved_pct = (saved_kwh / kwh_without) * 100
saved_money = saved_kwh * electricity_price
co2_saved = saved_kwh * 0.4
qos_alerts = int(df["qos_risk"].sum())
sleep_hours_pct = (df["sleep_active"].mean()) * 100

# 5. En-tête principal
st.title("📡 GreenRAN AI — Optimisation Énergétique 4G/5G")
st.caption(f"Simulation sur 30 jours | Parc de **{num_antennas} antenne(s)** | Taux d'activation du mode veille 5G : **{sleep_hours_pct:.1f}% du temps**")

# Cartes KPI encadrées
col1, col2, col3, col4, col5 = st.columns(5)
with col1:
    st.metric("Conso. Sans IA", f"{kwh_without:,.0f} kWh", border=True)
with col2:
    st.metric("Conso. Avec IA", f"{kwh_with:,.0f} kWh", f"-{saved_pct:.1f} %", delta_color="normal", border=True)
with col3:
    st.metric("Énergie Économisée", f"{saved_kwh:,.0f} kWh", f"-{co2_saved:,.0f} kg CO₂", delta_color="normal", border=True)
with col4:
    st.metric("Gain Financier (30j)", f"{saved_money:,.1f} DT", f"~{saved_money*12:,.0f} DT / an", delta_color="normal", border=True)
with col5:
    st.metric("Alertes QoS", f"{qos_alerts} h", "Risque saturation", delta_color="inverse", border=True)

st.write("")

# 6. Organisation par onglets
tab1, tab2, tab3 = st.tabs(["📈 Analyse Temporelle (7 jours)", "🕒 Profil Horaire & Veille", "📋 Données & Export"])

with tab1:
    df_week = df.tail(168).copy()
    df_week = df_week.rename(columns={
        "power_without_ai_W": "Sans IA (Watts)",
        "power_with_ai_W": "Avec IA (Watts)",
        "traffic_load": "Trafic Réel (%)",
        "predicted_traffic": "Trafic Prédit IA (%)"
    })

    # Graphique 1 : Puissance électrique
    fig_power = px.area(
        df_week, x="timestamp", y=["Sans IA (Watts)", "Avec IA (Watts)"],
        color_discrete_map={"Sans IA (Watts)": "#EF553B", "Avec IA (Watts)": "#00CC96"},
        labels={"value": "Puissance (W)", "timestamp": "Date / Heure", "variable": "Configuration"},
        title="⚡ Évolution de la consommation électrique (1 antenne)"
    )
    fig_power.update_layout(hovermode="x unified", legend=dict(orientation="h", y=1.12))
    st.plotly_chart(fig_power, use_container_width=True)

    # Graphique 2 : Trafic réel vs prédit
    fig_traffic = px.line(
        df_week, x="timestamp", y=["Trafic Réel (%)", "Trafic Prédit IA (%)"],
        color_discrete_map={"Trafic Réel (%)": "#636EFA", "Trafic Prédit IA (%)": "#FFA15A"},
        labels={"value": "Charge Trafic (%)", "timestamp": "Date / Heure", "variable": "Courbe"},
        title="📶 Prédiction du trafic mobile vs Réalité"
    )
    fig_traffic.add_hline(
        y=threshold, line_dash="dash", line_color="#EF553B",
        annotation_text=f"Seuil de veille ({threshold}%)", annotation_position="top left"
    )
    fig_traffic.update_layout(hovermode="x unified", legend=dict(orientation="h", y=1.12))
    st.plotly_chart(fig_traffic, use_container_width=True)

with tab2:
    st.subheader("Répartition des mises en veille par heure de la journée")
    hourly_stats = df.groupby("hour").agg(
        Trafic_Moyen=("traffic_load", "mean"),
        Taux_Veille_Pct=("sleep_active", lambda x: x.mean() * 100)
    ).reset_index()

    fig_bar = px.bar(
        hourly_stats, x="hour", y="Taux_Veille_Pct",
        color="Taux_Veille_Pct", color_continuous_scale="Tealgrn",
        labels={"hour": "Heure de la journée (0h - 23h)", "Taux_Veille_Pct": "Probabilité de veille 5G (%)"},
        title="🌙 Quand l'IA met-elle la 5G en veille ?"
    )
    fig_bar.update_xaxes(dtick=1)
    st.plotly_chart(fig_bar, use_container_width=True)

with tab3:
    st.subheader("Aperçu des prédictions et téléchargement")
    display_df = df[["timestamp", "hour", "traffic_load", "predicted_traffic", "power_without_ai_W", "power_with_ai_W", "sleep_active", "qos_risk"]].copy()
    display_df.columns = ["Date/Heure", "Heure", "Trafic Réel (%)", "Trafic Prédit (%)", "Puissance Sans IA (W)", "Puissance Avec IA (W)", "Veille 5G Active", "Alerte QoS"]
    
    st.dataframe(display_df.head(100), use_container_width=True)
    
    csv_data = display_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="📥 Télécharger le rapport complet (CSV)",
        data=csv_data,
        file_name="rapport_greenran_ai.csv",
        mime="text/csv"
    )