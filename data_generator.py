import pandas as pd
import numpy as np

# 1. Créer une chronologie de 30 jours (720 heures)
dates = pd.date_range(start="2026-01-01", periods=30*24, freq="h")
df = pd.DataFrame({"timestamp": dates})

# Extraire l'heure (0-23) et le jour de la semaine (0=Lundi, 6=Dimanche)
df["hour"] = df["timestamp"].dt.hour
df["day_of_week"] = df["timestamp"].dt.dayofweek

# 2. Simuler la courbe de trafic réaliste (pic le soir, creux la nuit)
np.random.seed(42)
base_traffic = 50 + 40 * np.sin((df["hour"] - 8) * np.pi / 12)
weekend_boost = np.where(df["day_of_week"] >= 5, 10, 0)
noise = np.random.normal(0, 5, size=len(df))

# Trafic exprimé en pourcentage de capacité de l'antenne (entre 5% et 100%)
df["traffic_load"] = np.clip(base_traffic + weekend_boost + noise, 5, 100)

# 3. Modèle énergétique SANS IA (Consommation en Watts)
# Hypothèse : Antenne 4G (200W fixe) + Antenne 5G (300W fixe + 3.5W par % de trafic)
df["power_without_ai_W"] = 200 + 300 + (df["traffic_load"] * 3.5)

# 4. Sauvegarder dans un fichier CSV
df.to_csv("telecom_traffic.csv", index=False)
print("✅ Succès ! Le fichier 'telecom_traffic.csv' a été créé avec 720 heures de données.")