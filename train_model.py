import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
import pickle

# 1. Charger les données générées à l'étape précédente
df = pd.read_csv("telecom_traffic.csv")

# 2. Créer des indices temporels pour l'IA (le trafic des 2 dernières heures)
df["traffic_lag_1h"] = df["traffic_load"].shift(1)
df["traffic_lag_2h"] = df["traffic_load"].shift(2)
df = df.dropna()  # Supprimer les 2 premières lignes qui n'ont pas d'historique

# X = les indices donnés à l'IA | y = ce que l'IA doit deviner (le trafic actuel)
X = df[["hour", "day_of_week", "traffic_lag_1h", "traffic_lag_2h"]]
y = df["traffic_load"]

# 3. Séparer les données : 80% pour l'apprentissage, 20% pour le test
split = int(len(df) * 0.8)
X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]

# 4. Créer et entraîner le modèle Random Forest
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# 5. Tester la précision du modèle sur des données qu'il n'a jamais vues
predictions = model.predict(X_test)
mae = mean_absolute_error(y_test, predictions)
print(f"✅ Modèle entraîné ! Erreur moyenne de prédiction : {mae:.2f} % de trafic")

# 6. Sauvegarder le "cerveau" de l'IA dans un fichier
with open("traffic_model.pkl", "wb") as f:
    pickle.dump(model, f)
print("💾 Modèle sauvegardé dans 'traffic_model.pkl'")