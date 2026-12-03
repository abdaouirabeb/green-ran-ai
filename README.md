# 📡 GreenRAN AI Optimizer

Application de simulation et d'optimisation énergétique des réseaux mobiles 4G/5G basée sur l'Intelligence Artificielle (**Cell Sleep Mode**).

##  Problématique & Solution
Les stations de base (gNodeB) représentent environ 70 % de la consommation électrique d'un opérateur télécom, même durant les heures creuses (la nuit) où le trafic chute drastiquement.
**GreenRAN AI Optimizer** utilise un modèle de Machine Learning (*Random Forest*) pour prédire la charge de trafic horaire et placer automatiquement les cellules 5G en veille profonde lorsque le trafic passe sous un seuil configurable, tout en maintenant la couverture 4G.

##  Technologies utilisées
* **Python 3**
* **Scikit-Learn** (Modèle prédictif *Random Forest Regressor*)
* **Pandas & NumPy** (Génération et traitement des séries temporelles)
* **Streamlit & Plotly** (Tableau de bord interactif et visualisation des KPI)

##  Installation et exécution locale

1. **Cloner le dépôt :**
   ```bash
   git clone [https://github.com/abdaouirabeb/green-ran-ai.git](https://github.com/abdaouirabeb/green-ran-ai.git)
   cd green-ran-ai