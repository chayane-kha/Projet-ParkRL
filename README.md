# ParkRL, un agent qui apprend à se garer

Gaël Cases et Chayane Kha, ESIEE Paris, cours IA, Deep Learning et apprentissage par renforcement.

Un agent PPO apprend à se garer dans un parking simulé en continu (Gymnasium, Shapely, modèle bicyclette, 16 capteurs type LiDAR). Sa récompense est réglée avec deux jeux de données réels, STATS19 pour la gravité des collisions et Dragon Lake Parking pour comparer l'agent à de vrais conducteurs. Tout le travail est expliqué dans le notebook `notebooks/ParkRL.ipynb`, avec ses versions HTML et PDF dans le même dossier.

## Organisation

```text
config.py                     paramètres du parking, de la voiture et de la récompense
env/parking_env.py            environnement Gymnasium
agent/deep_rl_agent.py        agent PPO (Stable-Baselines3)
data_analysis/                calibration des pénalités à partir des données
data/penalties.json           réglages issus de STATS19 et de Dragon Lake, lus par l'environnement
data/dlp/                     manoeuvres extraites de Dragon Lake Parking (manoeuvres.csv, points.csv)
models/                       modèles entraînés, le modèle de la démo est ppo_parking_default.zip
notebooks/ParkRL.ipynb        notebook du rendu
notebooks/archives/           anciennes versions des notebooks, dont celle faite avec IBM Bob
train_compare.py              entraînements des récompenses A et B
train_zero.py                 entraînement complet depuis zéro, plusieurs parkings en parallèle
tests/check_reward.py         tests de la récompense
app.py                        interface Streamlit
```

## Lancer la démo

```bash
pip install -r requirements.txt
streamlit run app.py
```

L'interface charge `models/ppo_parking_default.zip`, qui est le modèle final (`ppo_zero_dlp.zip`).

## Réentraîner

```bash
python train_zero.py 3000000 nom
```

Le modèle est sauvegardé dans `models/ppo_zero_nom.zip` sans écraser celui de la démo. Il faut environ 20 minutes sur un PC avec une dizaine de coeurs.

## Données

Les fichiers bruts ne sont pas dans le dépôt car ils sont trop lourds. Pour relancer tout le notebook il faut les mettre dans `data/`.

STATS19 2025, tables vehicle et collision, dans `data/stats19/` : https://www.data.gov.uk/dataset/cb7ae6f0-4be6-4935-9277-47e5ce24a11f/road-accidents-safety-data

Dragon Lake Parking, enregistrements DJI_0005, 0011, 0024, 0025, 0026 et 0029, dans `data/dlp/` : https://zenodo.org/records/10084683 (licence CC0). Les manoeuvres déjà extraites sont fournies dans `data/dlp/manoeuvres.csv` et `points.csv`, donc la partie 4 du notebook se relance sans les fichiers bruts.
