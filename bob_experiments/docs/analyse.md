# Analyse ligne par ligne du code ParkRL

## Vue d'ensemble du projet

ParkRL est un projet de **Reinforcement Learning** appliqué au stationnement automatique d'un véhicule dans un parking 2D continu. Le véhicule suit un **modèle cinématique bicyclette**, et l'agent apprend à garer le véhicule dans une place délimitée en évitant les murs et les véhicules voisins.

---

## `config.py` — Paramètres globaux

| Ligne(s) | Code | Rôle |
|---|---|---|
| 1-7 | Docstring | Documentation du module |
| 9-10 | `import math`, `from pathlib import Path` | Imports nécessaires pour calculs trigonométriques et chemins OS-agnostiques |
| 13 | `PROJECT_ROOT = Path(__file__).resolve().parent` | Racine du projet calculée dynamiquement pour portabilité |
| 14-15 | `MODELS_DIR`, `DEFAULT_MODEL_PATH` | Chemins vers le répertoire des modèles sérialisés |
| 20-21 | `WIDTH = 16.0`, `HEIGHT = 16.0` | Dimensions du parking en mètres : carré de 16m × 16m |
| 22 | `WALL_THICKNESS = 0.25` | Épaisseur des murs Shapely (0.25m) pour intersection géométrique correcte |
| 25-28 | `PARKING_ROW_Y`, `SLOT_WIDTH`, `SLOT_LENGTH` | Rangée de places en bataille : y=13m, largeur=2.7m, longueur=4.8m |
| 31-33 | `TARGET_X=8.0`, `TARGET_Y=13.0`, `TARGET_THETA=π/2` | Place cible : centre horizontal, nez orienté vers le haut (+90°) |
| 36 | `PARKED_CARS_X = [2.6, 5.3, 10.7, 13.4]` | 4 voitures garées encadrant la place libre à x=8 |
| 39-41 | `SPAWN_X/Y/THETA_RANGE` | Zone de spawn : allée de circulation entre y=4.8 et y=7.2 |
| 45-47 | `CAR_LENGTH=4.2`, `CAR_WIDTH=1.9`, `WHEELBASE=2.6` | Dimensions physiques d'une berline standard (m) |
| 49-50 | `DT=0.2`, `MAX_STEPS=250` | Timestep 0.2s → épisode max = 250 × 0.2 = 50s |
| 52-55 | `MIN_SPEED=-2.5`, `MAX_SPEED=3.5`, `MAX_STEER_DEG=35` | Plages de commande : marche arrière -2.5 m/s, avant +3.5 m/s, braquage ±35° |
| 60-61 | `NUM_RAYS=16`, `RAY_MAX_DIST=6.0` | LiDAR simplifié : 16 rayons à 360°, portée 6m |
| 65-70 | Critères de réussite | POS_TOLERANCE=0.8m, ANGLE_TOLERANCE=10°, SPEED_TOLERANCE=0.55m/s |
| 71 | `MAX_IDLE_STEPS=20` | Après 20 pas consécutifs immobile hors place → terminaison |
| 75-91 | Pénalités et récompenses | PENALTY_STEP=-0.05 (coût temporel), PENALTY_REVERSE=0.0 (justifié STATS19), PENALTY_STEER_CHANGE=-0.10, REWARD_DISTANCE_FACTOR=1.5, PENALTY_COLLISION=-100, PENALTY_IDLE=-40, REWARD_PARKED=+100 |
| 89-91 | Marge de sécurité | SAFETY_MARGIN=0.30m, coefficients de pénalité de proximité |
| 96 | `GAMMA = 0.99` | Facteur de discount PPO et reward shaping (formule Ng et al.) |

**Choix de conception clés :**
- `PENALTY_REVERSE=0.0` : justifié par données STATS19 (collisions en marche arrière pas plus graves statistiquement)
- `GAMMA=0.99` : valeur standard PPO permettant un horizon long sur 50s d'épisode

---

## `env/parking_env.py` — Environnement Gymnasium

### Fonctions utilitaires (lignes 33-98)

| Lignes | Fonction | Rôle |
|---|---|---|
| 33-46 | `_load_collision_multipliers()` | Charge `data/penalties.json` → dict `{manœuvre: multiplicateur}`. Fallback `{forward:1, turn:1, reverse:1}` si absent. |
| 48 | `_COLLISION_MULTIPLIERS` | Singleton chargé à l'import, évite les I/O répétées. |
| 51-58 | `_load_dlp_calibration()` | Charge la section `"dlp"` de `penalties.json` (vitesses Dragon Lake Parking). |
| 61 | `_DLP` | Singleton des calibrations Dragon Lake. |
| 64-66 | `wrap_angle(angle)` | `(angle + π) % 2π − π` : ramène tout angle dans `[-π, π]`. |
| 69-98 | `create_oriented_car_polygon(x, y, theta, ...)` | Calcule les 4 coins d'un rectangle par rotation matricielle 2D directe (évite `shapely.affinity` coûteux). Retourne un `Polygon` Shapely. |

### Classe `ContinuousParkingEnv` (lignes 101-764)

#### `__init__` (lignes 118-207)
- Accepte une vingtaine de paramètres configurables (pénalités, spawn, etc.)
- **Espaces Gymnasium** : action `Box(-1,1,(2,))`, observation `Box(-1,1,(20,))`
  - Action[0] : consigne de vitesse normalisée
  - Action[1] : angle de braquage normalisé
  - Obs[0:16] : 16 distances LiDAR normalisées dans [0,1]
  - Obs[16:18] : vecteur vers la cible en repère véhicule normalisé
  - Obs[18] : différence angulaire normalisée dans [-1,1]
  - Obs[19] : vitesse normalisée dans [-1,1]
- `_build_parking_geometry()` appelé immédiatement pour construire murs + obstacles Shapely

#### `_build_parking_geometry` (lignes 209-249)
- 4 murs extérieurs avec `shapely.box()`
- 4 voitures garées orientées à `TARGET_THETA=π/2`
- `unary_union` + `prep()` pour accélérer les tests d'intersection dans les boucles RL
- `target_box` : boîte Shapely de la place cible (non incluse dans obstacles)

#### `decode_action` (lignes 265-282)
- Action[0] ≥ 0 → `[0, MAX_SPEED]` ; < 0 → `[MIN_SPEED, 0]` : mapping asymétrique car voiture naturellement plus rapide en avant
- Action[1] → `[-MAX_STEER_RAD, +MAX_STEER_RAD]` : linéaire

#### `_cast_rays` (lignes 284-321)
- Vecteur d'angles `theta + linspace(0, 2π, NUM_RAYS)`
- Construction vectorisée des segments `(NUM_RAYS, 2, 2)` via `shapely.linestrings()`
- `shapely.intersection()` vectorisé → gains ~5× vs boucle Python
- Distance depuis origine pour chaque intersection, retour `RAY_MAX_DIST` si vide

#### `compute_observation_at` (lignes 323-370)
- Calcule l'observation normalisée à une position quelconque (utile pour heatmap de valeur)
- Vecteur vers cible dans repère local via rotation 2D avec `cos(theta)`, `sin(theta)`
- `scale=8.0` pour normalisation dans [-1,1] sur 16m de parking
- `v_norm` asymétrique (même ratio que `decode_action`)

#### `_is_parked` (lignes 376-390)
- Accepte **deux** orientations valides : `TARGET_THETA` (nez haut) ET `TARGET_THETA + π` (nez bas)
- Critères : dist ≤ 0.8m, erreur angulaire ≤ 10°, vitesse ≤ 0.55 m/s

#### `_sample_initial_pose` (lignes 400-464)
- **Curriculum learning** : `progress=0.0` → spawn proche de la place ; `progress=1.0` → spawn dans toute l'allée
- 25% (configurable) de départs en marche arrière (`p_depart_dos`) avec orientation `-π/2`
- 15% de départs proches conservés en fin de curriculum pour maintenir la précision
- 50 tentatives max pour trouver une pose sans collision

#### `reset` (lignes 466-510)
- Appel `super().reset(seed=seed)` pour initialiser `np_random`
- Optionnel : pose fixe via `options={'x':..., 'y':..., 'theta':...}` (utile pour les tests)
- Calcule la distance minimale aux obstacles à la réinitialisation

#### `_compute_potential` (lignes 512-545)
- **Reward shaping** (formule Ng et al. 1999) : `reward += γ·Φ(s') - Φ(s)` → ne biaise pas la politique optimale
- Distance guidée : via point d'alignement `y=9.2m` si décalé latéralement, directe dans l'axe
- `blend = clip((|x-8| - 0.6) / 1.2, 0, 1)` : transition douce entre les deux distances
- Terme angulaire pondéré par `2·exp(-dist/5)` : encouragement progressif à s'aligner
- Terme de freinage pondéré par `1.5·exp(-dist/1)` : freinage requis uniquement à l'approche

#### `step` (lignes 547-662)
1. Calcul `prev_potential`
2. Décodage action + **inertie de vitesse** : `v = 0.4·v + 0.6·target_v` (réalisme cinématique)
3. **Modèle bicyclette** :
   - `x += v·cos(θ)·dt`
   - `y += v·sin(θ)·dt`
   - `θ += (v/L)·tan(δ)·dt`
4. Vérification collision (Shapely) et parking
5. Récompense = `penalty_step + γ·Φ' - Φ + somme_pénalités`
6. Pénalité d'immobilisme si `dist > POS_TOLERANCE` et `|v| < 0.25`
7. Terminaison : collision → `-100·mult`, garé → `+100`, immobilisé → `-40`
8. Truncation : `steps ≥ MAX_STEPS`

#### `render` (lignes 683-757)
- Vue Matplotlib 2D : parking foncé (#1e242b), place verte, voitures bleues, trajectoire jaune, rayons LiDAR colorés (vert→rouge selon distance), véhicule rouge (collision) ou bleu, flèche de direction

---

## `agent/deep_rl_agent.py` — Agent PPO

### `_TrainingProgressCallback` (lignes 27-70)
- Callback SB3 : collecte rewards + succès par épisode via `info["episode"]` injecté par `Monitor`
- Avance le curriculum progressivement (premiers 50% de l'entraînement) sur `raw_env`
- Appelle `progress_callback(step, total, rewards)` à une fréquence configurable (UI Streamlit)

### `DeepParkingAgent` (lignes 73-219)
- Encapsule PPO + `VecNormalize` (normalisation des récompenses, clip à 10)
- Architecture : `pi=[128, 128]`, `vf=[128, 128]`, `log_std_init=-0.4` (entropie initiale modérée)
- `n_steps=2048`, `batch_size=128`, `n_epochs=10`, `gae_lambda=0.95`
- `predict()` : action déterministe (évaluation) ou stochastique (exploration)
- `predict_controls()` : decode en physique (m/s, rad)
- `evaluate_grid_values()` : interroge le réseau Critique sur grille 2D pour heatmap
- `save()`/`load()` : sérialisation format `.zip` SB3

---

## `train_zero.py` — Entraînement parallèle depuis zéro

| Lignes | Code | Rôle |
|---|---|---|
| 27-36 | `make_env()` | Factory closure : crée un `ContinuousParkingEnv` + `Monitor`, avec seed différente par rang |
| 39-66 | `Suivi(BaseCallback)` | Callback : curriculum, affichage toutes les 50k pas, sauvegarde toutes les 500k pas |
| 49 | `prog = min(1.0, num_timesteps / (0.5 * total))` | Curriculum progresse sur la première moitié de l'entraînement |
| 76 | `n_envs = max(2, min(12, cpu_count - 2))` | Autoscaling : entre 2 et 12 environnements selon le CPU |
| 83-84 | `SubprocVecEnv` + `VecNormalize` | Parallélisme multi-process (efficace sur multi-core), normalisation des rewards |
| 85-87 | `PPO(...)` | n_steps=1024, batch=256, arch=[128,128], log_std_init=-0.4 |
| 90-92 | Sauvegarde finale + CSV | Modèle + historique (pas, récompense, succès) |

---

## `train_compare.py` — Comparaison des récompenses A vs B

- Récompense **A** : pénalise marche arrière (-0.25), pas de marge, multiplicateurs unitaires
- Récompense **B** : marche arrière libre, marge de sécurité, multiplicateurs STATS19
- `entrainer()` : entraînement scratch, 400k pas par défaut
- `affiner()` : fine-tuning depuis un modèle existant, 300k pas
- Mode `dos` : repart de l'agent affiné avec 30% de départs dos à la place

---

## `app.py` — Interface Streamlit

| Fonction | Rôle |
|---|---|
| `_init_session_state()` | Initialise variables de session Streamlit (agent, env, historiques) |
| `_draw_parking_figure()` | Génère la figure Matplotlib du parking via `env.render()` |
| `_build_value_heatmap()` | Heatmap Plotly de la fonction de valeur V(s) sur grille 2D |
| `_build_convergence_chart()` | Courbe de récompenses lissées (rolling mean 50 épisodes) |
| `_run_ppo_rollout()` | Exécute un épisode complet avec l'agent PPO chargé |
| `_build_comparison_plot()` | Graphique comparatif des récompenses A vs B |
| `_render_canvas_animation()` | Animation JS du parking dans le navigateur |
| `main()` | Orchestre l'UI : sidebar (paramètres), tabs (simulation, entraînement, comparaison) |

---

## `tests/check_reward.py` — Tests de validation

5 tests manuels (sans framework) :
1. `PENALTY_REVERSE == 0.0`
2. Multiplicateurs STATS19 (forward=1.0, turn≈1.18, reverse=1.0)
3. Pénalité de marge de sécurité (formule + simulation)
4. Stationnement marche arrière (nez vers le bas accepté)
5. Reward shaping `γ·Φ' - Φ` (différent de `Φ' - Φ`)

---

## Résumé des décisions de conception

| Choix | Justification |
|---|---|
| Modèle bicyclette | Approximation réaliste de la cinématique d'un véhicule à 4 roues, largement utilisé en planification de mouvement |
| LiDAR 16 rayons | Balance entre richesse de l'observation et vitesse de simulation |
| Reward shaping (Ng et al.) | Garantit que la politique optimale n'est pas modifiée par l'ajout du potentiel |
| Curriculum learning | Facilite l'apprentissage : agent commence proche de la place, s'éloigne progressivement |
| `penalty_reverse=0` | Données STATS19 : les accidents en marche arrière ne sont pas statistiquement plus graves |
| `VecNormalize` | Stabilise l'apprentissage PPO en normalisant les récompenses |
| `SubprocVecEnv` | Parallélisme multi-process sur plusieurs CPU (vitesse ×n_envs) |
| Inertie de vitesse | Réalisme : `v = 0.4·v + 0.6·target_v` (pas de changement instantané) |
| Shapely + prep() | Accélération des tests de collision via géométries préparées |
