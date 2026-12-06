"""
app.py — Interface Web interactive Streamlit pour ParkRL.

Lancement :
    streamlit run app.py

Fonctionnalités principales :
1. Choix du modèle, de la place libre, de la position et de l'orientation de départ.
   Réglage des récompenses et pénalités, et réentraînement d'un nouveau modèle en
   arrière-plan (train_zero.py) avec suivi de la progression.
2. Simulateur Visuel & Raycasting en Temps Réel : exécution pas à pas ou animée,
   affichage des rayons LiDAR colorés, métriques de conduite et carte de valeur
   Critique (Value Function Heatmap 15x15).
3. Comparaison IA vs trajectoire de référence tracée à la main : superposition des trajectoires (x, y)
   et tableau comparatif des métriques clés.
"""

from __future__ import annotations

import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MplPolygon
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

import config
from agent.deep_rl_agent import DeepParkingAgent
from data_analysis.reward_calibration import (
    compute_trajectory_metrics,
    generate_human_reference_trajectory,
)
from env.parking_env import SLOTS_X, ContinuousParkingEnv, create_oriented_car_polygon

RACINE = Path(__file__).resolve().parent
DOSSIER_MODELES = RACINE / "models"

# Les modèles qui retracent le projet (les noms de fichiers restent ceux utilisés par le notebook)
MODELES_DU_PROJET = {
    "ppo_parking_default_ORIGINAL.zip": "1. Modèle de départ (Chayane) : marche arrière pénalisée",
    "ppo_zero_B.zip": "2. Réentraîné sans pénalité de marche arrière, avec marge de sécurité et départs dos",
    "ppo_zero_dlp.zip": "3. + Pénalité de vitesse Dragon Lake, poids -0,5",
    "ppo_zero_dlp_fort.zip": "4. Pénalités Dragon Lake renforcées (place du milieu uniquement)",
    "ppo_zero_universel.zip": "5. Modèle universel (défaut) : toutes les places & départs partout",
}
MODELE_PAR_DEFAUT = DOSSIER_MODELES / "ppo_zero_universel.zip"
OPTIONS_PARKING = {
    "cible_aleatoire": "toutes les places",
    "places_aleatoires": "places voisines vides au hasard",
    "plots_aleatoires": "plots au hasard",
    "departs_partout": "départs partout",
}

# Réglages de la récompense modifiables depuis l'interface (nom du paramètre, libellé)
REGLAGES_RECOMPENSE = [
    ("reward_parked", "Prime de stationnement réussi"),
    ("penalty_collision", "Pénalité de collision"),
    ("reward_distance_factor", "Points de rapprochement (par mètre)"),
    ("penalty_step", "Pénalité de temps (par pas)"),
    ("penalty_reverse", "Pénalité de marche arrière (par pas)"),
    ("penalty_steer_change", "Pénalité de coup de volant"),
    ("penalty_safety_margin", "Pénalité sous 30 cm d'une voiture"),
    ("penalty_speed_near", "Pénalité de vitesse près des voitures (par m/s en trop)"),
]


st.set_page_config(
    page_title="ParkRL — Stationnement Automatique Deep RL",
    page_icon="🚗",
    layout="wide",
)


def _init_session_state() -> None:
    """Initialise l'environnement, l'agent PPO et l'état de simulation en session."""
    if "env" not in st.session_state:
        env = ContinuousParkingEnv()
        st.session_state.env = env
        st.session_state.reglages = {cle: float(getattr(env, cle)) for cle, _ in REGLAGES_RECOMPENSE}
        st.session_state.target_x = float(env.target_x)
        st.session_state.depart = None  # None = départ aléatoire, sinon {"x", "y", "theta"}
        st.session_state.options_parking = {cle: False for cle in OPTIONS_PARKING if cle != "cible_aleatoire"}
        agent = DeepParkingAgent(env)
        st.session_state.model_loaded_name = "Modèle non entraîné (initialisation aléatoire)"

        chemin = MODELE_PAR_DEFAUT if MODELE_PAR_DEFAUT.exists() else config.DEFAULT_MODEL_PATH
        if chemin.exists():
            try:
                agent.load(chemin)
                st.session_state.model_loaded_name = _libelle_modele(chemin)
                st.session_state.model_path = str(chemin)
            except Exception as exc:
                st.warning(f"Impossible de charger le modèle par défaut : {exc}")

        st.session_state.agent = agent
        obs, info = env.reset(seed=42)
        st.session_state.obs = obs
        st.session_state.info = info
        st.session_state.done = False
        st.session_state.reward_history = []


def _nouvel_essai() -> None:
    """Relance un essai depuis le départ choisi (ou un départ aléatoire)."""
    env: ContinuousParkingEnv = st.session_state.env
    obs, info = env.reset(options=st.session_state.depart)
    d = st.session_state.depart
    if d is not None and not _depart_valide(env, d["x"], d["y"], d["theta"]):
        # Le parking tiré au hasard bloque ce départ : on en prend un autre
        obs, info = env.reset()
    st.session_state.obs = obs
    st.session_state.info = info
    st.session_state.done = False


def _reconstruire_env() -> None:
    """Recrée l'environnement avec les réglages et la place libre choisis dans l'interface."""
    st.session_state.env = ContinuousParkingEnv(
        target_x=st.session_state.target_x, **st.session_state.reglages,
        **st.session_state.options_parking,
    )
    _nouvel_essai()


def _reglages_entrainement(chemin: Path) -> Dict[str, Any]:
    """Réglages d'un modèle entraîné depuis l'interface (fichier écrit au lancement)."""
    nom = chemin.stem.replace("ppo_zero_", "", 1)
    fichier = DOSSIER_MODELES / f"zero_{nom}" / "reglages.json"
    if chemin.name.startswith("ppo_zero_") and fichier.exists():
        try:
            return json.loads(fichier.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def _libelle_modele(chemin: Path) -> str:
    chemin = Path(chemin)
    if chemin.name in MODELES_DU_PROJET:
        return MODELES_DU_PROJET[chemin.name]
    reglages = _reglages_entrainement(chemin)
    if reglages:
        options = [txt for cle, txt in OPTIONS_PARKING.items() if reglages.get(cle)]
        nom = chemin.stem.replace("ppo_zero_", "", 1)
        return f"Entraîné depuis l'interface : {nom}" + (f" ({', '.join(options)})" if options else "")
    return f"Ancien essai : {chemin.name}"


def _liste_modeles(tout: bool = False) -> List[Path]:
    """Les 4 modèles du projet, ceux entraînés depuis l'interface, et sur demande les anciens essais."""
    projet = [DOSSIER_MODELES / n for n in MODELES_DU_PROJET if (DOSSIER_MODELES / n).exists()]
    autres = sorted(p for p in DOSSIER_MODELES.glob("*.zip") if p.name not in MODELES_DU_PROJET)
    interface = [p for p in autres if _reglages_entrainement(p)]
    anciens = [p for p in autres if p not in interface]
    return projet + interface + (anciens if tout else [])


def _plage_valide(env: ContinuousParkingEnv, axe: str, x: float, y: float, theta: float):
    """Intervalle continu de positions sans collision le long d'un axe, autour de la valeur actuelle."""
    bornes = (1.0, env.width - 1.0) if axe == "x" else (1.0, 10.5)
    valeurs = np.round(np.arange(bornes[0], bornes[1] + 1e-9, 0.1), 1)
    libres = [v for v in valeurs
              if _depart_valide(env, v if axe == "x" else x, v if axe == "y" else y, theta)]
    if not libres:
        return None
    morceaux, courant = [], [libres[0]]
    for v in libres[1:]:
        if v - courant[-1] <= 0.11:
            courant.append(v)
        else:
            morceaux.append(courant)
            courant = [v]
    morceaux.append(courant)
    actuel = x if axe == "x" else y
    meilleur = min(morceaux, key=lambda m: 0 if m[0] <= actuel <= m[-1] else min(abs(actuel - m[0]), abs(actuel - m[-1])))
    return float(meilleur[0]), float(meilleur[-1])


def _depart_valide(env: ContinuousParkingEnv, x: float, y: float, theta: float) -> bool:
    return not env._check_collision(create_oriented_car_polygon(x, y, theta))


def _draw_parking_figure(env: ContinuousParkingEnv) -> plt.Figure:
    """Construit la figure Matplotlib haute lisibilité du simulateur et des rayons LiDAR."""
    fig, ax = plt.subplots(figsize=(6.4, 6.4), dpi=110)
    ax.set_xlim(0.0, env.width)
    ax.set_ylim(0.0, env.height)
    ax.set_aspect("equal")
    ax.set_facecolor("#181d23")
    fig.patch.set_facecolor("#ffffff")

    # Marquages de l'allée
    ax.axhline(y=10.3, color="#6c757d", linestyle=":", linewidth=1.0, alpha=0.6)

    # Murs extérieurs
    for wall in env.walls:
        wx, wy = wall.exterior.xy
        ax.fill(wx, wy, color="#495057", zorder=2)

    # Place cible libre en vert
    tx, ty = env.target_box.exterior.xy
    ax.fill(tx, ty, color="#2ecc71", alpha=0.25, zorder=1)
    ax.plot(tx, ty, color="#27ae60", linewidth=2.0, zorder=2)
    ax.text(
        env.target_x,
        env.target_y + 2.55,
        "CIBLE",
        color="#2ecc71",
        fontsize=8,
        fontweight="bold",
        ha="center",
    )

    # Voitures déjà garées
    for pcar in env.parked_cars + env.plots:
        px, py = pcar.exterior.xy
        ax.fill(px, py, color="#5c6bc0", alpha=0.9, zorder=3)
        ax.plot(px, py, color="#c5cae9", linewidth=1.2, zorder=3)

    # Trajectoire parcourue en pointillés
    if len(env.trajectory) > 1:
        traj_x = [pt["x"] for pt in env.trajectory]
        traj_y = [pt["y"] for pt in env.trajectory]
        ax.plot(traj_x, traj_y, "--", color="#f1c40f", linewidth=2.0, label="Trajectoire", zorder=4)

    # Rayons laser (LiDAR) colorés du vert (loin) au rouge (proche)
    for dist, (hx, hy) in env.last_rays:
        ratio = float(np.clip(dist / config.RAY_MAX_DIST, 0.0, 1.0))
        ray_color = plt.cm.RdYlGn(ratio)
        ax.plot([env.x, hx], [env.y, hy], color=ray_color, linewidth=1.5, alpha=0.9, zorder=5)
        if dist < config.RAY_MAX_DIST - 1e-2:
            ax.scatter([hx], [hy], color=ray_color, s=22, zorder=6)

    # Polygone orienté du véhicule
    car_poly = create_oriented_car_polygon(env.x, env.y, env.theta)
    cx, cy = car_poly.exterior.xy
    if env.status in ("Collision", "Immobilisé"):
        car_color = "#e74c3c"
    elif env.status == "Garé avec succès":
        car_color = "#2ecc71"
    else:
        car_color = "#3498db"

    car_patch = MplPolygon(
        list(zip(cx, cy)),
        closed=True,
        facecolor=car_color,
        edgecolor="#ffffff",
        linewidth=1.8,
        zorder=7,
    )
    ax.add_patch(car_patch)

    # Flèche indiquant l'avant du véhicule
    ax.arrow(
        env.x,
        env.y,
        1.45 * math.cos(env.theta),
        1.45 * math.sin(env.theta),
        head_width=0.35,
        head_length=0.35,
        fc="#ffffff",
        ec="#ffffff",
        zorder=8,
    )

    ax.set_title(
        f"Statut : {env.status} | t = {env.steps * env.dt:.1f}s | v = {env.v:+.2f} m/s",
        fontsize=11,
        fontweight="bold",
        pad=10,
    )
    ax.set_xlabel("X (mètres)")
    ax.set_ylabel("Y (mètres)")
    ax.grid(color="#2c343e", linestyle="-", linewidth=0.4, alpha=0.5)
    fig.tight_layout()
    return fig


def _build_value_heatmap(agent: DeepParkingAgent, env: ContinuousParkingEnv) -> go.Figure:
    """Génère la carte de chaleur Plotly de la Value Function V(x, y) du réseau Critique."""
    xs, ys, value_grid = agent.evaluate_grid_values(env, grid_res=15)

    fig = go.Figure(
        data=go.Heatmap(
            z=value_grid,
            x=np.round(xs, 2),
            y=np.round(ys, 2),
            colorscale="Viridis",
            colorbar=dict(title="Valeur V(s)"),
            hovertemplate="x=%{x:.1f} m<br>y=%{y:.1f} m<br>V(s)=%{z:.2f}<extra></extra>",
        )
    )

    # Contour des voitures garées et de la place cible
    for cx in [car.centroid.x for car in env.parked_cars]:
        fig.add_shape(
            type="rect",
            x0=cx - config.CAR_WIDTH / 2,
            y0=config.PARKING_ROW_Y - config.CAR_LENGTH / 2,
            x1=cx + config.CAR_WIDTH / 2,
            y1=config.PARKING_ROW_Y + config.CAR_LENGTH / 2,
            line=dict(color="white", width=1.5),
            fillcolor="rgba(255, 255, 255, 0.20)",
        )

    fig.add_shape(
        type="rect",
        x0=env.target_x - config.SLOT_WIDTH / 2,
        y0=config.TARGET_Y - config.SLOT_LENGTH / 2,
        x1=env.target_x + config.SLOT_WIDTH / 2,
        y1=config.TARGET_Y + config.SLOT_LENGTH / 2,
        line=dict(color="#2ecc71", width=2.5),
        fillcolor="rgba(46, 204, 113, 0.15)",
    )

    for px, py in env.plots_xy:
        fig.add_shape(type="rect", x0=px - 0.3, y0=py - 0.3, x1=px + 0.3, y1=py + 0.3,
                      line=dict(color="white", width=1.5), fillcolor="rgba(255, 255, 255, 0.35)")

    # Position actuelle du véhicule
    fig.add_trace(
        go.Scatter(
            x=[env.x],
            y=[env.y],
            mode="markers",
            marker=dict(size=12, color="#ff4b4b", symbol="diamond", line=dict(color="white", width=1.5)),
            name="Véhicule",
        )
    )

    fig.update_layout(
        title="Carte des valeurs du réseau Critique V(x, y)",
        xaxis_title="X (m)",
        yaxis_title="Y (m)",
        xaxis=dict(range=[0, env.width]),
        yaxis=dict(range=[0, env.height], scaleanchor="x", scaleratio=1),
        height=520,
        margin=dict(l=20, r=20, t=45, b=20),
        showlegend=False,
    )
    return fig


def _build_convergence_chart(reward_history: List[float]) -> go.Figure:
    """Trace la courbe d'évolution des récompenses d'épisodes pendant l'entraînement."""
    episodes = list(range(1, len(reward_history) + 1))
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=episodes,
            y=reward_history,
            mode="lines",
            name="Récompense / épisode",
            line=dict(color="#5dade2", width=1.2),
            opacity=0.45,
        )
    )
    if len(reward_history) >= 5:
        window = min(20, len(reward_history))
        rolling = pd.Series(reward_history).rolling(window=window, min_periods=1).mean()
        fig.add_trace(
            go.Scatter(
                x=episodes,
                y=rolling,
                mode="lines",
                name=f"Moyenne mobile ({window})",
                line=dict(color="#e67e22", width=2.5),
            )
        )
    fig.update_layout(
        title="Convergence de l'entraînement PPO",
        xaxis_title="Épisode",
        yaxis_title="Récompense cumulée",
        height=260,
        margin=dict(l=10, r=10, t=35, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def _run_ppo_rollout(
    agent: DeepParkingAgent,
    env: ContinuousParkingEnv,
    start_pose: Dict[str, float],
) -> Tuple[List[Dict[str, float]], str]:
    """Exécute un épisode complet de l'agent PPO depuis une position de départ donnée."""
    sim_env = ContinuousParkingEnv(
        target_x=env.target_x,
        **{cle: getattr(env, cle) for cle, _ in REGLAGES_RECOMPENSE},
    )
    obs, _ = sim_env.reset(options=start_pose)
    done = False
    while not done:
        action = agent.predict(obs, deterministic=True)
        obs, _, terminated, truncated, _ = sim_env.step(action)
        done = terminated or truncated
    return list(sim_env.trajectory), sim_env.status


def _build_comparison_plot(
    env: ContinuousParkingEnv,
    ai_traj: List[Dict[str, float]],
    human_traj: List[Dict[str, float]],
) -> go.Figure:
    """Superpose les trajectoires (x, y) de l'agent PPO et du conducteur humain."""
    fig = go.Figure()

    # Voitures garées et place cible
    for idx, cx in enumerate([car.centroid.x for car in env.parked_cars]):
        fig.add_shape(
            type="rect",
            x0=cx - config.CAR_WIDTH / 2,
            y0=config.PARKING_ROW_Y - config.CAR_LENGTH / 2,
            x1=cx + config.CAR_WIDTH / 2,
            y1=config.PARKING_ROW_Y + config.CAR_LENGTH / 2,
            line=dict(color="#9fa8da", width=1.5),
            fillcolor="rgba(92, 107, 192, 0.75)",
        )

    fig.add_shape(
        type="rect",
        x0=env.target_x - config.SLOT_WIDTH / 2,
        y0=config.TARGET_Y - config.SLOT_LENGTH / 2,
        x1=env.target_x + config.SLOT_WIDTH / 2,
        y1=config.TARGET_Y + config.SLOT_LENGTH / 2,
        line=dict(color="#2ecc71", width=2.5),
        fillcolor="rgba(46, 204, 113, 0.20)",
    )

    # Trajectoire de référence tracée à la main (ce ne sont pas des données réelles)
    fig.add_trace(
        go.Scatter(
            x=[pt["x"] for pt in human_traj],
            y=[pt["y"] for pt in human_traj],
            mode="lines+markers",
            marker=dict(size=4),
            line=dict(color="#2ecc71", width=3, dash="dot"),
            name="Trajectoire de référence (tracée à la main)",
        )
    )

    # Trajectoire IA (PPO)
    fig.add_trace(
        go.Scatter(
            x=[pt["x"] for pt in ai_traj],
            y=[pt["y"] for pt in ai_traj],
            mode="lines+markers",
            marker=dict(size=4),
            line=dict(color="#3498db", width=3),
            name="Agent Deep RL (PPO)",
        )
    )

    # Point de départ commun
    if human_traj:
        fig.add_trace(
            go.Scatter(
                x=[human_traj[0]["x"]],
                y=[human_traj[0]["y"]],
                mode="markers+text",
                marker=dict(size=12, color="#f39c12", symbol="star"),
                text=["Départ"],
                textposition="bottom center",
                name="Point de départ",
            )
        )

    fig.update_layout(
        title="Comparaison spatiale des trajectoires (x, y) — IA vs trajectoire de référence",
        xaxis_title="X (m)",
        yaxis_title="Y (m)",
        xaxis=dict(range=[0, env.width]),
        yaxis=dict(range=[0, env.height], scaleanchor="x", scaleratio=1),
        height=540,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
    )
    return fig


def _render_canvas_animation(
    env: ContinuousParkingEnv,
    frames: List[Dict[str, Any]],
    step_duration_ms: int = 120,
) -> None:
    """
    Affiche un lecteur HTML5 Canvas à 60 FPS avec interpolation fluide entre les pas
    de simulation, contrôles Lecture/Pause, Rejouer et barre de progression.
    """
    data = {
        "width": env.width,
        "height": env.height,
        "wall": config.WALL_THICKNESS,
        "carLength": config.CAR_LENGTH,
        "carWidth": config.CAR_WIDTH,
        "rayMax": config.RAY_MAX_DIST,
        "target": {
            "x": env.target_x,
            "y": config.TARGET_Y,
            "w": config.SLOT_WIDTH,
            "h": config.SLOT_LENGTH,
        },
        "parkedCars": [
            {"x": cx, "y": config.PARKING_ROW_Y, "w": config.CAR_WIDTH, "h": config.CAR_LENGTH}
            for cx in [car.centroid.x for car in env.parked_cars]
        ] + [{"x": px, "y": py, "w": 0.6, "h": 0.6} for px, py in env.plots_xy],
        "frames": frames,
        "stepDurationMs": step_duration_ms,
    }
    payload = json.dumps(data)

    html_code = f"""
    <div style="font-family: sans-serif; background: #ffffff; border-radius: 8px; padding: 8px;">
      <div style="display:flex; align-items:center; gap:8px; margin-bottom:8px;">
        <button id="playBtn" style="padding:5px 12px; border-radius:6px; border:1px solid #ccc; cursor:pointer; background:#f0f2f6;">⏸️ Pause</button>
        <button id="replayBtn" style="padding:5px 12px; border-radius:6px; border:1px solid #ccc; cursor:pointer; background:#f0f2f6;">🔄 Rejouer</button>
        <input id="scrubber" type="range" min="0" max="{max(len(frames)-1, 0)}" step="0.02" value="0" style="flex:1;">
        <span id="hudText" style="font-size:13px; font-weight:600; min-width:210px; text-align:right;"></span>
      </div>
      <canvas id="parkCanvas" width="540" height="540" style="width:100%; max-width:540px; display:block; margin:auto; border-radius:8px; background:#181d23;"></canvas>
    </div>
    <script>
      const D = {payload};
      const canvas = document.getElementById("parkCanvas");
      const ctx = canvas.getContext("2d");
      const playBtn = document.getElementById("playBtn");
      const replayBtn = document.getElementById("replayBtn");
      const scrubber = document.getElementById("scrubber");
      const hudText = document.getElementById("hudText");

      const W = canvas.width, H = canvas.height;
      const sx = W / D.width, sy = H / D.height;
      const toX = (x) => x * sx;
      const toY = (y) => H - y * sy;

      function lerp(a, b, t) {{ return a + (b - a) * t; }}
      function lerpAngle(a, b, t) {{
        let d = (b - a + Math.PI) % (2 * Math.PI) - Math.PI;
        if (d < -Math.PI) d += 2 * Math.PI;
        return a + d * t;
      }}
      function rayColor(dist) {{
        const r = Math.max(0, Math.min(1, dist / D.rayMax));
        const red = Math.round(255 * (1 - r));
        const green = Math.round(220 * r + 35);
        return `rgb(${{red}},${{green}},60)`;
      }}

      let pos = 0.0;
      let playing = true;
      let lastTs = null;

      playBtn.onclick = () => {{
        playing = !playing;
        playBtn.textContent = playing ? "⏸️ Pause" : "▶️ Lecture";
        if (playing && pos >= D.frames.length - 1) pos = 0;
      }};
      replayBtn.onclick = () => {{
        pos = 0;
        playing = true;
        playBtn.textContent = "⏸️ Pause";
      }};
      scrubber.oninput = () => {{
        pos = parseFloat(scrubber.value);
        playing = false;
        playBtn.textContent = "▶️ Lecture";
      }};

      function draw(fIdx) {{
        const i0 = Math.min(Math.floor(fIdx), D.frames.length - 1);
        const i1 = Math.min(i0 + 1, D.frames.length - 1);
        const alpha = fIdx - i0;
        const f0 = D.frames[i0], f1 = D.frames[i1];

        const x = lerp(f0.x, f1.x, alpha);
        const y = lerp(f0.y, f1.y, alpha);
        const th = lerpAngle(f0.theta, f1.theta, alpha);
        const v = lerp(f0.v, f1.v, alpha);
        const t = lerp(f0.t, f1.t, alpha);
        const status = (i1 === D.frames.length - 1 && alpha > 0.85) ? f1.status : f0.status;

        ctx.clearRect(0, 0, W, H);

        // Grille légère
        ctx.strokeStyle = "rgba(255,255,255,0.06)";
        ctx.lineWidth = 1;
        for (let g = 2; g < D.width; g += 2) {{
          ctx.beginPath(); ctx.moveTo(toX(g), 0); ctx.lineTo(toX(g), H); ctx.stroke();
          ctx.beginPath(); ctx.moveTo(0, toY(g)); ctx.lineTo(W, toY(g)); ctx.stroke();
        }}

        // Murs extérieurs
        ctx.fillStyle = "#495057";
        const wt = D.wall * sx;
        ctx.fillRect(0, 0, W, wt);
        ctx.fillRect(0, H - wt, W, wt);
        ctx.fillRect(0, 0, wt, H);
        ctx.fillRect(W - wt, 0, wt, H);

        // Place cible verte
        const tg = D.target;
        ctx.fillStyle = "rgba(46, 204, 113, 0.25)";
        ctx.strokeStyle = "#27ae60";
        ctx.lineWidth = 2;
        ctx.fillRect(toX(tg.x - tg.w/2), toY(tg.y + tg.h/2), tg.w * sx, tg.h * sy);
        ctx.strokeRect(toX(tg.x - tg.w/2), toY(tg.y + tg.h/2), tg.w * sx, tg.h * sy);
        ctx.fillStyle = "#2ecc71";
        ctx.font = "bold 11px sans-serif";
        ctx.textAlign = "center";
        ctx.fillText("CIBLE", toX(tg.x), toY(tg.y + tg.h/2 + 0.25));

        // Voitures garées
        D.parkedCars.forEach(c => {{
          ctx.fillStyle = "#5c6bc0";
          ctx.strokeStyle = "#c5cae9";
          ctx.lineWidth = 1.5;
          ctx.fillRect(toX(c.x - c.w/2), toY(c.y + c.h/2), c.w * sx, c.h * sy);
          ctx.strokeRect(toX(c.x - c.w/2), toY(c.y + c.h/2), c.w * sx, c.h * sy);
        }});

        // Trajectoire parcourue
        if (i0 >= 1) {{
          ctx.beginPath();
          ctx.setLineDash([6, 4]);
          ctx.strokeStyle = "#f1c40f";
          ctx.lineWidth = 2.2;
          ctx.moveTo(toX(D.frames[0].x), toY(D.frames[0].y));
          for (let k = 1; k <= i0; k++) ctx.lineTo(toX(D.frames[k].x), toY(D.frames[k].y));
          ctx.lineTo(toX(x), toY(y));
          ctx.stroke();
          ctx.setLineDash([]);
        }}

        // Rayons LiDAR
        const rays = f0.rays || [];
        rays.forEach(r => {{
          ctx.beginPath();
          ctx.strokeStyle = rayColor(r[0]);
          ctx.lineWidth = 1.5;
          ctx.moveTo(toX(x), toY(y));
          ctx.lineTo(toX(r[1]), toY(r[2]));
          ctx.stroke();
        }});

        // Véhicule orienté
        ctx.save();
        ctx.translate(toX(x), toY(y));
        ctx.rotate(-th);
        const cl = D.carLength * sx, cw = D.carWidth * sy;
        ctx.fillStyle = (status === "Collision" || status === "Immobilisé") ? "#e74c3c" : (status === "Garé avec succès" ? "#2ecc71" : "#3498db");
        ctx.strokeStyle = "#ffffff";
        ctx.lineWidth = 2;
        ctx.fillRect(-cl/2, -cw/2, cl, cw);
        ctx.strokeRect(-cl/2, -cw/2, cl, cw);
        // Flèche direction
        ctx.beginPath();
        ctx.moveTo(0, 0); ctx.lineTo(cl * 0.36, 0);
        ctx.strokeStyle = "#ffffff"; ctx.lineWidth = 2.5; ctx.stroke();
        ctx.beginPath();
        ctx.moveTo(cl * 0.44, 0); ctx.lineTo(cl * 0.30, -5); ctx.lineTo(cl * 0.30, 5); ctx.closePath();
        ctx.fillStyle = "#ffffff"; ctx.fill();
        ctx.restore();

        hudText.textContent = `${{status}} | t=${{t.toFixed(1)}}s | v=${{v >= 0 ? '+' : ''}}${{v.toFixed(2)}} m/s`;
        scrubber.value = fIdx;
      }}

      function tick(ts) {{
        if (lastTs !== null && playing && D.frames.length > 1) {{
          const dtMs = ts - lastTs;
          pos += dtMs / D.stepDurationMs;
          if (pos >= D.frames.length - 1) {{
            pos = D.frames.length - 1;
            playing = false;
            playBtn.textContent = "▶️ Lecture";
          }}
        }}
        lastTs = ts;
        draw(pos);
        requestAnimationFrame(tick);
      }}
      requestAnimationFrame(tick);
    </script>
    """
    components.html(html_code, height=600)


def _onglet_reentrainement() -> None:
    st.subheader("Primes et pénalités")
    st.caption(
        "Ces valeurs changent le score affiché pendant la simulation, mais pas la conduite du modèle déjà "
        "entraîné : pour qu'elles changent son comportement, il faut réentraîner un modèle avec ces valeurs."
    )
    defaut = ContinuousParkingEnv()
    nouvelles = {}
    cols = st.columns(4)
    for i, (cle, libelle) in enumerate(REGLAGES_RECOMPENSE):
        nouvelles[cle] = cols[i % 4].number_input(
            libelle, value=float(st.session_state.reglages[cle]), step=0.05, format="%.2f",
            help=f"Valeur par défaut : {getattr(defaut, cle)}", key=f"reglage_{cle}",
        )
    c1, c2 = st.columns(2)
    if c1.button("✅ Appliquer à la simulation", use_container_width=True):
        st.session_state.reglages = nouvelles
        _reconstruire_env()
        st.success("Réglages appliqués.")
    if c2.button("↩️ Revenir aux valeurs par défaut", use_container_width=True):
        st.session_state.reglages = {cle: float(getattr(defaut, cle)) for cle, _ in REGLAGES_RECOMPENSE}
        for cle, _ in REGLAGES_RECOMPENSE:
            st.session_state.pop(f"reglage_{cle}", None)
        _reconstruire_env()
        st.rerun()

    st.divider()
    st.subheader("Réentraîner un modèle")
    st.caption(
        "Lance train_zero.py en arrière-plan avec les primes et pénalités ci-dessus. L'entraînement utilise "
        "plusieurs cœurs du processeur : 3 millions de pas prennent environ 20 minutes sur 12 cœurs."
    )
    c1, c2, c3 = st.columns(3)
    pas = c1.select_slider("Nombre de pas", [200_000, 500_000, 1_000_000, 2_000_000, 3_000_000, 6_000_000, 10_000_000], value=3_000_000,
                           format_func=lambda n: f"{n:,}".replace(",", " "))
    nom = c2.text_input("Nom du modèle", value="essai").strip().replace(" ", "_")
    p_dos = c3.slider("Part des départs dos à la place", 0.0, 0.5, 0.25, 0.05)
    st.markdown("**Varier le parking à chaque essai**, pour qu'il apprenne à se débrouiller partout et pas seulement sur un parking :")
    o1, o2, o3, o4 = st.columns(4)
    options_train = {
        "cible_aleatoire": o1.checkbox("Toutes les places", help="La place libre visée change à chaque essai."),
        "places_aleatoires": o2.checkbox("Places voisines vides", help="Chaque place voisine est occupée 7 fois sur 10."),
        "plots_aleatoires": o3.checkbox("Plots dans l'allée", help="0 à 2 plots de 60 cm posés au hasard."),
        "departs_partout": o4.checkbox("Départs partout", help="La moitié des départs n'importe où, dans n'importe quel sens."),
    }
    if any(options_train.values()):
        st.caption("Avec plus de variété, il faut plus de pas pour apprendre : compte plutôt 6 à 10 millions.")
    sortie = DOSSIER_MODELES / f"ppo_zero_{nom}.zip"
    dossier = DOSSIER_MODELES / f"zero_{nom}"
    if sortie.exists():
        st.warning(f"{sortie.name} existe déjà et sera remplacé.")

    if st.button("🚀 Lancer l'entraînement", type="primary", disabled=not nom):
        dossier.mkdir(parents=True, exist_ok=True)
        reglages = dict(nouvelles, p_depart_dos=p_dos, **options_train)
        fichier = dossier / "reglages.json"
        fichier.write_text(json.dumps(reglages, indent=2), encoding="utf-8")
        journal = open(dossier / "journal.txt", "w", encoding="utf-8")
        subprocess.Popen(
            [sys.executable, "train_zero.py", str(pas), nom, str(fichier)],
            cwd=str(RACINE), stdout=journal, stderr=subprocess.STDOUT,
            env=dict(os.environ, PYTHONIOENCODING="utf-8"),
        )
        st.session_state.entrainement_en_cours = nom
        st.success(f"Entraînement lancé : {sortie.name}")

    suivi = st.session_state.get("entrainement_en_cours") or _entrainement_recent()
    if suivi:
        st.session_state.entrainement_en_cours = suivi
        _suivi_entrainement(suivi)


def _entrainement_recent():
    """Retrouve un entraînement en cours (utile si la page a été rechargée)."""
    recents = []
    for f in DOSSIER_MODELES.glob("zero_*/progression.json"):
        try:
            prog = json.loads(f.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not prog.get("termine") and time.time() - f.stat().st_mtime < 600:
            recents.append((f.stat().st_mtime, f.parent.name.replace("zero_", "", 1)))
    return max(recents)[1] if recents else None


def _lire_journal(chemin: Path) -> str:
    brut = chemin.read_bytes()
    try:
        return brut.decode("utf-8")
    except UnicodeDecodeError:
        return brut.decode("cp1252", errors="replace")


def _courbe_journal(texte: str) -> pd.DataFrame:
    """Récupère l'avancement écrit toutes les 50 000 étapes par train_zero.py."""
    lignes = re.findall(
        r"([\d,]+) pas \| curriculum ([\d.]+) \| r.ussite (\d+)% \| r.compense\s+(-?[\d.]+)", texte
    )
    return pd.DataFrame(
        [(int(p.replace(",", "")) / 1e6, float(c) * 100, int(r), float(rec)) for p, c, r, rec in lignes],
        columns=["pas_millions", "curriculum", "reussite", "recompense"],
    )


@st.fragment(run_every=5)
def _suivi_entrainement(suivi: str) -> None:
    """Bloc qui se rafraîchit tout seul toutes les 5 secondes pendant l'entraînement."""
    dossier = DOSSIER_MODELES / f"zero_{suivi}"
    fichier_prog = dossier / "progression.json"
    journal = dossier / "journal.txt"
    st.markdown(f"**Suivi de l'entraînement `{suivi}`** (mis à jour toutes les 5 secondes)")
    if not fichier_prog.exists():
        st.info("Démarrage de l'entraînement : lancement des parkings en parallèle...")
        return
    prog = json.loads(fichier_prog.read_text(encoding="utf-8"))
    st.progress(min(1.0, prog["pas"] / max(prog["total"], 1)))
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Pas", f"{prog['pas']:,}".replace(",", " ") + " / " + f"{prog['total']:,}".replace(",", " "))
    m2.metric("Réussite récente", f"{prog['reussite']:.0%}")
    m3.metric("Curriculum", f"{prog['curriculum']:.0%}")
    m4.metric("Temps restant", "terminé" if prog["termine"] else f"~{prog['reste_min']:.0f} min")

    inactif = time.time() - fichier_prog.stat().st_mtime
    if not prog["termine"]:
        if prog["pas"] == 0:
            st.info("Entraînement lancé : les premiers chiffres arrivent après 50 000 pas, soit environ 30 secondes.")
        elif inactif > 180:
            st.warning(f"Aucune nouvelle donnée depuis {inactif / 60:.0f} min : l'entraînement s'est peut-être arrêté (voir le journal).")

    texte = _lire_journal(journal) if journal.exists() else ""
    courbe = _courbe_journal(texte)
    if len(courbe) >= 1:
        c1, c2 = st.columns(2)
        fig1 = go.Figure()
        fig1.add_trace(go.Scatter(x=courbe.pas_millions, y=courbe.reussite, mode="lines+markers", name="Réussite (%)"))
        fig1.add_trace(go.Scatter(x=courbe.pas_millions, y=courbe.curriculum, mode="lines",
                                  name="Difficulté du curriculum (%)", line=dict(dash="dot")))
        fig1.update_layout(title="Réussite pendant l'entraînement", xaxis_title="pas (millions)",
                           yaxis=dict(range=[0, 105], title="%"), height=340,
                           xaxis=dict(range=[0, prog["total"] / 1e6]),
                           legend=dict(orientation="h", y=-0.25), margin=dict(t=40, b=10))
        c1.plotly_chart(fig1, use_container_width=True, key="courbe_reussite")
        fig2 = go.Figure(go.Scatter(x=courbe.pas_millions, y=courbe.recompense, mode="lines+markers",
                                    name="Récompense moyenne"))
        fig2.update_layout(title="Récompense moyenne par essai", xaxis_title="pas (millions)",
                           xaxis=dict(range=[0, prog["total"] / 1e6]), height=340, margin=dict(t=40, b=10))
        c2.plotly_chart(fig2, use_container_width=True, key="courbe_recompense")
        st.caption("La réussite baisse souvent pendant le curriculum, car les départs deviennent plus difficiles, "
                   "puis remonte une fois la difficulté au maximum.")

    if prog["termine"]:
        if st.button("📥 Charger ce modèle dans le simulateur"):
            chemin = DOSSIER_MODELES / f"ppo_zero_{suivi}.zip"
            st.session_state.agent.load(chemin)
            st.session_state.model_path = str(chemin)
            st.session_state.model_loaded_name = _libelle_modele(chemin)
            st.session_state.entrainement_en_cours = None
            _nouvel_essai()
            st.rerun()
    if texte:
        with st.expander("Journal"):
            st.code(texte[-3000:])

def main() -> None:
    _init_session_state()
    agent: DeepParkingAgent = st.session_state.agent

    st.title("🚗 ParkRL — Stationnement Automatique par Deep Reinforcement Learning")
    st.caption(
        "Agent **PPO (Stable-Baselines3)** dans un environnement continu **Gymnasium + Shapely** "
        "avec capteurs LiDAR, fonction de valeur Critique et récompense calibrée sur **STATS19** (accidents) et **Dragon Lake Parking** (vrais conducteurs)."
    )

    # -----------------------------------------------------------------------
    # ONGLETS PRINCIPAUX
    # -----------------------------------------------------------------------
    tab_sim, tab_cmp, tab_calib, tab_train = st.tabs(
        [
            "🎯 Simulateur Visuel & Raycasting",
            "📊 Comparaison IA vs trajectoire de référence",
            "📈 Réglages issus des données (STATS19 & Dragon Lake)",
            "⚙️ Récompenses et réentraînement",
        ]
    )

    # -----------------------------------------------------------------------
    # SECTION 2 : SIMULATEUR VISUEL & RAYCASTING EN TEMPS RÉEL
    # -----------------------------------------------------------------------
    with tab_sim:
        with st.expander("🎛️ Modèle, parking et position de départ", expanded=True):
            c_mod, c_place = st.columns(2)
            with c_mod:
                tout = st.checkbox("Afficher aussi les anciens essais", value=False)
                modeles = _liste_modeles(tout)
                noms = [m.name for m in modeles]
                actuel = Path(st.session_state.get("model_path", "")).name
                if actuel and actuel not in noms and (DOSSIER_MODELES / actuel).exists():
                    noms.append(actuel)
                choix = st.selectbox(
                    "Modèle utilisé", noms,
                    index=noms.index(actuel) if actuel in noms else 0,
                    format_func=lambda n: _libelle_modele(DOSSIER_MODELES / n),
                )
                if choix and choix != actuel:
                    try:
                        agent.load(DOSSIER_MODELES / choix)
                        st.session_state.model_path = str(DOSSIER_MODELES / choix)
                        st.session_state.model_loaded_name = _libelle_modele(DOSSIER_MODELES / choix)
                        _nouvel_essai()
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Impossible de charger {choix} : {exc}")
            with c_place:
                libelles = [f"Place {i + 1} (x = {x:.1f} m)" + (" : place d'entraînement" if abs(x - config.TARGET_X) < 0.1 else "")
                            for i, x in enumerate(SLOTS_X)]
                i_place = min(range(len(SLOTS_X)), key=lambda i: abs(SLOTS_X[i] - st.session_state.target_x))
                place = st.selectbox("Place libre visée", libelles, index=i_place)
                c_o1, c_o2 = st.columns(2)
                places_vides = c_o1.checkbox("Places voisines vides au hasard",
                                             value=st.session_state.options_parking["places_aleatoires"])
                plots = c_o2.checkbox("Plots au hasard dans l'allée",
                                      value=st.session_state.options_parking["plots_aleatoires"])
                nouvelle_cible = SLOTS_X[libelles.index(place)]
                nouvelles_options = {"places_aleatoires": places_vides, "plots_aleatoires": plots,
                                     "departs_partout": False}
                if (abs(nouvelle_cible - st.session_state.target_x) > 1e-6
                        or nouvelles_options != st.session_state.options_parking):
                    st.session_state.target_x = nouvelle_cible
                    st.session_state.options_parking = nouvelles_options
                    _reconstruire_env()
                    st.rerun()

            mode = st.radio("Départ", ["Aléatoire", "Choisi"], horizontal=True,
                            index=0 if st.session_state.depart is None else 1)
            env_dep: ContinuousParkingEnv = st.session_state.env
            if mode == "Choisi":
                d = st.session_state.depart or {"x": float(env_dep.x), "y": float(env_dep.y), "theta": float(env_dep.theta)}
                c_t, c_x, c_y = st.columns(3)
                t_deg = c_t.slider("Orientation (°) : 90 = nez vers la rangée, -90 = dos", -180, 180,
                                   int(round(math.degrees(d["theta"]) / 5) * 5), 5, key="dep_t")
                th = math.radians(t_deg)
                x_cur, y_cur = float(d["x"]), float(d["y"])
                plage_x = _plage_valide(env_dep, "x", x_cur, y_cur, th)
                if plage_x is None:
                    # Aucune place libre sur cette ligne : on cherche la ligne libre la plus proche
                    for dy in np.arange(0.1, 10.0, 0.1):
                        for y_test in (y_cur - dy, y_cur + dy):
                            if 1.0 <= y_test <= 10.5 and _plage_valide(env_dep, "x", x_cur, y_test, th):
                                y_cur = round(float(y_test), 1)
                                break
                        else:
                            continue
                        break
                    plage_x = _plage_valide(env_dep, "x", x_cur, y_cur, th)
                if plage_x is None:
                    st.warning("Aucune position libre avec cette orientation.")
                else:
                    x_cur = round(min(max(x_cur, plage_x[0]), plage_x[1]), 1)
                    if plage_x[1] - plage_x[0] >= 0.1:
                        x_cur = c_x.slider(f"x de départ (m), libre de {plage_x[0]:.1f} à {plage_x[1]:.1f}",
                                           plage_x[0], plage_x[1], x_cur, 0.1, key=f"dep_x_{plage_x}")
                    else:
                        c_x.markdown(f"x bloqué à {x_cur:.1f} m")
                    plage_y = _plage_valide(env_dep, "y", x_cur, y_cur, th)
                    y_cur = round(min(max(y_cur, plage_y[0]), plage_y[1]), 1)
                    if plage_y[1] - plage_y[0] >= 0.1:
                        y_cur = c_y.slider(f"y de départ (m), libre de {plage_y[0]:.1f} à {plage_y[1]:.1f}",
                                           plage_y[0], plage_y[1], y_cur, 0.1, key=f"dep_y_{plage_y}")
                    else:
                        c_y.markdown(f"y bloqué à {y_cur:.1f} m")
                    nouveau = {"x": float(x_cur), "y": float(y_cur), "theta": th}
                    if nouveau != st.session_state.depart and _depart_valide(env_dep, x_cur, y_cur, th):
                        st.session_state.depart = nouveau
                        _nouvel_essai()
            elif st.session_state.depart is not None:
                st.session_state.depart = None
                _nouvel_essai()
            st.caption(
                "Les curseurs ne proposent que des positions sans collision. Le modèle 5 (par défaut) est entraîné "
                "sur toutes les places et depuis n'importe quel départ ; les modèles 1 à 4 ont été entraînés sur la place du milieu."
            )

        env: ContinuousParkingEnv = st.session_state.env
        st.caption(f"Modèle chargé : `{st.session_state.model_loaded_name}`")
        col_btn1, col_btn2, col_btn3, col_speed = st.columns([1.2, 1.2, 1.8, 1.4])
        with col_btn1:
            btn_reset = st.button("🔄 Nouvel essai (Reset)", use_container_width=True)
        with col_btn2:
            btn_step = st.button(
                "⏭️ Pas suivant (Step)",
                use_container_width=True,
                disabled=st.session_state.done,
            )
        with col_btn3:
            btn_play = st.button("▶️ Jouer la manœuvre complète (Animation)", use_container_width=True)
        with col_speed:
            anim_delay = st.slider("Délai animation (s)", 0.02, 0.20, 0.10, 0.01)

        if btn_reset:
            _nouvel_essai()

        if btn_step and not st.session_state.done:
            action = agent.predict(st.session_state.obs, deterministic=(env.idle_steps < 5))
            obs, _, terminated, truncated, info = env.step(action)
            st.session_state.obs = obs
            st.session_state.info = info
            st.session_state.done = terminated or truncated

        # Emplacements dynamiques pour la mise à jour fluide pendant l'animation
        metrics_placeholder = st.empty()
        col_left, col_right = st.columns([1.05, 1.0])
        with col_left:
            sim_plot_placeholder = st.empty()
        with col_right:
            heatmap_placeholder = st.empty()

        def _render_metrics(info_dict: Dict[str, Any]) -> None:
            with metrics_placeholder.container():
                m1, m2, m3, m4, m5 = st.columns(5)
                m1.metric("Temps écoulé", f"{info_dict['elapsed_time_s']:.1f} s")
                m2.metric("Dist. min. obstacles", f"{info_dict['min_obstacle_dist_cm']:.1f} cm")
                m3.metric("Temps marche arrière", f"{info_dict['reverse_time_s']:.1f} s")
                m4.metric("Récompense totale", f"{info_dict['total_reward']:.2f}")
                m5.metric("Statut", info_dict["status"])

        # Affichage de la heatmap Critique (calculée une fois par rendu)
        heatmap_fig = _build_value_heatmap(agent, env)
        heatmap_placeholder.plotly_chart(heatmap_fig, use_container_width=True, key="heatmap_initial")

        if btn_play:
            if st.session_state.done:
                _nouvel_essai()

            frames: List[Dict[str, Any]] = [
                {
                    "x": float(env.x),
                    "y": float(env.y),
                    "theta": float(env.theta),
                    "v": float(env.v),
                    "t": float(env.steps * env.dt),
                    "status": env.status,
                    "rays": [[round(d, 3), round(hx, 3), round(hy, 3)] for d, (hx, hy) in env.last_rays],
                }
            ]

            while not st.session_state.done:
                action = agent.predict(st.session_state.obs, deterministic=(env.idle_steps < 5))
                obs, _, terminated, truncated, info = env.step(action)
                st.session_state.obs = obs
                st.session_state.info = info
                st.session_state.done = terminated or truncated
                frames.append(
                    {
                        "x": float(env.x),
                        "y": float(env.y),
                        "theta": float(env.theta),
                        "v": float(env.v),
                        "t": float(env.steps * env.dt),
                        "status": env.status,
                        "rays": [[round(d, 3), round(hx, 3), round(hy, 3)] for d, (hx, hy) in env.last_rays],
                    }
                )

            _render_metrics(st.session_state.info)
            with sim_plot_placeholder.container():
                _render_canvas_animation(env, frames, step_duration_ms=int(max(30, anim_delay * 3000)))

            # Rafraîchir le marqueur véhicule sur la heatmap en fin d'animation
            heatmap_placeholder.plotly_chart(
                _build_value_heatmap(agent, env),
                use_container_width=True,
                key="heatmap_after_play",
            )
        else:
            _render_metrics(st.session_state.info)
            fig_sim = _draw_parking_figure(env)
            sim_plot_placeholder.pyplot(fig_sim, clear_figure=True)
            plt.close(fig_sim)

        # Détail des capteurs LiDAR
        with st.expander(f"📡 Valeurs instantanées des {config.NUM_RAYS} capteurs laser (LiDAR)"):
            ray_df = pd.DataFrame(
                [
                    {
                        "Capteur": f"Rayon {i + 1} ({int(math.degrees(env.ray_rel_angles[i]))}°)",
                        "Distance mesurée (m)": round(d, 2),
                        "Observation normalisée": round(d / config.RAY_MAX_DIST, 3),
                    }
                    for i, (d, _) in enumerate(env.last_rays)
                ]
            )
            st.dataframe(ray_df, use_container_width=True, hide_index=True)

    # -----------------------------------------------------------------------
    # SECTION 3 : COMPARAISON TRAJECTOIRES IA vs CONDUCTEURS RÉELS (ZENODO)
    # -----------------------------------------------------------------------
    with tab_cmp:
        # Les trajectoires de référence sont tracées pour la place du milieu
        env = ContinuousParkingEnv(**st.session_state.reglages)
        st.subheader("Comparaison des trajectoires (x, y) : agent PPO vs trajectoire de référence tracée à la main")
        scenario = st.selectbox(
            "Trajectoire de référence (tracée à la main, pas des données réelles) :",
            [
                "Approche fluide par la gauche (Conducteur expérimenté)",
                "Approche fluide par la droite",
                "Manœuvre avec correction en marche arrière (créneau / reprise)",
            ],
        )

        human_traj = generate_human_reference_trajectory(env, scenario=scenario)
        start_pose = {
            "x": human_traj[0]["x"],
            "y": human_traj[0]["y"],
            "theta": human_traj[0]["theta"],
        }

        ai_traj, ai_status = _run_ppo_rollout(agent, env, start_pose=start_pose)

        col_plot, col_table = st.columns([1.3, 1.0])
        with col_plot:
            cmp_fig = _build_comparison_plot(env, ai_traj, human_traj)
            st.plotly_chart(cmp_fig, use_container_width=True)

        with col_table:
            st.markdown(f"**Statut final de l'agent PPO :** `{ai_status}`")
            ai_metrics = compute_trajectory_metrics(ai_traj)
            human_metrics = compute_trajectory_metrics(human_traj)

            comparison_df = pd.DataFrame(
                [
                    {
                        "Métrique": "Durée de manœuvre (s)",
                        "Agent PPO": ai_metrics["duration_s"],
                        "Référence tracée à la main": human_metrics["duration_s"],
                    },
                    {
                        "Métrique": "Fluidité du braquage (|Δδ| °/pas)",
                        "Agent PPO": ai_metrics["steer_smoothness_deg"],
                        "Référence tracée à la main": human_metrics["steer_smoothness_deg"],
                    },
                    {
                        "Métrique": "Marge de sécurité minimale (cm)",
                        "Agent PPO": ai_metrics["min_clearance_cm"],
                        "Référence tracée à la main": human_metrics["min_clearance_cm"],
                    },
                    {
                        "Métrique": "Ratio marche avant (%)",
                        "Agent PPO": ai_metrics["forward_ratio_pct"],
                        "Référence tracée à la main": human_metrics["forward_ratio_pct"],
                    },
                    {
                        "Métrique": "Ratio marche arrière (%)",
                        "Agent PPO": ai_metrics["reverse_ratio_pct"],
                        "Référence tracée à la main": human_metrics["reverse_ratio_pct"],
                    },
                    {
                        "Métrique": "Distance parcourue (m)",
                        "Agent PPO": ai_metrics["path_length_m"],
                        "Référence tracée à la main": human_metrics["path_length_m"],
                    },
                ]
            )
            st.dataframe(comparison_df, use_container_width=True, hide_index=True)

            st.caption(
                "Les deux agents partent exactement de la même position initiale `(x, y, θ)` "
                "afin de comparer objectivement la fluidité, la durée et la marge de sécurité."
            )

    # -----------------------------------------------------------------------
    # SECTION BONUS : CALIBRATION EMPIRIQUE (UK ROAD SAFETY & ZENODO)
    # -----------------------------------------------------------------------
    with tab_calib:
        env = st.session_state.env
        st.subheader("Réglages de la récompense issus des données réelles")
        pen_path = Path(__file__).resolve().parent / "data" / "penalties.json"
        pen = json.loads(pen_path.read_text(encoding="utf-8")) if pen_path.exists() else {}
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**STATS19 (notebook 01)** : collision multipliée selon la manoeuvre")
            st.dataframe(
                pd.DataFrame([{"Manoeuvre": k, "Multiplicateur": v["multiplicateur"]} for k, v in pen.get("groups", {}).items()]),
                use_container_width=True, hide_index=True,
            )
        with c2:
            dlp = pen.get("dlp", {})
            st.markdown("**Dragon Lake Parking (notebook 03)** : comparaison avec de vrais conducteurs")
            st.dataframe(
                pd.DataFrame([
                    {"Paramètre": "Coup de volant", "Valeur": env.penalty_steer_change},
                    {"Paramètre": "Marge de sécurité (30 cm)", "Valeur": env.penalty_safety_margin},
                    {"Paramètre": "Vitesse près des voitures", "Valeur": env.penalty_speed_near},
                    {"Paramètre": "Marche arrière", "Valeur": env.penalty_reverse},
                ]),
                use_container_width=True, hide_index=True,
            )
            table = dlp.get("vitesse_max_humaine")
            if table:
                fig_v = go.Figure(go.Scatter(x=table["distance_m"], y=table["vitesse_ms"], mode="lines+markers"))
                fig_v.update_layout(title="Vitesse max des conducteurs selon la distance (XGBoost)",
                                    xaxis_title="distance à la voiture la plus proche (m)", yaxis_title="vitesse (m/s)", height=320)
                st.plotly_chart(fig_v, use_container_width=True, key="vitesse_max_humaine")


    # -----------------------------------------------------------------------
    # RÉCOMPENSES ET RÉENTRAÎNEMENT
    # -----------------------------------------------------------------------
    with tab_train:
        _onglet_reentrainement()


if __name__ == "__main__":
    main()
