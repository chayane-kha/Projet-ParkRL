"""
data_analysis/reward_calibration.py — Calibration des pénalités & trajectoires de référence.

La calibration part de nos choix de départ (récompense B du notebook 02) :
- marche arrière non pénalisée (STATS19, notebook 01) ;
- marge de sécurité de 30 cm, coup de volant faiblement pénalisé, pas de pénalité de vitesse.

Elle compare ensuite l'agent aux conducteurs réels du jeu Dragon Lake Parking (notebook 03)
et ne change un réglage que si l'agent fait nettement moins bien que les conducteurs.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

import config
from env.parking_env import create_oriented_car_polygon, wrap_angle


# Récompense de départ (nos choix, avant les données Dragon Lake Parking)
REGLAGES_DE_BASE: Dict[str, float] = {
    "PENALTY_REVERSE": 0.0,
    "SAFETY_MARGIN": config.SAFETY_MARGIN,
    "PENALTY_SAFETY_MARGIN": config.PENALTY_SAFETY_MARGIN,
    "PENALTY_STEER_CHANGE": config.PENALTY_STEER_CHANGE,
    "PENALTY_VITESSE_PRES_OBSTACLE": 0.0,
}

# On ne change un réglage que si l'agent fait au moins 1,5 fois "pire" que les conducteurs
SEUIL_ECART = 1.5


def calibrate_penalties_from_data(
    humains: Dict[str, float],
    agent: Dict[str, float],
    base: Optional[Dict[str, float]] = None,
) -> Tuple[Dict[str, float], List[Dict[str, Any]]]:
    """
    Recalcule les pénalités en comparant l'agent aux conducteurs de Dragon Lake Parking.

    `humains` et `agent` contiennent les mêmes indicateurs (calculés de la même façon) :
    - part_temps_sous_marge : part du temps passé à moins de SAFETY_MARGIN d'une voiture garée
    - braquage_median_deg : variation médiane du braquage estimé toutes les 0,2 s
    - part_trop_rapide : part du temps près des voitures (< 1,5 m) au-dessus de la vitesse
      maximale des conducteurs à cette distance (courbe du quantile 90 %)
    - part_gare_en_arriere : part des stationnements faits en marche arrière

    Retourne les nouveaux réglages et la liste des décisions (paramètre, avant, après, raison).
    """
    reglages = dict(REGLAGES_DE_BASE if base is None else base)
    decisions: List[Dict[str, Any]] = []

    def decider(param: str, nouveau: float, raison: str) -> None:
        decisions.append({"Paramètre": param, "Avant": reglages[param], "Après": nouveau, "Raison": raison})
        reglages[param] = nouveau

    # 1. Marge de sécurité : on ne la renforce que si l'agent passe plus de temps près des voitures
    r = agent["part_temps_sous_marge"] / max(humains["part_temps_sous_marge"], 1e-6)
    if r > SEUIL_ECART:
        decider("PENALTY_SAFETY_MARGIN", round(reglages["PENALTY_SAFETY_MARGIN"] * r, 2),
                f"l'agent passe {r:.1f} fois plus de temps que les conducteurs à moins de {reglages['SAFETY_MARGIN']:.2f} m")
    else:
        decider("PENALTY_SAFETY_MARGIN", reglages["PENALTY_SAFETY_MARGIN"],
                f"inchangée, l'agent passe moins de temps près des voitures que les conducteurs (rapport {r:.2f})")

    # 2. Coup de volant : on multiplie la pénalité par l'écart agent / conducteurs
    r = agent["braquage_median_deg"] / max(humains["braquage_median_deg"], 1e-6)
    if r > SEUIL_ECART:
        decider("PENALTY_STEER_CHANGE", round(reglages["PENALTY_STEER_CHANGE"] * r, 2),
                f"l'agent change de braquage {r:.1f} fois plus vite que les conducteurs")
    else:
        decider("PENALTY_STEER_CHANGE", reglages["PENALTY_STEER_CHANGE"], f"inchangée (rapport {r:.2f})")

    # 3. Vitesse près des voitures : nouvelle pénalité si l'agent dépasse souvent la vitesse des conducteurs
    r = agent["part_trop_rapide"] / max(humains["part_trop_rapide"], 1e-6)
    if r > SEUIL_ECART:
        decider("PENALTY_VITESSE_PRES_OBSTACLE", config.PENALTY_VITESSE_PRES_OBSTACLE,
                f"l'agent dépasse la vitesse des conducteurs {r:.1f} fois plus souvent")
    else:
        decider("PENALTY_VITESSE_PRES_OBSTACLE", reglages["PENALTY_VITESSE_PRES_OBSTACLE"], f"inchangée (rapport {r:.2f})")

    # 4. Marche arrière : non pénalisée au départ, les données servent seulement à le vérifier
    decider("PENALTY_REVERSE", reglages["PENALTY_REVERSE"],
            f"toujours 0, {humains['part_gare_en_arriere']:.0%} des conducteurs se garent en marche arrière")

    return reglages, decisions


def get_calibration_report(decisions: List[Dict[str, Any]]) -> pd.DataFrame:
    """Tableau des décisions de calibration (pour l'interface et le notebook)."""
    return pd.DataFrame(decisions)


def generate_human_reference_trajectory(
    env: Any,
    scenario: str = "Approche fluide par la gauche (Conducteur expérimenté)",
) -> List[Dict[str, float]]:
    """
    Génère une trajectoire de référence humaine réaliste compatible avec la géométrie du parking.

    Trajectoire tracée à la main à partir de quelques points (ce ne sont pas des données réelles), utilisée seulement pour l'affichage. Elle suit un profil cinématique plausible
    (vitesse modérée, braquage progressif, faible recours à la marche arrière).
    """
    if "droite" in scenario.lower():
        waypoints = [
            (12.2, 5.6, math.pi),
            (10.6, 5.8, 2.75),
            (9.2, 6.9, 2.20),
            (8.35, 8.7, 1.75),
            (8.05, 11.0, math.pi / 2.0 + 0.05),
            (8.0, config.TARGET_Y, config.TARGET_THETA),
        ]
        reverse_steps = set()
    elif "créneau" in scenario.lower() or "correction" in scenario.lower():
        # Conducteur effectuant une petite reprise en marche arrière pour réaligner
        waypoints = [
            (4.5, 5.8, 0.05),
            (6.5, 6.3, 0.55),
            (8.7, 8.2, 1.15),
            (8.3, 7.2, 1.35),   # Légère marche arrière de réalignement
            (8.05, 10.3, 1.54),
            (8.0, config.TARGET_Y, config.TARGET_THETA),
        ]
        reverse_steps = {3}
    else:
        # Approche fluide par la gauche (conducteur expérimenté)
        waypoints = [
            (4.2, 5.5, 0.0),
            (5.7, 5.8, 0.35),
            (7.0, 7.0, 0.95),
            (7.75, 9.0, 1.40),
            (7.98, 11.1, math.pi / 2.0 - 0.03),
            (8.0, config.TARGET_Y, config.TARGET_THETA),
        ]
        reverse_steps = set()

    # Interpolation cubique douce / linéaire densifiée sur pas dt = 0.2s
    trajectory: List[Dict[str, float]] = []
    step_idx = 0
    prev_theta = waypoints[0][2]

    for seg_i in range(len(waypoints) - 1):
        x0, y0, th0 = waypoints[seg_i]
        x1, y1, th1 = waypoints[seg_i + 1]
        dist = math.hypot(x1 - x0, y1 - y0)
        is_rev = (seg_i + 1) in reverse_steps
        nominal_speed = -1.1 if is_rev else 1.8
        n_sub = max(4, int(round(dist / (abs(nominal_speed) * config.DT))))

        for k in range(n_sub):
            alpha = k / n_sub
            # Lissage cosinus pour des vitesses réalistes aux transitions
            smooth_alpha = 0.5 * (1.0 - math.cos(math.pi * alpha))
            x = x0 + (x1 - x0) * smooth_alpha
            y = y0 + (y1 - y0) * smooth_alpha
            d_theta = wrap_angle(th1 - th0)
            theta = wrap_angle(th0 + d_theta * smooth_alpha)

            # Estimation de l'angle de braquage via modèle bicyclette inverse
            v = nominal_speed * (0.65 + 0.35 * math.sin(math.pi * alpha))
            omega = wrap_angle(theta - prev_theta) / config.DT
            if abs(v) > 0.2:
                steer = math.atan(np.clip((omega * config.WHEELBASE) / v, -0.7, 0.7))
            else:
                steer = 0.0
            steer = float(np.clip(steer, -config.MAX_STEER_RAD, config.MAX_STEER_RAD))
            prev_theta = theta

            car_poly = create_oriented_car_polygon(x, y, theta)
            min_dist_cm = float(car_poly.distance(env.obstacles_union)) * 100.0

            trajectory.append(
                {
                    "step": step_idx,
                    "t": step_idx * config.DT,
                    "x": x,
                    "y": y,
                    "theta": theta,
                    "v": v,
                    "steer": steer,
                    "min_dist_cm": min_dist_cm,
                }
            )
            step_idx += 1

    # Point final arrêté dans la place cible
    fx, fy, fth = waypoints[-1]
    car_poly = create_oriented_car_polygon(fx, fy, fth)
    trajectory.append(
        {
            "step": step_idx,
            "t": step_idx * config.DT,
            "x": fx,
            "y": fy,
            "theta": fth,
            "v": 0.0,
            "steer": 0.0,
            "min_dist_cm": float(car_poly.distance(env.obstacles_union)) * 100.0,
        }
    )
    return trajectory


def compute_trajectory_metrics(trajectory: List[Dict[str, float]]) -> Dict[str, Any]:
    """
    Calcule les métriques comparatives d'une trajectoire (IA ou Conducteur humain) :
    - Durée de manœuvre (s)
    - Fluidité du braquage (variation moyenne |Δδ| en °/pas)
    - Marge de sécurité minimale avec les obstacles (cm)
    - Ratio marche avant / marche arrière (%)
    - Distance totale parcourue (m)
    """
    if not trajectory or len(trajectory) < 2:
        return {
            "duration_s": 0.0,
            "steer_smoothness_deg": 0.0,
            "min_clearance_cm": 0.0,
            "forward_ratio_pct": 100.0,
            "reverse_ratio_pct": 0.0,
            "path_length_m": 0.0,
        }

    duration_s = float(trajectory[-1]["t"] - trajectory[0]["t"])

    steers_deg = [math.degrees(pt["steer"]) for pt in trajectory]
    steer_deltas = np.abs(np.diff(steers_deg))
    steer_smoothness_deg = float(np.mean(steer_deltas)) if len(steer_deltas) > 0 else 0.0

    min_clearance_cm = float(min(pt.get("min_dist_cm", 0.0) for pt in trajectory))

    # Mouvements actifs (|v| > 0.05 m/s)
    moving_pts = [pt for pt in trajectory if abs(pt["v"]) > 0.05]
    if moving_pts:
        fwd_count = sum(1 for pt in moving_pts if pt["v"] > 0.05)
        rev_count = sum(1 for pt in moving_pts if pt["v"] < -0.05)
        total_moving = max(fwd_count + rev_count, 1)
        forward_ratio_pct = 100.0 * fwd_count / total_moving
        reverse_ratio_pct = 100.0 * rev_count / total_moving
    else:
        forward_ratio_pct = 100.0
        reverse_ratio_pct = 0.0

    xs = [pt["x"] for pt in trajectory]
    ys = [pt["y"] for pt in trajectory]
    path_length_m = float(
        sum(math.hypot(xs[i + 1] - xs[i], ys[i + 1] - ys[i]) for i in range(len(xs) - 1))
    )

    return {
        "duration_s": round(duration_s, 2),
        "steer_smoothness_deg": round(steer_smoothness_deg, 2),
        "min_clearance_cm": round(min_clearance_cm, 1),
        "forward_ratio_pct": round(forward_ratio_pct, 1),
        "reverse_ratio_pct": round(reverse_ratio_pct, 1),
        "path_length_m": round(path_length_m, 2),
    }
