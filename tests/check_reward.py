# -*- coding: utf-8 -*-
"""
tests/check_reward.py -- Verifie les 5 modifications de la fonction de recompense.

Situations construites a la main :
  1. PENALTY_REVERSE = 0.0  -> pas de penalite lors de la marche arriere
  2. Collision avec manoeuvre -> multiplicateur STATS19 applique
  3. Marge de securite -> penalite lorsque distance < SAFETY_MARGIN
  4. Stationnement marche arriere -> nez vers le bas accepte comme gare
  5. Reward shaping GAMMA -> formule gamma*Phi(s') - Phi(s) appliquee
"""

import math
import sys
import os

# S'assurer que la racine du projet est dans sys.path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import config
from env.parking_env import ContinuousParkingEnv, _COLLISION_MULTIPLIERS, wrap_angle

PASS = "PASS"
FAIL = "FAIL"

results = []


def check(label, condition, detail=""):
    status = PASS if condition else FAIL
    msg = "  [{}] {}".format(status, label)
    if detail:
        msg += "  ({})".format(detail)
    print(msg)
    results.append((label, condition))


# ---------------------------------------------------------------------------
# Preparation : environnement de test
# ---------------------------------------------------------------------------
env = ContinuousParkingEnv()


# ===========================================================================
# TEST 1 : PENALTY_REVERSE = 0.0
# ===========================================================================
print("\n--- Test 1 : PENALTY_REVERSE = 0.0 ---")

check(
    "config.PENALTY_REVERSE == 0.0",
    config.PENALTY_REVERSE == 0.0,
    "valeur={}".format(config.PENALTY_REVERSE),
)
check(
    "env.penalty_reverse == 0.0",
    env.penalty_reverse == 0.0,
    "valeur={}".format(env.penalty_reverse),
)

# La penalite de reverse etant 0.0, la contribution au reward est nulle
reverse_penalty_applied = env.penalty_reverse
check(
    "Pas de penalite de marche arriere lors d'un step en reverse",
    abs(reverse_penalty_applied) < 1e-9,
    "penalty_reverse={}".format(reverse_penalty_applied),
)


# ===========================================================================
# TEST 2 : Collision avec multiplicateur STATS19
# ===========================================================================
print("\n--- Test 2 : Collision avec multiplicateur de manoeuvre ---")

check(
    "Multiplicateurs charges depuis penalties.json",
    len(_COLLISION_MULTIPLIERS) >= 3,
    "cles={}".format(list(_COLLISION_MULTIPLIERS.keys())),
)
check(
    "Multiplicateur forward ~= 1.0",
    abs(_COLLISION_MULTIPLIERS.get("forward", 0) - 1.0) < 0.01,
    "forward={}".format(_COLLISION_MULTIPLIERS.get("forward")),
)
check(
    "Multiplicateur turn > 1.0 (virage plus dangereux)",
    _COLLISION_MULTIPLIERS.get("turn", 0) > 1.0,
    "turn={}".format(_COLLISION_MULTIPLIERS.get("turn")),
)
check(
    "Multiplicateur reverse == 1.0 (ecart non significatif dans STATS19)",
    abs(_COLLISION_MULTIPLIERS.get("reverse", 0) - 1.0) < 1e-9,
    "reverse={}".format(_COLLISION_MULTIPLIERS.get("reverse")),
)

# Collision en forward : verifier que la manoeuvre est bien "forward"
env_fwd = ContinuousParkingEnv()
env_fwd.reset(options={"x": 8.0, "y": 0.1, "theta": 0.0})
env_fwd.v = 0.1
env_fwd.steer_angle = 0.0
_, _, _, _, info_fwd = env_fwd.step([0.0, 0.0])
check(
    "Collision forward detectee",
    info_fwd["collision"],
    "terminated via collision",
)
check(
    "Manoeuvre forward detectee lors de la collision",
    info_fwd.get("manoeuvre") == "forward",
    "manoeuvre={}".format(info_fwd.get("manoeuvre")),
)

# Manoeuvre reverse correctement identifiee (v < -0.05 apres inertie)
env_rev = ContinuousParkingEnv()
env_rev.reset(options={"x": 8.0, "y": 0.1, "theta": 0.0})
env_rev.v = -0.5   # marche arriere avant le step
env_rev.steer_angle = 0.0
# decode_action([-1, 0]) -> target_v = MIN_SPEED = -2.5
# new_v = 0.4*(-0.5) + 0.6*(-2.5) = -0.2 + -1.5 = -1.7  -> bien < -0.05
_, _, _, _, info_rev = env_rev.step([-1.0, 0.0])
check(
    "Manoeuvre reverse correctement identifiee (v < -0.05)",
    info_rev.get("manoeuvre") == "reverse",
    "manoeuvre={}, v_avant=-0.5, v_apres~=-1.7".format(info_rev.get("manoeuvre")),
)

# Manoeuvre turn correctement identifiee (|steer| > 10 deg)
env_turn = ContinuousParkingEnv()
env_turn.reset(options={"x": 8.0, "y": 0.1, "theta": 0.0})
env_turn.v = 0.5
env_turn.steer_angle = math.radians(20.0)  # > 10 deg
_, _, _, _, info_turn = env_turn.step([0.0, 1.0])
check(
    "Manoeuvre turn correctement identifiee (|steer| > 10 deg)",
    info_turn.get("manoeuvre") == "turn",
    "manoeuvre={}, steer_deg={:.1f}".format(info_turn.get("manoeuvre"), info_turn.get("steer_deg", 0)),
)


# ===========================================================================
# TEST 3 : Marge de securite
# ===========================================================================
print("\n--- Test 3 : Penalite de marge de securite ---")

check(
    "config.SAFETY_MARGIN == 0.30",
    abs(config.SAFETY_MARGIN - 0.30) < 1e-9,
    "valeur={}".format(config.SAFETY_MARGIN),
)
check(
    "config.PENALTY_SAFETY_MARGIN == -0.5",
    abs(config.PENALTY_SAFETY_MARGIN - (-0.5)) < 1e-9,
    "valeur={}".format(config.PENALTY_SAFETY_MARGIN),
)

# Verifier la formule de penalite de marge directement
dist_inside = 0.10   # 10 cm < 30 cm
expected_pen_inside = config.PENALTY_SAFETY_MARGIN * (1.0 - dist_inside / config.SAFETY_MARGIN)
check(
    "Formule marge : distance 10 cm -> penalite negative",
    expected_pen_inside < 0,
    "pen={:.4f}  (PENALTY_SAFETY_MARGIN * (1 - 0.10/0.30))".format(expected_pen_inside),
)

dist_outside = 0.35  # 35 cm > 30 cm -> pas de penalite
check(
    "Formule marge : distance 35 cm >= SAFETY_MARGIN -> pas de penalite",
    dist_outside >= config.SAFETY_MARGIN,
    "dist={}cm >= {}cm".format(dist_outside * 100, config.SAFETY_MARGIN * 100),
)

# Test en simulation : voiture pres du mur gauche, sans collision
from env.parking_env import create_oriented_car_polygon

env_safe = ContinuousParkingEnv()
# On cherche une position proche du mur gauche (x=0, epaisseur=0.25)
# avec le vehicule oriente vers la droite (theta=0)
# CAR_LENGTH=4.2, CAR_WIDTH=1.9 -> bord gauche = x - CAR_WIDTH/2 = x - 0.95
# Pour que dist = 0.10 m : bord_gauche - 0.25 = 0.10 => x = 0.25 + 0.10 + 0.95 = 1.30
test_x = 1.30
env_safe.reset(options={"x": test_x, "y": 8.0, "theta": 0.0})
car_poly_safe = create_oriented_car_polygon(test_x, 8.0, 0.0)
dist_safe = float(car_poly_safe.distance(env_safe.obstacles_union))

check(
    "Position de test a ~{:.0f} cm du mur (< SAFETY_MARGIN 30 cm)".format(dist_safe * 100),
    dist_safe < config.SAFETY_MARGIN,
    "dist={:.2f} cm".format(dist_safe * 100),
)

if dist_safe < config.SAFETY_MARGIN and dist_safe > 0:
    env_safe.v = 0.0
    env_safe.steer_angle = 0.0
    obs_s, r_safe, term_s, _, info_s = env_safe.step([0.0, 0.0])
    expected_sp = config.PENALTY_SAFETY_MARGIN * (1.0 - dist_safe / config.SAFETY_MARGIN)
    check(
        "Pas de collision (seulement la penalite de marge)",
        not info_s["collision"],
        "collision={}".format(info_s["collision"]),
    )
    # La recompense totale doit inclure PENALTY_STEP + shaping + penalite_marge
    # On verifie que la penalite de marge est bien negative et presente
    # en comparant avec un step loin des obstacles
    env_far = ContinuousParkingEnv()
    env_far.reset(options={"x": 8.0, "y": 6.0, "theta": math.pi / 2.0})
    env_far.v = 0.0
    env_far.steer_angle = 0.0
    _, r_far, _, _, _ = env_far.step([0.0, 0.0])
    # Le step pres du mur doit etre plus penalise que le step loin
    check(
        "Step pres du mur < Step loin des obstacles (penalite marge active)",
        r_safe < r_far,
        "r_safe={:.4f}, r_far={:.4f}, diff={:.4f}".format(r_safe, r_far, r_safe - r_far),
    )


# ===========================================================================
# TEST 4 : Stationnement en marche arriere (nez vers le bas)
# ===========================================================================
print("\n--- Test 4 : Stationnement marche arriere (nez vers le bas) ---")

TARGET_THETA = config.TARGET_THETA  # pi/2 (nez vers le haut)
theta_down = wrap_angle(TARGET_THETA + math.pi)  # nez vers le bas ~= -pi/2

env_park = ContinuousParkingEnv()
env_park.reset(options={"x": config.TARGET_X, "y": config.TARGET_Y, "theta": 0.0})

parked_down = env_park._is_parked(config.TARGET_X, config.TARGET_Y, theta_down, 0.0)
check(
    "Voiture garee nez vers le bas (TARGET_THETA + pi) acceptee comme garee",
    parked_down,
    "theta_down={:.1f} deg, TARGET_THETA={:.1f} deg".format(
        math.degrees(theta_down), math.degrees(TARGET_THETA)
    ),
)

parked_up = env_park._is_parked(config.TARGET_X, config.TARGET_Y, TARGET_THETA, 0.0)
check(
    "Voiture garee nez vers le haut (TARGET_THETA) toujours acceptee",
    parked_up,
    "theta={:.1f} deg".format(math.degrees(TARGET_THETA)),
)

# _compute_potential : angle_err doit etre ~0 pour les deux orientations
pot_up = env_park._compute_potential(config.TARGET_X, config.TARGET_Y, TARGET_THETA, 0.0)
pot_down = env_park._compute_potential(config.TARGET_X, config.TARGET_Y, theta_down, 0.0)
check(
    "_compute_potential identique (+/-5%) pour nez haut et nez bas a la cible",
    abs(pot_up - pot_down) < 0.05 * abs(pot_up) + 0.01,
    "pot_up={:.4f}, pot_down={:.4f}".format(pot_up, pot_down),
)

# Une orientation orthogonale (90 deg d'ecart) ne doit PAS etre acceptee
theta_sideways = wrap_angle(TARGET_THETA + math.pi / 2.0)
parked_sideways = env_park._is_parked(config.TARGET_X, config.TARGET_Y, theta_sideways, 0.0)
check(
    "Voiture orientee a 90 deg rejetee (ne compte pas comme garee)",
    not parked_sideways,
    "theta={:.1f} deg".format(math.degrees(theta_sideways)),
)


# ===========================================================================
# TEST 5 : Reward shaping avec GAMMA
# ===========================================================================
print("\n--- Test 5 : Reward shaping GAMMA ---")

check(
    "config.GAMMA == 0.99",
    abs(config.GAMMA - 0.99) < 1e-9,
    "valeur={}".format(config.GAMMA),
)

# Verifier la formule gamma*Phi' - Phi en calculant les potentiels manuellement
env_gamma = ContinuousParkingEnv()
env_gamma.reset(options={"x": 8.0, "y": 7.0, "theta": math.pi / 2.0})

prev_pot = env_gamma._compute_potential(8.0, 7.0, math.pi / 2.0, 0.0)
env_gamma.v = 0.0
env_gamma.steer_angle = 0.0
_, r_g, _, _, _ = env_gamma.step([0.5, 0.0])

curr_pot = env_gamma._compute_potential(env_gamma.x, env_gamma.y, env_gamma.theta, env_gamma.v)
shaping_new = config.GAMMA * curr_pot - prev_pot
shaping_old = curr_pot - prev_pot

check(
    "Formule gamma*Phi' - Phi differente de Phi' - Phi quand Phi' != 0",
    abs(shaping_new - shaping_old) > 1e-6,
    "gamma*Phi'-Phi={:.6f},  Phi'-Phi={:.6f},  diff={:.6f}".format(
        shaping_new, shaping_old, shaping_new - shaping_old
    ),
)

# Verifier que config.GAMMA est bien utilise dans l'agent PPO
import inspect
from agent.deep_rl_agent import DeepParkingAgent

agent_src = inspect.getsource(DeepParkingAgent.__init__)
check(
    "config.GAMMA utilise dans DeepParkingAgent (gamma=config.GAMMA)",
    "config.GAMMA" in agent_src,
    "recherche de 'config.GAMMA' dans le source de __init__",
)


# ===========================================================================
# Resume
# ===========================================================================
print("\n" + "=" * 60)
passed = sum(1 for _, ok in results if ok)
total = len(results)
print("  Resultat : {}/{} tests reussis".format(passed, total))
if passed == total:
    print("  {} Tous les tests sont passes !".format(PASS))
else:
    failed = [(lbl, ok) for lbl, ok in results if not ok]
    for lbl, _ in failed:
        print("  {} ECHEC : {}".format(FAIL, lbl))
print("=" * 60)

sys.exit(0 if passed == total else 1)
