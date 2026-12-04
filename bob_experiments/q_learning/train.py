"""
bob_experiments/q_learning/train.py
Script d'entraînement Q-Learning avec 3 itérations d'hyperparamètres.

Usage :
    python bob_experiments/q_learning/train.py
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))

import numpy as np
import pandas as pd
import json
import time

from q_learning.agent import QLearningAgent
from shared_env import make_continuous_env, N_STATES, N_ACTIONS

# Répertoire de résultats
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results", "q_learning")
os.makedirs(RESULTS_DIR, exist_ok=True)

# ============================================================
# Grille d'hyperparamètres (3 itérations)
# ============================================================
HYPERPARAMS = [
    {
        "run_id": "iter1_baseline",
        "alpha": 0.15,
        "gamma": 0.99,
        "epsilon_start": 1.0,
        "epsilon_end": 0.05,
        "epsilon_decay": 0.995,
        "optimistic_init": 2.0,
        "lr_decay_exp": 0.6,
        "n_episodes": 3000,
        "description": "Baseline : paramètres par défaut",
    },
    {
        "run_id": "iter2_faster_decay",
        "alpha": 0.20,
        "gamma": 0.99,
        "epsilon_start": 1.0,
        "epsilon_end": 0.03,
        "epsilon_decay": 0.992,
        "optimistic_init": 5.0,
        "lr_decay_exp": 0.5,
        "n_episodes": 4000,
        "description": "Décroissance plus rapide de ε, init optimiste ×2.5, lr plus agressif",
    },
    {
        "run_id": "iter3_best",
        "alpha": 0.25,
        "gamma": 0.99,
        "epsilon_start": 1.0,
        "epsilon_end": 0.02,
        "epsilon_decay": 0.990,
        "optimistic_init": 8.0,
        "lr_decay_exp": 0.4,
        "n_episodes": 5000,
        "description": "Optimisation complète : α plus fort, init très optimiste, lr quasi-constant",
    },
]


def run_training(params: dict) -> dict:
    """Lance un entraînement et retourne les métriques."""
    print(f"\n{'='*60}")
    print(f"Q-Learning — {params['run_id']}")
    print(f"Description : {params['description']}")
    print(f"{'='*60}")

    env = make_continuous_env()
    env.reset(seed=42)

    agent = QLearningAgent(
        n_states=N_STATES,
        n_actions=N_ACTIONS,
        alpha=params["alpha"],
        gamma=params["gamma"],
        epsilon_start=params["epsilon_start"],
        epsilon_end=params["epsilon_end"],
        epsilon_decay=params["epsilon_decay"],
        optimistic_init=params["optimistic_init"],
        lr_decay_exp=params["lr_decay_exp"],
    )

    t0 = time.time()
    metrics = agent.train(env, n_episodes=params["n_episodes"], verbose_every=500)
    elapsed = time.time() - t0

    # Évaluation greedy
    eval_env = make_continuous_env()
    eval_env.reset(seed=0)
    eval_metrics = agent.evaluate(eval_env, n_episodes=100)

    print(f"\n--- Résultats évaluation greedy (100 épisodes) ---")
    print(f"  Récompense moyenne : {eval_metrics['mean_reward']:.2f} ± {eval_metrics['std_reward']:.2f}")
    print(f"  Taux de succès     : {eval_metrics['success_rate']:.1%}")
    print(f"  Longueur moyenne   : {eval_metrics['mean_length']:.0f} pas")
    print(f"  Temps d'entraînement : {elapsed:.1f}s")

    # Sauvegarde
    model_path = os.path.join(RESULTS_DIR, f"qtable_{params['run_id']}.pkl")
    agent.save(model_path)

    # Sauvegarde CSV de l'historique
    df = pd.DataFrame({
        "episode": range(1, params["n_episodes"] + 1),
        "reward": metrics["rewards"],
        "length": metrics["lengths"],
        "success": metrics["successes"],
        "epsilon": metrics["epsilons"],
    })
    csv_path = os.path.join(RESULTS_DIR, f"history_{params['run_id']}.csv")
    df.to_csv(csv_path, index=False)

    result = {
        **params,
        **eval_metrics,
        "elapsed_s": elapsed,
        "final_epsilon": agent.epsilon,
    }

    # Sauvegarde JSON des métriques
    json_path = os.path.join(RESULTS_DIR, f"metrics_{params['run_id']}.json")
    with open(json_path, "w") as f:
        json.dump(result, f, indent=2)

    return result


if __name__ == "__main__":
    all_results = []
    for params in HYPERPARAMS:
        result = run_training(params)
        all_results.append(result)

    print(f"\n{'='*60}")
    print("SYNTHÈSE Q-LEARNING")
    print(f"{'='*60}")
    for r in all_results:
        print(f"  {r['run_id']:25s} | succès {r['success_rate']:.1%} | "
              f"reward {r['mean_reward']:7.2f} | {r['elapsed_s']:.0f}s")

    df_summary = pd.DataFrame(all_results)
    df_summary.to_csv(os.path.join(RESULTS_DIR, "summary.csv"), index=False)
    print(f"\nRésultats sauvegardés dans {RESULTS_DIR}/")
