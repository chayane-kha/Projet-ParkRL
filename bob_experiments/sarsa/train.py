"""
bob_experiments/sarsa/train.py
Script d'entraînement SARSA avec 3 itérations.

Usage :
    python bob_experiments/sarsa/train.py
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))

import numpy as np
import pandas as pd
import json
import time

from sarsa.agent import SARSAAgent
from shared_env import make_continuous_env, N_STATES, N_ACTIONS

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results", "sarsa")
os.makedirs(RESULTS_DIR, exist_ok=True)

HYPERPARAMS = [
    {
        "run_id": "iter1_sarsa_baseline",
        "mode": "sarsa",
        "alpha": 0.15,
        "epsilon_decay": 0.994,
        "epsilon_end": 0.05,
        "n_episodes": 3000,
        "description": "SARSA standard, baseline",
    },
    {
        "run_id": "iter2_expected_sarsa",
        "mode": "expected",
        "alpha": 0.20,
        "epsilon_decay": 0.993,
        "epsilon_end": 0.03,
        "n_episodes": 4000,
        "description": "Expected SARSA : variance réduite, convergence plus rapide",
    },
    {
        "run_id": "iter3_expected_tuned",
        "mode": "expected",
        "alpha": 0.25,
        "epsilon_decay": 0.991,
        "epsilon_end": 0.02,
        "n_episodes": 5000,
        "description": "Expected SARSA finement réglé : meilleur compromis exploitation/exploration",
    },
]


def run_training(params: dict) -> dict:
    print(f"\n{'='*60}")
    print(f"SARSA — {params['run_id']}")
    print(f"Description : {params['description']}")
    print(f"{'='*60}")

    env = make_continuous_env()
    env.reset(seed=42)

    agent = SARSAAgent(
        n_states=N_STATES,
        n_actions=N_ACTIONS,
        alpha=params["alpha"],
        epsilon_end=params["epsilon_end"],
        epsilon_decay=params["epsilon_decay"],
        mode=params["mode"],
    )

    t0 = time.time()
    metrics = agent.train(env, n_episodes=params["n_episodes"], verbose_every=500)
    elapsed = time.time() - t0

    eval_env = make_continuous_env()
    eval_env.reset(seed=0)
    eval_metrics = agent.evaluate(eval_env, n_episodes=100)

    print(f"\n--- Résultats évaluation greedy (100 épisodes) ---")
    print(f"  Récompense moyenne : {eval_metrics['mean_reward']:.2f} ± {eval_metrics['std_reward']:.2f}")
    print(f"  Taux de succès     : {eval_metrics['success_rate']:.1%}")
    print(f"  Longueur moyenne   : {eval_metrics['mean_length']:.0f} pas")
    print(f"  Temps d'entraînement : {elapsed:.1f}s")

    model_path = os.path.join(RESULTS_DIR, f"qtable_{params['run_id']}.pkl")
    agent.save(model_path)

    df = pd.DataFrame({
        "episode": range(1, params["n_episodes"] + 1),
        "reward": metrics["rewards"],
        "length": metrics["lengths"],
        "success": metrics["successes"],
        "epsilon": metrics["epsilons"],
    })
    df.to_csv(os.path.join(RESULTS_DIR, f"history_{params['run_id']}.csv"), index=False)

    result = {**params, **eval_metrics, "elapsed_s": elapsed}
    with open(os.path.join(RESULTS_DIR, f"metrics_{params['run_id']}.json"), "w") as f:
        json.dump(result, f, indent=2)
    return result


if __name__ == "__main__":
    all_results = []
    for params in HYPERPARAMS:
        result = run_training(params)
        all_results.append(result)

    print(f"\n{'='*60}")
    print("SYNTHÈSE SARSA")
    print(f"{'='*60}")
    for r in all_results:
        print(f"  {r['run_id']:30s} | succès {r['success_rate']:.1%} | "
              f"reward {r['mean_reward']:7.2f} | {r['elapsed_s']:.0f}s")

    pd.DataFrame(all_results).to_csv(os.path.join(RESULTS_DIR, "summary.csv"), index=False)
    print(f"\nRésultats sauvegardés dans {RESULTS_DIR}/")
