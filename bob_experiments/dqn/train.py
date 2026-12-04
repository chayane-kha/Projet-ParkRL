"""
bob_experiments/dqn/train.py
Script d'entraînement DQN avec 3 itérations d'hyperparamètres.

Usage :
    python bob_experiments/dqn/train.py
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))

import numpy as np
import pandas as pd
import json
import time
import torch

from dqn.agent import DQNAgent
from shared_env import make_continuous_env, N_ACTIONS, OBS_DIM

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results", "dqn")
os.makedirs(RESULTS_DIR, exist_ok=True)

HYPERPARAMS = [
    {
        "run_id": "iter1_dqn_baseline",
        "hidden_sizes": (256, 256),
        "learning_rate": 1e-3,
        "epsilon_decay_steps": 20_000,
        "epsilon_end": 0.05,
        "batch_size": 64,
        "buffer_size": 30_000,
        "target_update": 500,
        "tau": 0.005,
        "double_dqn": True,
        "use_layer_norm": False,
        "n_episodes": 400,
        "description": "DQN Double baseline",
    },
    {
        "run_id": "iter2_dqn_larger",
        "hidden_sizes": (512, 256, 128),
        "learning_rate": 5e-4,
        "epsilon_decay_steps": 30_000,
        "epsilon_end": 0.03,
        "batch_size": 128,
        "buffer_size": 50_000,
        "target_update": 1000,
        "tau": 0.001,
        "double_dqn": True,
        "use_layer_norm": True,
        "n_episodes": 600,
        "description": "Réseau plus profond + LayerNorm + LR réduit",
    },
    {
        "run_id": "iter3_dqn_tuned",
        "hidden_sizes": (512, 512),
        "learning_rate": 3e-4,
        "epsilon_decay_steps": 40_000,
        "epsilon_end": 0.02,
        "batch_size": 256,
        "buffer_size": 80_000,
        "target_update": 2000,
        "tau": 0.0,  # mise à jour dure toutes les 2000 steps
        "double_dqn": True,
        "use_layer_norm": True,
        "n_episodes": 800,
        "description": "Réseau large, batch large, mise à jour dure cible, plus d'épisodes",
    },
]


def run_training(params: dict) -> dict:
    print(f"\n{'='*60}")
    print(f"DQN — {params['run_id']}")
    print(f"Description : {params['description']}")
    print(f"{'='*60}")

    env = make_continuous_env()
    env.reset(seed=42)

    agent = DQNAgent(
        obs_dim=OBS_DIM,
        n_actions=N_ACTIONS,
        hidden_sizes=tuple(params["hidden_sizes"]),
        learning_rate=params["learning_rate"],
        epsilon_decay_steps=params["epsilon_decay_steps"],
        epsilon_end=params["epsilon_end"],
        batch_size=params["batch_size"],
        buffer_size=params["buffer_size"],
        target_update=params["target_update"],
        tau=params["tau"],
        double_dqn=params["double_dqn"],
        use_layer_norm=params["use_layer_norm"],
        device="cpu",
    )

    t0 = time.time()
    metrics = agent.train(env, n_episodes=params["n_episodes"], verbose_every=50)
    elapsed = time.time() - t0

    eval_env = make_continuous_env()
    eval_env.reset(seed=0)
    eval_metrics = agent.evaluate(eval_env, n_episodes=50)

    print(f"\n--- Résultats évaluation greedy (50 épisodes) ---")
    print(f"  Récompense moyenne : {eval_metrics['mean_reward']:.2f} ± {eval_metrics['std_reward']:.2f}")
    print(f"  Taux de succès     : {eval_metrics['success_rate']:.1%}")
    print(f"  Longueur moyenne   : {eval_metrics['mean_length']:.0f} pas")
    print(f"  Temps d'entraînement : {elapsed:.1f}s")

    model_path = os.path.join(RESULTS_DIR, f"dqn_{params['run_id']}.pt")
    agent.save(model_path)

    df = pd.DataFrame({
        "episode": range(1, params["n_episodes"] + 1),
        "reward": metrics["rewards"],
        "success": metrics["successes"],
    })
    df.to_csv(os.path.join(RESULTS_DIR, f"history_{params['run_id']}.csv"), index=False)

    result = {**params, **eval_metrics, "elapsed_s": elapsed, "hidden_sizes": str(params["hidden_sizes"])}
    with open(os.path.join(RESULTS_DIR, f"metrics_{params['run_id']}.json"), "w") as f:
        json.dump(result, f, indent=2)
    return result


if __name__ == "__main__":
    all_results = []
    for params in HYPERPARAMS:
        result = run_training(params)
        all_results.append(result)

    print(f"\n{'='*60}")
    print("SYNTHÈSE DQN")
    print(f"{'='*60}")
    for r in all_results:
        print(f"  {r['run_id']:25s} | succès {r['success_rate']:.1%} | "
              f"reward {r['mean_reward']:7.2f} | {r['elapsed_s']:.0f}s")

    pd.DataFrame(all_results).to_csv(os.path.join(RESULTS_DIR, "summary.csv"), index=False)
    print(f"\nRésultats sauvegardés dans {RESULTS_DIR}/")
