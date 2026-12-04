"""
bob_experiments/ppo/train.py
Script d'entraînement PPO from scratch avec 3 itérations d'hyperparamètres.

Usage :
    python bob_experiments/ppo/train.py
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

from ppo.agent import PPOAgent
from shared_env import make_continuous_env

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results", "ppo")
os.makedirs(RESULTS_DIR, exist_ok=True)

HYPERPARAMS = [
    {
        "run_id": "iter1_ppo_baseline",
        "hidden": (128, 128),
        "learning_rate": 3e-4,
        "gamma": 0.99,
        "gae_lambda": 0.95,
        "clip_eps": 0.2,
        "ent_coef": 0.01,
        "vf_coef": 0.5,
        "n_steps": 2048,
        "n_epochs": 10,
        "batch_size": 128,
        "max_grad_norm": 0.5,
        "log_std_init": -0.4,
        "shared_backbone": False,
        "total_steps": 100_000,
        "description": "PPO baseline : architecture standard",
    },
    {
        "run_id": "iter2_ppo_deeper",
        "hidden": (256, 256),
        "learning_rate": 2e-4,
        "gamma": 0.99,
        "gae_lambda": 0.97,
        "clip_eps": 0.15,
        "ent_coef": 0.005,
        "vf_coef": 0.5,
        "n_steps": 2048,
        "n_epochs": 15,
        "batch_size": 256,
        "max_grad_norm": 0.5,
        "log_std_init": -0.6,
        "shared_backbone": False,
        "total_steps": 200_000,
        "description": "Réseau plus large, GAE lambda plus haut, entropie réduite",
    },
    {
        "run_id": "iter3_ppo_best",
        "hidden": (256, 256),
        "learning_rate": 1.5e-4,
        "gamma": 0.99,
        "gae_lambda": 0.97,
        "clip_eps": 0.1,
        "ent_coef": 0.0,
        "vf_coef": 0.5,
        "n_steps": 4096,
        "n_epochs": 20,
        "batch_size": 256,
        "max_grad_norm": 0.5,
        "log_std_init": -0.4,
        "shared_backbone": False,
        "total_steps": 300_000,
        "description": "Meilleur config : rollout long, beaucoup d'époques, clip agressif",
    },
]


def run_training(params: dict) -> dict:
    print(f"\n{'='*60}")
    print(f"PPO (scratch) — {params['run_id']}")
    print(f"Description : {params['description']}")
    print(f"{'='*60}")

    env = make_continuous_env()
    env.reset(seed=42)

    agent = PPOAgent(
        hidden=tuple(params["hidden"]),
        learning_rate=params["learning_rate"],
        gamma=params["gamma"],
        gae_lambda=params["gae_lambda"],
        clip_eps=params["clip_eps"],
        ent_coef=params["ent_coef"],
        vf_coef=params["vf_coef"],
        n_steps=params["n_steps"],
        n_epochs=params["n_epochs"],
        batch_size=params["batch_size"],
        max_grad_norm=params["max_grad_norm"],
        log_std_init=params["log_std_init"],
        shared_backbone=params["shared_backbone"],
        device="cpu",
    )

    t0 = time.time()
    metrics = agent.train(env, total_steps=params["total_steps"], verbose_every=20_000)
    elapsed = time.time() - t0

    eval_env = make_continuous_env()
    eval_env.reset(seed=0)
    eval_metrics = agent.evaluate(eval_env, n_episodes=50)

    print(f"\n--- Résultats évaluation (50 épisodes) ---")
    print(f"  Récompense moyenne : {eval_metrics['mean_reward']:.2f} ± {eval_metrics['std_reward']:.2f}")
    print(f"  Taux de succès     : {eval_metrics['success_rate']:.1%}")
    print(f"  Longueur moyenne   : {eval_metrics['mean_length']:.0f} pas")
    print(f"  Temps d'entraînement : {elapsed:.1f}s")

    model_path = os.path.join(RESULTS_DIR, f"ppo_{params['run_id']}.pt")
    agent.save(model_path)

    n = len(metrics["rewards"])
    df = pd.DataFrame({
        "episode": range(1, n + 1),
        "reward": metrics["rewards"],
        "success": metrics["successes"],
    })
    df.to_csv(os.path.join(RESULTS_DIR, f"history_{params['run_id']}.csv"), index=False)

    result = {**params, **eval_metrics, "elapsed_s": elapsed, "hidden": str(params["hidden"])}
    with open(os.path.join(RESULTS_DIR, f"metrics_{params['run_id']}.json"), "w") as f:
        json.dump(result, f, indent=2)
    return result


if __name__ == "__main__":
    all_results = []
    for params in HYPERPARAMS:
        result = run_training(params)
        all_results.append(result)

    print(f"\n{'='*60}")
    print("SYNTHÈSE PPO from scratch")
    print(f"{'='*60}")
    for r in all_results:
        print(f"  {r['run_id']:25s} | succès {r['success_rate']:.1%} | "
              f"reward {r['mean_reward']:7.2f} | {r['elapsed_s']:.0f}s")

    pd.DataFrame(all_results).to_csv(os.path.join(RESULTS_DIR, "summary.csv"), index=False)
    print(f"\nRésultats sauvegardés dans {RESULTS_DIR}/")
