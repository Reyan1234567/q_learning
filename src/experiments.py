import json
import os
from datetime import datetime
import re
import numpy as np
import matplotlib.pyplot as plt
from agent import DynaQAgent, GridAgent, SarsaAgent
from env import GridWorld, actions
from eval import evaluate
from random_agent import RandomAgent
from train import train, train_sarsa
from visualize import visualize

seed_list=[i for i in range(10)]
def smooth(data, window=25):
    return np.convolve(data, np.ones(window)*1/window, mode='valid')

def evaluate_agent(world: GridWorld, agent: GridAgent | RandomAgent, episodes: int):
    success_count, total_return, hazard_hit, successful_steps = 0, 0.0, 0, 0
    for _ in range(episodes):
        res = evaluate(world, agent)
        success_count += res["goal_reached"]
        total_return += res["return"]
        hazard_hit += res["hazard_hit"]
        successful_steps+= res["successful_steps"]

    # print(successful_steps/success_count)
    # print(hazard_hit/episodes)
    return success_count, total_return / episodes, hazard_hit / episodes , None if success_count==0 else successful_steps / success_count

def get_mean(entries):
    return 0 if len(entries)==0 else sum(entries)/len(entries)

def summarize_metrics(metrics: dict[str, list[float]]):
    summary = {}
    for name, values in metrics.items():
        mean = get_mean(values)
        summary[f"average_{name}_per_seed"] = mean
    return summary


def experiment(alpha: float, gamma:float, epsilon:float, epsilon_decay:float, min_epsilon:float, episodes:int, train_episodes:int, normal_agent:bool=True, algorithm:str='q_learning', world_kwargs:dict={}, planning_steps:int=0):
    success_count, total_return, hazard_hit, successful_steps = [], [], [], []
    # 10x1000
    episode_seed=[]
    step_seed=[]
    return_agent=None
    return_world=None
    for i in seed_list:
        epsds=[]
        steps=[]
        world=GridWorld(**(world_kwargs)or{})
        if not normal_agent:
            agent = RandomAgent(actions=list(actions), seed=i)
        elif algorithm == "sarsa":
            agent = SarsaAgent(actions=list(actions), epsilon=epsilon, alpha=alpha, gamma=gamma, epsilon_decay=epsilon_decay, min_epsilon=min_epsilon, seed=i)
        elif algorithm=="dyna_q":
            agent=DynaQAgent(actions=list(actions), epsilon=epsilon, alpha=alpha, gamma=gamma, epsilon_decay=epsilon_decay, min_epsilon=min_epsilon, seed=i, planning_steps=planning_steps)
        else:
            agent = GridAgent(actions=list(actions), epsilon=epsilon, alpha=alpha, gamma=gamma, epsilon_decay=epsilon_decay, min_epsilon=min_epsilon, seed=i)

        train_fn = train_sarsa if algorithm == "sarsa" else train
        if normal_agent:
            for _ in range(train_episodes):
                train_result=train_fn(world, agent, True)  # pyright: ignore[reportArgumentType]
                epsds.append(train_result["total_rewards"])
                steps.append(train_result["total_steps"])
            if return_agent is None:
                return_agent = agent
            if return_world is None:
                return_world = world
        episode_seed.append(epsds)
        step_seed.append(steps)
        agent_success, agent_return, agent_hazard, success_steps= evaluate_agent(world, agent, episodes)
        success_count.append(agent_success)
        total_return.append(agent_return)
        hazard_hit.append(agent_hazard)
        if success_steps is not None:
            successful_steps.append(success_steps)
    e_s = np.array(episode_seed)
    s_s = np.array(step_seed)
    summary=summarize_metrics({
            "success_count": success_count,
            "total_return": total_return,
            "hazard_hit": hazard_hit,
            "successful_steps": successful_steps,
        })
    summary['success_rate']=f"{int(sum(success_count))}/{len(seed_list)*episodes}"
        
    if e_s.ndim == 2 and e_s.shape[1] > 0:
        last_n = min(100, e_s.shape[1])
        summary["online_last100_return"] = float(np.mean(e_s[:, -last_n:]))
    print("summary", json.dumps(summary, indent=2))
    return (summary, e_s, s_s, return_agent, return_world)
    

def plot_baseline(baseline, save_path: str|None=None):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.5))
    for ax, matrix, title, ylabel in [
        (ax1, baseline[1], "Mean Reward", "Smoothed Mean Return"),
        (ax2, baseline[2], "Mean Steps", "Smoothed Mean Steps"),
    ]:
        mean = smooth(np.mean(matrix, axis=0))
        ax.plot(mean, color="navy")
        ax.set_title(title)
        ax.set_xlabel("Episode")
        ax.set_ylabel(ylabel)

    if save_path is not None:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.show()
    return fig


def plot_ablations(baseline, alpha_runs, gamma_runs, decay_runs, save_path: str|None=None):
    fig, axes = plt.subplots(1, 3, figsize=(18, 4.5), sharey=True)
    panels = [
        ("Alpha Sweep", [("alpha = 0.02", alpha_runs[0]), ("alpha = 0.5", alpha_runs[1]), ("alpha = 0.1 (baseline)", baseline)]),
        ("Gamma Sweep", [("gamma = 0.5", gamma_runs[0]), ("gamma = 0.99", gamma_runs[1]), ("gamma = 0.9 (baseline)", baseline)]),
        ("Epsilon Decay Sweep", [("decay = 0.95", decay_runs[0]), ("decay = 0.999", decay_runs[1]), ("decay = 0.99 (baseline)", baseline)]),
    ]
    for ax, (title, curves) in zip(axes, panels):
        for label, run in curves:
            y = smooth(np.mean(run[1], axis=0))
            ax.plot(range(25, 25 + len(y)), y, label=label)
        ax.set_title(title)
        ax.set_xlabel("Episode")
        ax.grid(True, alpha=0.3)
        ax.legend()
    axes[0].set_ylabel("Smoothed Mean Episode Return")

    if save_path is not None:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.show()
    return fig

def plot_comparison(runs: list[tuple[str, tuple]], title: str, save_path: str|None=None, ylim=None):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for label, run in runs:
        y = smooth(np.mean(run[1], axis=0))
        ax.plot(range(25, 25 + len(y)), y, label=label)
    ax.set_title(title)
    ax.set_xlabel("Episode")
    ax.set_ylabel("Smoothed Mean Episode Return")
    if ylim:
        ax.set_ylim(ylim)
    ax.grid(True, alpha=0.3)
    ax.legend()
    if save_path is not None:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.show()
    return fig

# if __name__=="__main__":
#     print("Random agent")
#     print(f"{"="*30}")
#     _random_agent=experiment(0.1, 0.9, 1, 0.99, 0.05, 100, 500, False)[0]
#     print("Baseline")
#     print(f"{"="*30}")
#     baseline=experiment(0.1, 0.9, 1, 0.99, 0.05, 100, 500, True)
#     print("Alpha sweep")
#     print(f"{"="*30}")
#     alpha_002=experiment(0.02, 0.9, 1, 0.99, 0.05, 100, 500, True)
#     alpha_05=experiment(0.5, 0.9, 1, 0.99, 0.05, 100, 500, True)
#     print("Gamma sweep")
#     print(f"{"="*30}")
#     gamma_05=experiment(0.1, 0.5, 1, 0.99, 0.05, 100, 500, True)
#     gamma_099=experiment(0.1, 0.99, 1, 0.99, 0.05, 100, 500, True)
#     print("epsilon decay sweep")
#     print(f"{"="*30}")
#     epsilon_decay_095=experiment(0.1, 0.9, 1, 0.95, 0.05, 100, 500, True)
#     epsilon_decay_0999=experiment(0.1, 0.9, 1, 0.999, 0.05, 100, 500, True)

#     timestamp = re.sub(r"[^a-zA-z0-9]", "_", str(datetime.now()))
#     out_dir = f"image_results/{timestamp}"
#     os.makedirs(out_dir, exist_ok=True)
#     plot_baseline(baseline, f"{out_dir}/baseline.png")
#     plot_ablations(
#         baseline,
#         (alpha_002, alpha_05),
#         (gamma_05, gamma_099),
#         (epsilon_decay_095, epsilon_decay_0999),
#         f"{out_dir}/ablations.png",
#     )
#     print("training episode sweep")
#     print(f"{"="*30}")
#     experiment(0.1, 0.9, 1, 0.99, 0.05, 100, 100, True)[0]
#     experiment(0.1, 0.9, 1, 0.99, 0.05, 100, 300, True)[0]
#     experiment(0.1, 0.9, 1, 0.99, 0.05, 100, 400, True)[0]

#     cliff_cfg = {
#         "max_length": (4, 12),
#         "start_cell": (3, 0),
#         "goal_cell": (3, 11),
#         "wall_cells": set(),
#         "hazard_cells": set(),
#         "cliff_cells": {(3, c) for c in range(1, 11)},
#         "max_steps": 500,
#         "goal_reward": -1.0,
#     }

#     print("q_cliff vs sarsa_cliff")
#     print(f"{"="*30}")
#     q_cliff = experiment(0.5, 1.0, 0.1, 1.0, 0.1, 10, 500, True, "q_learning", world_kwargs=cliff_cfg)
#     sarsa_cliff = experiment(0.5, 1.0, 0.1, 1.0, 0.1, 10, 500, True, "sarsa", world_kwargs=cliff_cfg)
#     plot_comparison(
#         [("Q-Learning", q_cliff), ("SARSA", sarsa_cliff)],
#         "Cliff Walking: Online Training Return (ε = 0.1)",
#         f"{out_dir}/cliff_curves.png",
#         ylim=(-110, 0),
#     )
#     print(f"{"="*30}")
#     if q_cliff[4] and q_cliff[3] and isinstance(q_cliff[3], GridAgent|SarsaAgent):
#         visualize(q_cliff[4], q_cliff[3], "Q-cliff", f"{out_dir}/q_cliff.png")
#     if sarsa_cliff[4] and sarsa_cliff[3] and isinstance(sarsa_cliff[3], GridAgent|SarsaAgent):
#         visualize(sarsa_cliff[4], sarsa_cliff[3], "SARSA-cliff", f"{out_dir}/sarsa_cliff.png")
    
    # print(json.dumps(result_array, indent=4))
    
    