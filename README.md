# Tabular Q-Learning in GridWorld

## Files

- src/env.py - GridWorld environment (10x10 default, plus Cliff Walking and maze layouts)
- src/agent.py - GridAgent (Q-learning), SarsaAgent, and DynaQAgent
- src/random_agent.py - Uniform random baseline
- src/train.py - Training loops for Q-learning, Dyna-Q, and SARSA
- src/eval.py - Greedy evaluation (explore=False)
- src/experiments.py - Multi-seed runs, parameter sweeps, and plot generation
- src/visualize.py - Value heatmaps, greedy policy arrows, and route plots
- final.ipynb - Notebook with experiments, tables, and plots
- REPORT.md - Summary of setup, results, and takeaways

## How It Works

### GridWorld (src/env.py)

Default grid is 10x10, starting at (0, 0) with goal (9, 9):

```
| S  .  .  .  .  .  .  .  .  . |
| .  .  .  .  .  H  .  .  .  . |
| .  .  .  W  .  .  .  .  .  . |
| .  .  .  W  .  .  .  .  .  . |
| .  .  .  W  .  .  .  H  .  . |
| .  .  .  .  H  .  .  .  .  . |
| .  .  .  .  .  .  W  .  .  . |
| .  .  H  .  .  .  W  .  .  . |
| .  .  .  .  .  .  .  H  .  . |
| .  .  .  .  .  .  .  .  .  G |
```

- Actions: UP, DOWN, LEFT, RIGHT.
- Obstacles: walls {(2, 3), (3, 3), (4, 3), (6, 6), (7, 6)}, hazards {(1, 5), (4, 7), (5, 4), (7, 2), (8, 7)}, and optional cliffs.
- Moving into a wall or out of bounds leaves the agent in place and still counts as a step.
- Rewards (10x10 default): +25.0 goal, -10.0 hazard, -1.0 per step (-100.0 for cliffs when enabled, which also send the agent back to start).
- Episodes end on reaching the goal or hitting max_steps (100 by default).

Two additional layouts are built on the same GridWorld class via world_kwargs:

- **Cliff Walking (4x12)** (final.ipynb): start (3, 0), goal (3, 11), cliff along (3, 1..10) with -100.0 reward + reset to start, goal_reward = -1.0, max_steps = 500.
- **Maze (12x12)** (final.ipynb): start (0, 0), goal (11, 11), internal wall barriers at columns 3 (rows 0..8), 7 (rows 3..11), and row 6 (cols 8..10), goal_reward = 100.0, max_steps = 300.

### Agents & Training (src/agent.py, src/train.py)

GridAgent stores Q(s, a) in a dict mapping (row, col) to {action: value}, initialized to 0.0 on first visit. Ties in greedy selection are broken uniformly at random.

After each transition (s, a, r, s'):

```
target = r                                   if reached_goal
target = r + gamma * max_a' Q(s', a')        otherwise
Q(s, a) += alpha * (target - Q(s, a))
```

Timeouts (max_steps) still bootstrap from s' instead of treating the step limit as terminal.

SarsaAgent swaps the max for the actual next action Q(s', a') (on-policy), and DynaQAgent caches transitions in a model to run planning_steps simulated updates per real step.

Each training episode resets the grid, runs up to max_steps transitions using epsilon-greedy selection (random.Random(seed)), updates Q after every step, and decays epsilon once at the end via max(eps_min, eps * decay). Evaluation runs greedily with explore=False and no Q-table updates.

### Default Settings (10x10)

| Parameter | Value |
| :--- | :--- |
| alpha | 0.1 |
| gamma | 0.9 |
| epsilon | 1.0 -> 0.05 (decay = 0.99) |
| train_episodes | 500 |
| max_steps | 100 |
| eval_episodes | 100 |
| seeds | 0..9 (10 seeds) |

## Running

Requires Python >= 3.13 (numpy, matplotlib, seaborn, pandas).

With uv:

```
uv sync
```

Then run final.ipynb.
