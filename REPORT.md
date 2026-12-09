# GridWorld RL Report

### Setup

The main environment is a 10x10 deterministic grid:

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

- Start is at (0, 0) and goal is at (9, 9).
- Walls W: (2,3), (3,3), (4,3), (6,6), (7,6). Moving into a wall or border just keeps the agent in the same cell (still counts as a step).
- Hazards H: (1,5), (4,7), (5,4), (7,2), (8,7). Stepping on one gives -10, though you can still walk through it.
- Normal step reward is -1, goal reward is +25. Shortest path is 18 steps, so max possible return is 17 * (-1) + 25 = 8.0.
- Episodes cap out at max_steps = 100 (only reaching the goal counts as terminated).

GridAgent stores Q-values in a dictionary (starting at 0.0 for unseen states) and updates with standard Q-learning:

```python
target = r if reached_goal else r + gamma * max(Q(s'))
Q(s, a) += alpha * (target - Q(s, a))
```

During training it picks actions using epsilon-greedy (eps decays by eps * decay each episode down to 0.05). Everything is run across 10 seeds (0..9) and evaluated for 100 greedy episodes (explore=False) per seed:

- Baseline Q-learning: alpha=0.1, gamma=0.9, eps from 1.0 to 0.05 (decay=0.99), 500 train episodes.
- Parameter sweeps (changing one value at a time): alpha (0.02, 0.5), gamma (0.5, 0.99), decay (0.95, 0.999), and train_episodes (100, 300, 400).
- Random baseline: RandomAgent picking uniformly from the 4 actions (100 eval episodes x 10 seeds).
- Cliff Walking (4x12): Q-learning vs SARSA, cliff -100 (teleports back to start), goal -1, max_steps=500, fixed eps=0.1, alpha=0.5, gamma=1.0, 500 train / 10 eval episodes x 10 seeds.
- 12x12 Maze: Q-learning vs Dyna-Q (n=5 and n=25 planning steps), goal +100, max_steps=300, alpha=0.1, gamma=0.95, fixed eps=0.1, 200 train / 10 eval episodes x 10 seeds.

### Results

#### 10x10 GridWorld

| Run | Success | Avg Eval Return | Avg Steps | Avg Hazards | Online Last-100 Return |
| --- | --- | --- | --- | --- | --- |
| Random baseline | 4.3% (43/1000) | -127.94 | 77.06 | 3.34 | - |
| Baseline (alpha=0.1, gamma=0.9, decay=0.99, ep=500) | 100% (1000/1000) | 8.0 | 18.0 | 0 | 6.71 |
| alpha = 0.02 | 0% (0/1000) | -100.0 | - | 0 | -36.95 |
| alpha = 0.5 | 100% (1000/1000) | 8.0 | 18.0 | 0 | 6.53 |
| gamma = 0.5 | 10% (100/1000) | -89.2 | 18.0 | 0 | -1.66 |
| gamma = 0.99 | 100% (1000/1000) | 8.0 | 18.0 | 0 | 6.57 |
| decay = 0.95 | 100% (1000/1000) | 8.0 | 18.0 | 0 | 6.54 |
| decay = 0.999 | 100% (1000/1000) | 8.0 | 18.0 | 0 | -39.17 |
| train_episodes = 100 | 0% (0/1000) | -100.0 | - | 0 | -99.89 |
| train_episodes = 300 | 10% (100/1000) | -89.2 | 18.0 | 0 | -3.89 |
| train_episodes = 400 | 90% (900/1000) | -2.8 | 18.0 | 0 | 4.28 |

![Baseline Learning Curves](image_results/nb_baseline.png)

![Hyperparameter Ablations](image_results/nb_ablations.png)

![Learned Value and Policy Heatmap](image_results/nb_heatmap.png)

Notes from the 10x10 runs:
- The baseline Q-learning agent solves all 1000 eval episodes in 18 steps with 0 hazard hits (+8.0 return), compared to 4.3% and -127.94 for the random agent. On seed 0 it takes the bottom-left corridor around the walls and hazards down to (9, 9).
- Setting alpha=0.02 (0%) or gamma=0.5 (10%) doesn't give the Q-values enough time/range to reach back to (0, 0) in 500 episodes.
- Training length makes a clear jump: 0% at 100 episodes, 10% at 300, 90% at 400, and 100% at 500.
- decay=0.999 still gets 100% during greedy eval, but because eps is still high (~0.61) by episode 500 it keeps hitting hazards during training (-39.17 online last-100 return).

#### Cliff Walking & 12x12 Maze

| Experiment / Agent | Eval Success | Avg Eval Return | Avg Steps | Online Last-100 Return |
| --- | --- | --- | --- | --- |
| Cliff Walking: Q-Learning | 100/100 (100%) | -13.0 | 13.0 | -51.21 |
| Cliff Walking: SARSA | 90/100 (90%) | -65.3 | 17.0 | -27.69 |
| 12x12 Maze: Q-Learning (n = 0) | 0/100 (0%) | -300.0 | - | -54.20 |
| 12x12 Maze: Dyna-Q (n = 5) | 100/100 (100%) | 64.6 | 36.4 | 57.37 |
| 12x12 Maze: Dyna-Q (n = 25) | 100/100 (100%) | 64.6 | 36.4 | 60.07 |

![Cliff Walking Online Return](image_results/nb_cliff_curves.png)

![Cliff Walking Grids (Q-Learning vs SARSA)](image_results/nb_cliff_grids.png)

- On Cliff Walking (with fixed eps=0.1), Q-learning finds the shorter 13-step edge path (-13.0 on eval), which makes it fall off the cliff a lot while exploring (-51.21 online). SARSA learns the safer 17-step path further from the cliff (-27.69 online), though one of the 10 seeds didn't finish within 500 episodes under fixed eps=0.1, dropping its eval rate to 90/100 (-65.3 mean return).
- On the 12x12 Maze with 200 training episodes, plain Q-learning (n=0) doesn't solve it at all (0/100) because one update per step is too slow. Dyna-Q replays 5 or 25 past transitions per step and solves all 10 seeds (100/100, 36.4 steps, +64.6 return).

### Limitations
- when I first ran these same settings on a smaller 5x5 grid, there was barely any difference between runs and almost every row scored 100%, so small grids hide hyperparameter effects (we had to move up to 10x10 and 12x12 to actually see separation).
- Q-learning ignores exploration risk because it updates with max Q(s'), so it takes risky paths right next to cliffs/hazards while training. Using SARSA or decaying epsilon helps avoid that.
- 1-step Q-learning propagates rewards too slowly when the grid gets bigger (0/100 on the 12x12 maze in 200 episodes), which is where Dyna-Q planning helps.
- Only tested one hyperparameter at a time in the sweeps instead of doing a proper grid search over combinations.
