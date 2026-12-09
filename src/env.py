from random import Random

actions = {
    "UP": (-1, 0),
    "DOWN": (1, 0),
    "LEFT": (0, -1),
    "RIGHT": (0, 1),
}

DEFAULT_HAZARDS = {(1, 5), (4, 7), (5, 4), (7, 2), (8, 7)}
DEFAULT_WALLS = {(2, 3), (3, 3), (4, 3), (6, 6), (7, 6)}

class GridWorld:
    def __init__(
        self,
        max_length=(10, 10),
        hazard_cells=None,
        wall_cells=None,
        cliff_cells=None,
        goal_cell=(9, 9),
        start_cell=(0, 0),
        max_steps=100,
        step_reward=-1.0,
        goal_reward=25.0,
        hazard_reward=-10.0,
        cliff_reward=-100.0
        ):
        self.start_cell= start_cell
        self.goal_cell = goal_cell
        self.agent_pos = start_cell
        self.wall_cells = set(wall_cells) if wall_cells is not None else set(DEFAULT_WALLS)
        self.hazard_cells = set(hazard_cells) if hazard_cells is not None else set(DEFAULT_HAZARDS)
        self.cliff_cells = set(cliff_cells) if cliff_cells is not None else set()
        self.max_length = max_length
        self.steps = 0
        self.max_steps = max_steps
        self.step_reward = step_reward
        self.goal_reward = goal_reward
        self.hazard_reward = hazard_reward
        self.cliff_reward = cliff_reward

    def reset(self):
        self.agent_pos = self.start_cell
        self.steps = 0
        return self.agent_pos

    def step(self, action):
        if action not in actions:
            raise ValueError(f"Action {action} not found!")
        change = actions[action]
        next_pos = (self.agent_pos[0] + change[0], self.agent_pos[1] + change[1])

        in_bounds = (
            0 <= next_pos[0] < self.max_length[0]
            and 0 <= next_pos[1] < self.max_length[1]
        )
        if in_bounds and next_pos not in self.wall_cells:
            self.agent_pos = next_pos

        self.steps += 1

        hit_cliff = self.agent_pos in self.cliff_cells
        if hit_cliff:
            self.agent_pos = self.start_cell

        reached_goal = self.agent_pos == self.goal_cell
        hit_hazard = self.agent_pos in self.hazard_cells
        timed_out = (self.steps >= self.max_steps) and not reached_goal
        done = reached_goal or timed_out

        if hit_cliff:
            reward = self.cliff_reward
        elif reached_goal:
            reward = self.goal_reward
        elif hit_hazard:
            reward = self.hazard_reward
        else:
            reward = self.step_reward

        info = {
            "reached_goal": reached_goal,
            "hit_hazard": hit_hazard,
            "hit_cliff": hit_cliff,
            "timed_out": timed_out,
            "steps": self.steps,
            "reward": reward,
        }

        return self.agent_pos, reward, reached_goal, done, info

    def render(self):
        for i in range(self.max_length[0]):
            print("|", end="")
            for j in range(self.max_length[1]):
                if (i, j) == self.agent_pos:
                    print(" A ", end="")
                elif (i, j) == self.start_cell:
                    print(" S ", end="")
                elif (i, j) == self.goal_cell:
                    print(" G ", end="")
                elif (i, j) in self.cliff_cells:
                    print(" C ", end="")
                elif (i, j) in self.hazard_cells:
                    print(" H ", end="")
                elif (i, j) in self.wall_cells:
                    print(" W ", end="")
                else:
                    print(" . ", end="")
            print("|")
