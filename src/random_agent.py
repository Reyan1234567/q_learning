from random import Random

class RandomAgent:
    def __init__(self, actions, seed=None):
        self.actions = list(actions)
        self.rng = Random(seed)

    def choose_action(self, state, explore=False):
        return self.rng.choice(self.actions)