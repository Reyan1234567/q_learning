from random import Random

class GridAgent:
    def __init__(
        self, 
        actions,
        epsilon,
        epsilon_decay,
        min_epsilon,
        alpha=0.1,
        gamma=0.9,
        seed=None
        ):
        self.actions=list(actions)
        self.epsilon=epsilon
        self.epsilon_decay=epsilon_decay
        self.min_epsilon=min_epsilon
        self.alpha=alpha
        self.gamma=gamma    
        self.q_table = {}
        self.rdm=Random(seed)

    def ensure_state(self, state):
        if state not in self.q_table:
            self.q_table[state] = {action: 0.0 for action in self.actions}

    def get_max_action(self, state):
        max_q=max(self.q_table[state].values())
        best_actions = [a for a, q in self.q_table[state].items() if q == max_q]
        return self.rdm.choice(best_actions)

    def choose_action(self, state, explore=True):
        self.ensure_state(state)
        if explore:
            roll=self.rdm.random()
            if roll>self.epsilon:
                return self.get_max_action(state)
            return self.rdm.choice(self.actions)
        return self.get_max_action(state)
        
    def update(self, state, action, reward, next_state, terminated):
        self.ensure_state(state)
        if not terminated:
            self.ensure_state(next_state)
        target=reward if terminated else reward+self.gamma*max(self.q_table[next_state].values())
        difference=target-self.q_table[state][action]
        self.q_table[state][action]+=self.alpha*difference


    def decay_epsilon(self):
        self.epsilon = max(self.min_epsilon, self.epsilon * self.epsilon_decay)

class SarsaAgent(GridAgent):
        def update(self, state, action, reward, next_state, next_action, terminated):
            self.ensure_state(state)
            if not terminated:
                self.ensure_state(next_state)
            target=reward if terminated else reward+self.gamma*(self.q_table[next_state][next_action])
            difference=target-self.q_table[state][action]
            self.q_table[state][action]+=self.alpha*difference

class DynaQAgent(GridAgent):
    def __init__(self, *args, planning_steps=5, **kwargs):
        super().__init__(*args, **kwargs)
        self.planning_steps = planning_steps
        self.model = {}
        self.seen_pairs = []

    def update(self, state, action, reward, next_state, terminated):
        super().update(state, action, reward, next_state, terminated)
        if (state, action) not in self.model:
            self.seen_pairs.append((state, action))
        self.model[(state, action)] = (reward, next_state, terminated)

        for _ in range(self.planning_steps):
            s, a = self.rdm.choice(self.seen_pairs)
            r, ns, term = self.model[(s, a)]
            super().update(s, a, r, ns, term)