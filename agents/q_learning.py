import numpy as np
from agents.base_agent import RLAgent

class Q_learning_Agent(RLAgent):
    def update(self, state, action, reward, next_state, next_action, done):
        target = reward
        if not done:
            target += self.gamma * np.max(self.q_table[next_state])
            
        td_error = target - self.q_table[state][action]
        self.q_table[state][action] += self.alpha * td_error
