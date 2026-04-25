import numpy as np
from collections import defaultdict

class RLAgent:
    def __init__(self, action_space, epsilon=0.1, alpha=0.1, gamma=0.9):
        self.action_space = action_space
        self.num_actions = len(action_space)
        self.epsilon = epsilon
        self.alpha = alpha
        self.gamma = gamma
        # 使用 defaultdict，碰到未探索過的狀態自動補為長度為 4 的 0 陣列
        self.q_table = defaultdict(lambda: np.zeros(self.num_actions))
        
    def choose_action(self, state):
        if np.random.uniform(0, 1) < self.epsilon:
            return np.random.choice(self.action_space)
        else:
            q_values = self.q_table[state]
            max_value = np.max(q_values)
            # 若有多個相同最大值則隨機挑選
            best_actions = np.where(q_values == max_value)[0]
            return np.random.choice(best_actions)
            
    def update(self, *args, **kwargs):
        raise NotImplementedError
        
    def get_policy(self, rows, cols):
        policy = {}
        for r in range(rows):
            for c in range(cols):
                state = (r, c)
                state_str = f"{r},{c}"
                # 直接轉成 JS 好解析的字串 key
                policy[state_str] = int(np.argmax(self.q_table[state]))
        return policy
        
    def get_q_table_serializable(self, rows, cols):
        clean_q_table = {}
        for r in range(rows):
            for c in range(cols):
                state = (r, c)
                state_str = f"{r},{c}"
                clean_q_table[state_str] = self.q_table[state].tolist()
        return clean_q_table
