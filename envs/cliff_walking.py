class CliffWalkingEnv:
    def __init__(self):
        self.rows = 4
        self.cols = 12
        self.start_state = (3, 0)
        self.goal_state = (3, 11)
        self.action_space = [0, 1, 2, 3] # 0:上, 1:下, 2:左, 3:右
        self.current_state = self.start_state
        
    def reset(self):
        self.current_state = self.start_state
        return self.current_state
        
    def step(self, action):
        r, c = self.current_state
        
        # 根據動作計算下一步
        if action == 0:   # 上
            r = max(0, r - 1)
        elif action == 1: # 下
            r = min(self.rows - 1, r + 1)
        elif action == 2: # 左
            c = max(0, c - 1)
        elif action == 3: # 右
            c = min(self.cols - 1, c + 1)
            
        next_pos = (r, c)
        reward = -1
        done = False
        
        # 判斷是否掉落懸崖
        if next_pos[0] == 3 and 1 <= next_pos[1] <= 10:
            reward = -100
            next_pos = self.start_state # 重置回起點，但不結束回合
            
        # 判斷是否抵達終點
        if next_pos == self.goal_state:
            reward = 0
            done = True
            
        self.current_state = next_pos
        return next_pos, reward, done
