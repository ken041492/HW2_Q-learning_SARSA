import os
import json
import numpy as np
from envs.cliff_walking import CliffWalkingEnv
from agents.q_learning import Q_learning_Agent
from agents.sarsa import SARSA_Agent
from utils.plotter import plot_learning_curve, plot_policy_grid

def load_config(config_path="configs/config.json"):
    with open(config_path, 'r', encoding='utf-8') as f:
        return json.load(f)

def train_agent(env, agent, episodes):
    rewards_history = np.zeros(episodes)
    
    for ep in range(episodes):
        state = env.reset()
        action = agent.choose_action(state)
        total_reward = 0
        done = False
        
        while not done:
            next_state, reward, done = env.step(action)
            next_action = agent.choose_action(next_state)
            
            agent.update(state, action, reward, next_state, next_action, done)
            
            state = next_state
            action = next_action
            total_reward += reward
            
        rewards_history[ep] = total_reward
        
    return rewards_history

def main():
    print("載入設定檔...")
    config = load_config()
    alpha = config.get("alpha", 0.1)
    gamma = config.get("gamma", 0.9)
    epsilon = config.get("epsilon", 0.1)
    episodes = config.get("episodes", 500)
    runs = 500
    
    print("初始化環境...")
    env = CliffWalkingEnv()
    
    q_all_rewards = np.zeros((runs, episodes))
    sarsa_all_rewards = np.zeros((runs, episodes))
    
    print(f"開始執行 {runs} 次獨立 runs 的訓練 (每 run {episodes} 回合)...")
    
    for run in range(runs):
        if (run + 1) % 50 == 0:
            print(f"執行進度: Run {run+1}/{runs}...")
            
        # 每個 Run 都重新初始化 Agent
        q_agent = Q_learning_Agent(env.action_space, epsilon=epsilon, alpha=alpha, gamma=gamma)
        sarsa_agent = SARSA_Agent(env.action_space, epsilon=epsilon, alpha=alpha, gamma=gamma)
        
        q_rewards = train_agent(env, q_agent, episodes)
        sarsa_rewards = train_agent(env, sarsa_agent, episodes)
        
        q_all_rewards[run] = q_rewards
        sarsa_all_rewards[run] = sarsa_rewards

    print("計算平均報酬...")
    q_avg_rewards = np.mean(q_all_rewards, axis=0)
    sarsa_avg_rewards = np.mean(sarsa_all_rewards, axis=0)
    
    print("繪製圖表...")
    plot_learning_curve(q_avg_rewards, sarsa_avg_rewards)
    
    # 傳入最後一次 run (run 499) 的 Q-table 進行繪圖
    plot_policy_grid(q_agent.q_table, sarsa_agent.q_table, env)
    
    print("圖表已成功輸出至根目錄 (learning_curve.png, policy_comparison.png)！")

if __name__ == "__main__":
    main()
