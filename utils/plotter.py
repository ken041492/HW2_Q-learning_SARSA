import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

def plot_learning_curve(q_rewards, sarsa_rewards, filename="learning_curve.png"):
    plt.figure(figsize=(10, 6))
    plt.plot(sarsa_rewards, label='Sarsa', color='c')
    plt.plot(q_rewards, label='Q-learning', color='r')
    plt.xlabel('Episodes', fontsize=12)
    plt.ylabel('Reward Sum for Episode', fontsize=12)
    plt.title('Sarsa Vs. Q-Learning Cliff Walking\nEpsilon=0.1, Alpha=0.5 (averaged over 500 runs)', fontsize=14)
    plt.ylim(-100, 0)
    plt.legend(fontsize=12)
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(filename, dpi=300)
    plt.close()

def plot_policy_grid(q_qtable, sarsa_qtable, env, filename="policy_comparison.png"):
    rows = env.rows
    cols = env.cols
    start = env.start_state
    goal = env.goal_state
    
    fig, axes = plt.subplots(2, 1, figsize=(12, 8))
    
    def draw_grid(ax, qtable, title):
        ax.set_title(title, fontsize=16, pad=10)
        ax.set_xlim(0, cols)
        ax.set_ylim(0, rows)
        ax.set_xticks(np.arange(cols+1))
        ax.set_yticks(np.arange(rows+1))
        ax.grid(color='k', linestyle='-', linewidth=2)
        ax.set_xticklabels([])
        ax.set_yticklabels([])
        ax.tick_params(axis='both', which='both', length=0)
        
        # Invert y axis so row 0 is at the top
        ax.invert_yaxis()
        
        # Color the cliff
        for c in range(1, cols - 1):
            ax.add_patch(Rectangle((c, 3), 1, 1, facecolor='lightblue'))
            # Draw "Cliff" roughly in the middle
            if c == 5:
                ax.text(c + 1, 3.5, "Cliff", ha='center', va='center', fontsize=12)
                
        # Draw policy arrows and start/goal labels
        # Assuming action space: 0: Up, 1: Down, 2: Left, 3: Right
        arrows = ['\u2191', '\u2193', '\u2190', '\u2192']
        
        for r in range(rows):
            for c in range(cols):
                state = (r, c)
                
                # Handling Goal cell
                if (r, c) == goal:
                    ax.text(c + 0.5, r + 0.5, 'Goal', ha='center', va='center', fontsize=12)
                    continue
                    
                # Handling Cliff cells
                if r == 3 and 1 <= c <= cols - 2:
                    continue
                
                # Fetch best action from Q-table
                if state in qtable:
                    best_action = int(np.argmax(qtable[state]))
                    arrow = arrows[best_action]
                    
                    if (r, c) == start:
                        ax.text(c + 0.4, r + 0.5, 'Start', ha='center', va='center', fontsize=10)
                        ax.text(c + 0.1, r + 0.5, arrow, ha='center', va='center', fontsize=16)
                    else:
                        ax.text(c + 0.5, r + 0.5, arrow, ha='center', va='center', fontsize=16)
        
        # ==========================================
        # 新增：計算並畫出藍色虛線軌跡 (Trajectory)
        # ==========================================
        traj_x = []
        traj_y = []
        curr_state = start
        max_steps = 100  # 防呆機制，避免萬一策略沒收斂導致無窮迴圈
        
        for _ in range(max_steps):
            # 記錄當前格子的中心座標 (X軸對應 col, Y軸對應 row)
            traj_x.append(curr_state[1] + 0.5)
            traj_y.append(curr_state[0] + 0.5)
            
            if curr_state == goal:
                break
                
            # 防呆：如果掉進懸崖就中斷
            if curr_state[0] == 3 and 1 <= curr_state[1] <= cols - 2:
                break
                
            if curr_state not in qtable:
                break
                
            # 取得最佳動作並計算下一步
            best_action = int(np.argmax(qtable[curr_state]))
            r, c = curr_state
            
            if best_action == 0:   # Up
                r = max(0, r - 1)
            elif best_action == 1: # Down
                r = min(rows - 1, r + 1)
            elif best_action == 2: # Left
                c = max(0, c - 1)
            elif best_action == 3: # Right
                c = min(cols - 1, c + 1)
                
            curr_state = (r, c)
            
        # 把記錄下來的座標連成藍色粗虛線
        ax.plot(traj_x, traj_y, color='dodgerblue', linestyle='--', linewidth=3, alpha=0.8)
        # ==========================================
                        
    draw_grid(axes[0], q_qtable, 'Q-learning policy')
    draw_grid(axes[1], sarsa_qtable, 'Sarsa policy')
    
    plt.tight_layout()
    plt.savefig(filename, dpi=300)
    plt.close()
