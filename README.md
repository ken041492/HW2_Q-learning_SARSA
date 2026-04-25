# DRL HW2 - Q-learning 與 SARSA 演算法之比較研究 (Cliff Walking)

## 專案簡介
本專案在經典的 Cliff Walking 網格世界中，實作並比較了 Q-learning (Off-policy) 與 SARSA (On-policy) 演算法的收斂特性與最佳策略路徑。透過模擬訓練，觀察不同演算法在面對懸崖危險時的策略偏好。

## 專案架構
- `envs/`: 包含 `cliff_walking.py`，定義 4x12 網格世界環境邏輯與 Reward 機制。
- `agents/`: 包含強化學習演算法實作，如 `base_agent.py`, `q_learning.py` 以及 `sarsa.py`。
- `utils/`: 包含 `plotter.py`，負責利用 matplotlib 繪製學習曲線與最終策略的視覺化網格圖。
- `configs/`: 包含 `config.json`，存放訓練超參數。
- `train.py`: 主程式，負責讀取設定、初始化環境與 Agent，並執行訓練流程以產出結果圖表。

## 安裝與執行方式
1. 建立並啟動虛擬環境 (以 Windows PowerShell 為例)：
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
2. 安裝必要套件：
   ```powershell
   pip install -r requirements.txt
   ```
3. 執行主程式進行訓練並產生圖表：
   ```powershell
   python train.py
   ```

## 超參數設定
本專案的實驗採用以下預設超參數，並經過獨立 500 runs 取平均以降低隨機性帶來的變異，繪製出平滑的學習曲線：
- $\epsilon = 0.1$
- $\alpha = 0.1$
- $\gamma = 0.9$

## 實驗結果圖表

### 學習曲線比較 (Learning Curve)
![Learning Curve](learning_curve.png)
從學習曲線可以明顯看出：
- **Q-learning** 由於是 Off-policy 演算法，學習時總是假設未來會採取最佳動作 (Max)，忽略了實際 $\epsilon$-greedy 探索時會跌落懸崖的機率，因此雖然學到了最邊緣的捷徑，但實際上平均 Reward 非常低（常常摔下懸崖）。
- **SARSA** 作為 On-policy 演算法，由於預測與實際行為相同，把探索時可能跌落懸崖的風險也計算進去，因此很快學會了「繞道而行」，維持較高且穩定的平均 Reward。

### 策略比較 (Policy Comparison)
![Policy Comparison](policy_comparison.png)
從兩者的收斂策略網格圖可觀察到其鮮明的偏好差異：
- **Q-learning (上圖)** 選擇了緊貼著懸崖邊緣的最佳捷徑。
- **SARSA (下圖)** 則選擇了一條遠離懸崖的安全路徑 (Safe Path)，寧願多走幾步以降低隨機探索帶來的毀滅性懲罰 (-100)。
