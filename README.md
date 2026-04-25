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

## 作者資訊
- **張凱翔 (Ken)** - 國立中興大學 資訊管理學系研究所 (NCHU MIS)
