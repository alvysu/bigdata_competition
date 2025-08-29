# 🚀 Optuna 超參數優化指南

## 📖 概述

本專案整合了 [Optuna](https://optuna.org/) 超參數優化框架，用於自動化尋找車床熱變位預測模型的最佳超參數配置。

## ✨ 主要功能

- 🔍 **自動超參數搜索**：使用貝葉斯優化算法
- 📊 **多模型支援**：Random Forest、XGBoost、LightGBM、LSTM
- 📈 **可視化分析**：優化歷史、參數重要性、平行座標圖
- 💾 **結果保存**：自動保存最佳參數和試驗記錄
- ⚡ **智能剪枝**：自動停止無效試驗，節省時間

## 🛠️ 安裝依賴

```bash
pip install optuna>=3.0.0
```

或者安裝所有依賴：

```bash
pip install -r requirements.txt
```

## 🚀 快速開始

### 方法 1：互動式腳本（推薦新手）

```bash
python quick_optimize.py
```

這個腳本會引導您：
1. 選擇優化策略（快速/標準/深度）
2. 選擇要優化的模型
3. 自動執行優化

### 方法 2：直接使用優化腳本

```bash
# 優化所有模型（100次試驗）
python hyperparameter_optimization.py --train_data data/train --model_type all --n_trials 100

# 只優化 Random Forest（50次試驗）
python hyperparameter_optimization.py --train_data data/train --model_type random_forest --n_trials 50

# 優化 XGBoost（200次試驗）
python hyperparameter_optimization.py --train_data data/train --model_type xgboost --n_trials 200
```

## 📊 支援的模型和超參數

### 1. Random Forest
- `n_estimators`: 50-500
- `max_depth`: 5-30
- `min_samples_split`: 2-20
- `min_samples_leaf`: 1-10
- `max_features`: ['sqrt', 'log2', None]
- `bootstrap`: [True, False]

### 2. XGBoost
- `n_estimators`: 100-1000
- `max_depth`: 3-15
- `learning_rate`: 0.01-0.3
- `subsample`: 0.6-1.0
- `colsample_bytree`: 0.6-1.0
- `reg_alpha`: 0.0-10.0
- `reg_lambda`: 0.1-10.0

### 3. LightGBM
- `n_estimators`: 100-1000
- `max_depth`: 3-15
- `learning_rate`: 0.01-0.3
- `subsample`: 0.6-1.0
- `colsample_bytree`: 0.6-1.0
- `reg_alpha`: 0.0-10.0
- `reg_lambda`: 0.1-10.0
- `num_leaves`: 20-300

### 4. LSTM
- `units`: [32-256, 16-128, 8-64]
- `dropout`: 0.1-0.5
- `recurrent_dropout`: 0.1-0.5
- `epochs`: 50-200
- `batch_size`: [32, 64, 128]
- `patience`: 10-30
- `learning_rate`: 0.0001-0.01

## 🎯 優化策略建議

### 🚀 快速測試（50次試驗）
- 適合：快速驗證想法、調試腳本
- 時間：5-15分鐘
- 效果：基本優化

### ⚡ 標準優化（100次試驗）
- 適合：日常使用、平衡效果和時間
- 時間：15-30分鐘
- 效果：良好優化

### 🔥 深度優化（200次試驗）
- 適合：競賽、論文、生產環境
- 時間：30-60分鐘
- 效果：最佳優化

### 🚀 自定義試驗次數
- 建議範圍：50-500次
- 超過500次：邊際效益遞減
- 根據數據複雜度和模型類型調整

## 📁 輸出結果

### 1. 優化結果（JSON格式）
```
results/
├── random_forest_best_params.json    # Random Forest 最佳參數
├── xgboost_best_params.json         # XGBoost 最佳參數
├── lightgbm_best_params.json        # LightGBM 最佳參數
├── lstm_best_params.json            # LSTM 最佳參數
├── random_forest_trials.json        # Random Forest 所有試驗
├── xgboost_trials.json              # XGBoost 所有試驗
├── lightgbm_trials.json             # LightGBM 所有試驗
├── lstm_trials.json                 # LSTM 所有試驗
└── overall_optimization_results.json # 整體優化結果
```

### 2. 可視化圖表（HTML格式）
```
plots/
├── random_forest_optimization_history.html    # 優化歷史
├── random_forest_param_importances.html      # 參數重要性
├── random_forest_parallel_coordinate.html    # 平行座標圖
├── xgboost_optimization_history.html         # XGBoost 優化歷史
├── xgboost_param_importances.html            # XGBoost 參數重要性
├── xgboost_parallel_coordinate.html          # XGBoost 平行座標圖
└── ...                                       # 其他模型圖表
```

## 🔧 高級配置

### 1. 修改搜索空間
編輯 `hyperparameter_optimization.py` 中的 `objective_*` 函數：

```python
def objective_random_forest(self, trial):
    params = {
        'n_estimators': trial.suggest_int('n_estimators', 100, 1000),  # 修改範圍
        'max_depth': trial.suggest_int('max_depth', 10, 50),           # 修改範圍
        # ... 其他參數
    }
```

### 2. 自定義優化目標
修改目標函數的返回值：

```python
# 當前：最小化負RMSE（即最大化RMSE）
return -metrics.get('overall_rmse', 1.0)

# 自定義：最小化MAE
return metrics.get('overall_mae', 1.0)

# 自定義：加權多指標
return -(0.7 * metrics.get('overall_rmse', 1.0) + 0.3 * metrics.get('r2', 0.0))
```

### 3. 調整優化器設定
```python
study = optuna.create_study(
    direction='minimize',                    # 優化方向
    sampler=TPESampler(seed=42),            # 採樣器
    pruner=MedianPruner(                    # 剪枝器
        n_startup_trials=5,                 # 啟動試驗數
        n_warmup_steps=10                   # 預熱步數
    )
)
```

## 📈 結果分析

### 1. 優化歷史圖
- 顯示目標函數隨試驗次數的變化
- 識別收斂趨勢和過擬合

### 2. 參數重要性圖
- 顯示各超參數對模型性能的影響
- 幫助理解模型行為

### 3. 平行座標圖
- 顯示最佳試驗的超參數組合
- 識別參數之間的關係

## ⚠️ 注意事項

### 1. 計算資源
- **CPU**: 建議4核心以上
- **記憶體**: 建議8GB以上
- **時間**: 根據試驗次數和模型複雜度調整

### 2. 數據準備
- 確保數據已正確預處理
- 特徵工程完成
- 數據分割合理

### 3. 模型穩定性
- 使用交叉驗證評估
- 檢查過擬合情況
- 驗證最佳參數的泛化能力

## 🚀 最佳實踐

### 1. 漸進式優化
```bash
# 第一步：快速測試
python hyperparameter_optimization.py --train_data data/train --model_type random_forest --n_trials 20

# 第二步：標準優化
python hyperparameter_optimization.py --train_data data/train --model_type random_forest --n_trials 100

# 第三步：精細調優
python hyperparameter_optimization.py --train_data data/train --model_type random_forest --n_trials 200
```

### 2. 模型比較
```bash
# 優化所有模型
python hyperparameter_optimization.py --train_data data/train --model_type all --n_trials 100

# 比較結果
cat results/overall_optimization_results.json
```

### 3. 結果應用
將最佳參數應用到訓練腳本：

```python
# 從優化結果載入最佳參數
with open('results/random_forest_best_params.json', 'r') as f:
    best_params = json.load(f)

# 使用最佳參數訓練模型
model = create_model('random_forest', best_params)
```

## 🆘 常見問題

### Q1: 優化過程太慢怎麼辦？
**A**: 減少試驗次數、使用更快的模型、調整剪枝參數

### Q2: 如何避免過擬合？
**A**: 使用交叉驗證、調整正則化參數、監控驗證集性能

### Q3: 優化結果不穩定？
**A**: 增加試驗次數、使用固定隨機種子、檢查數據質量

### Q4: 如何選擇試驗次數？
**A**: 根據數據複雜度、模型類型、時間限制綜合考慮

## 📚 參考資料

- [Optuna 官方文檔](https://optuna.readthedocs.io/)
- [超參數優化最佳實踐](https://optuna.readthedocs.io/en/stable/tutorial/10_key_features/001_quickstart.html)
- [貝葉斯優化原理](https://optuna.readthedocs.io/en/stable/reference/samplers.html)

## 🤝 貢獻

歡迎提交 Issue 和 Pull Request 來改進超參數優化功能！

---

**祝您優化愉快！🎉**
