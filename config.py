# -*- coding: utf-8 -*-
"""
車床熱變位預測模型配置檔案
"""

# 數據相關配置
DATA_CONFIG = {
    'train_data_path': './data/train/',  # 訓練數據路徑
    'test_data_path': './data/test/',    # 測試數據路徑
    'temp_sensor_count': 24,            # 溫度感測器數量
    'displacement_columns': ['Disp. X', 'Disp. Z'],  # 變位量欄位
    'time_column': 'Time',              # 時間欄位
    'sample_rate': 1,                   # 採樣率(秒)
    'max_missing_ratio': 0.1,           # 新增：最大缺失值比例
    'outlier_std_threshold': 3.0,       # 新增：異常值檢測標準差閾值
    'temp_sensor_groups': {              # 新增：溫度感測器分組，便於特徵工程
        'pressure_temp': ['PT01', 'PT02', 'PT03', 'PT04', 'PT05', 'PT06', 'PT07', 'PT08', 'PT09', 'PT10', 'PT11', 'PT12', 'PT13'],
        'thermocouple': ['TC01', 'TC02', 'TC03', 'TC04', 'TC05', 'TC06', 'TC07', 'TC08'],
        'motor_temp': ['Spindle Motor', 'X Motor', 'Z Motor']
    },
    'data_quality_checks': True,         # 新增：啟用數據質量檢查
    'interpolation_method': 'linear'     # 新增：缺失值插值方法
}

# 模型相關配置
MODEL_CONFIG = {
    'random_state': 42,                 # 隨機種子
    'test_size': 0.15,                 # 驗證集比例 - 從0.2調整為0.15，因為數據量有限
    'cv_folds': 3,                     # 交叉驗證折數 - 從5調整為3，避免過度分割
    'stratify_split': False,            # 新增：是否使用分層抽樣（回歸問題通常不需要）
    'early_stopping': True,             # 新增：啟用早停機制
    'model_selection': 'ensemble',      # 新增：模型選擇策略
    'hyperparameter_tuning': True,      # 新增：啟用超參數調優
    'tuning_method': 'bayesian',        # 新增：貝葉斯優化
    'max_trials': 50,                   # 新增：最大調優試驗次數
    
    # 機器學習模型參數
    'ml_models': {
        'random_forest': {
            'n_estimators': 200,        # 從100增加到200，因為特徵數量會大幅增加
            'max_depth': 15,            # 從10增加到15，處理更複雜的非線性關係
            'min_samples_split': 5,     # 新增，避免過擬合
            'min_samples_leaf': 3,      # 新增，確保葉節點有足夠樣本
            'random_state': 42
        },
        'xgboost': {
            'n_estimators': 300,        # 從100增加到300，處理複雜特徵關係
            'max_depth': 8,             # 從6增加到8，平衡複雜度和泛化能力
            'learning_rate': 0.05,      # 從0.1降低到0.05，更精細的學習
            'subsample': 0.8,           # 新增，防止過擬合
            'colsample_bytree': 0.8,    # 新增，特徵採樣
            'reg_alpha': 0.1,           # 新增，L1正則化
            'reg_lambda': 1.0,          # 新增，L2正則化
            'random_state': 42
        },
        'lightgbm': {
            'n_estimators': 300,        # 從100增加到300
            'max_depth': 8,             # 從6增加到8
            'learning_rate': 0.05,      # 從0.1降低到0.05
            'subsample': 0.8,           # 新增
            'colsample_bytree': 0.8,    # 新增
            'reg_alpha': 0.1,           # 新增
            'reg_lambda': 1.0,          # 新增
            'random_state': 42
        }
    },
    
    # 深度學習模型參數
    'dl_models': {
        'lstm': {
            'units': [128, 64, 32],     # 從64調整為多層結構，處理複雜的時序依賴
            'dropout': 0.3,              # 從0.2增加到0.3，防止過擬合
            'recurrent_dropout': 0.2,    # 新增，循環層的dropout
            'epochs': 150,               # 從100增加到150，確保充分訓練
            'batch_size': 64,            # 從32增加到64，提高訓練效率
            'patience': 20,              # 新增，早停機制
            'learning_rate': 0.001       # 新增，學習率控制
        },
        'transformer': {
            'd_model': 256,              # 從128增加到256，處理更複雜的特徵關係
            'n_heads': 16,               # 從8增加到16，增加注意力頭數
            'n_layers': 6,               # 從4增加到6，增加模型深度
            'dropout': 0.2,              # 從0.1增加到0.2
            'epochs': 150,               # 從100增加到150
            'batch_size': 64,            # 從32增加到64
            'patience': 20,              # 新增
            'learning_rate': 0.0001      # 新增，Transformer需要更小的學習率
        }
    }
}

# 特徵工程配置
FEATURE_CONFIG = {
    'window_size': 120,                 # 滑動窗口大小(秒) - 從60調整為120，因為數據顯示溫度變化較慢
    'lag_features': [1, 3, 5, 10, 15, 30, 60],  # 滯後特徵時間點 - 增加更多時間點，捕捉不同時間尺度的依賴
    'rolling_features': ['mean', 'std', 'min', 'max', 'median'],  # 滾動統計特徵 - 增加中位數
    'temperature_threshold': 25,         # 溫度閾值 - 從50調整為25，基於實際數據範圍(19-36°C)
    'displacement_threshold': 5.0,      # 變位量閾值 - 從0.1調整為5.0，基於實際數據範圍(-31到33)
    'temp_change_threshold': 2.0,       # 溫度變化閾值 - 新增，用於檢測溫度突變
    'disp_change_threshold': 1.0,       # 變位量變化閾值 - 新增，用於檢測變位突變
    'correlation_window': 300,          # 相關性分析窗口 - 新增，5分鐘窗口分析溫度-變位相關性
    'feature_selection_threshold': 0.01 # 特徵選擇閾值 - 新增，用於自動特徵選擇
}

# 評估指標配置
EVALUATION_CONFIG = {
    'metrics': ['mse', 'mae', 'rmse', 'r2', 'mape', 'smape'],  # 評估指標 - 增加MAPE和SMAPE
    'target_columns': ['Disp.X', 'Disp.Z'],     # 預測目標
    'competition_metrics': {                     # 新增：競賽特定指標
        'overall_score': 'weighted_rmse',        # 整體評分方式
        'axis_weights': {'Disp.X': 0.5, 'Disp.Z': 0.5},  # 各軸權重
        'tolerance_threshold': 0.5               # 容差閾值(mm)
    },
    'cross_validation': True,                    # 新增：啟用交叉驗證評估
    'feature_importance_analysis': True,         # 新增：特徵重要性分析
    'prediction_confidence': True,               # 新增：預測置信度分析
    'residual_analysis': True,                   # 新增：殘差分析
    'model_interpretability': True               # 新增：模型可解釋性分析
}

# 輸出配置
OUTPUT_CONFIG = {
    'model_save_path': './models/',     # 模型保存路徑
    'results_save_path': './results/',  # 結果保存路徑
    'plots_save_path': './plots/',      # 圖表保存路徑
}

# 競賽特定配置
COMPETITION_CONFIG = {
    'task_type': 'regression',          # 任務類型：回歸分析
    'learning_type': 'few_shot',        # 學習類型：少樣本學習
    'domain_adaptation': True,          # 啟用領域適應（訓練和測試數據分布不同）
    
    # 車床加工參數
    'lathe_config': {
        'rpm_range': [1000, 2000, 8000],    # 主軸轉速範圍
        'feed_rate': '5m/min',              # 進給速度
        'cutting_depth': 'variable',         # 切削深度
        'coolant_temp_range': [15, 35],     # 冷卻液溫度範圍
        'ambient_temp_range': [18, 30]      # 環境溫度範圍
    },
    
    # 競賽策略配置
    'strategy': {
        'feature_selection': 'auto',         # 特徵選擇策略：自動
        'model_ensemble': True,              # 啟用模型集成
        'ensemble_method': 'weighted_avg',   # 集成方法：加權平均
        'cross_validation_strategy': 'time_series_split',  # 時間序列交叉驗證
        'data_augmentation': True,           # 啟用數據增強
        'augmentation_methods': ['noise', 'time_shift', 'temperature_perturbation']
    },
    
    # 性能優化配置
    'optimization': {
        'memory_efficient': True,            # 記憶體效率優化
        'parallel_processing': True,         # 並行處理
        'gpu_acceleration': True,            # GPU加速
        'batch_processing': True,            # 批次處理
        'cache_features': True               # 特徵快取
    }
}
