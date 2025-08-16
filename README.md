# 車床熱變位預測模型 - 2025年全國智慧製造大數據分析競賽

## 專案簡介

本專案旨在建立車床熱變位預測模型，透過分析車床各關鍵點位的溫度資訊，預測X軸和Z軸的熱變位量，進而提升加工精度。

## 競賽題目背景

- **問題描述**: NC車床在工作時，會因內部機件或外在環境因素使加工精度下降，其中約40%~70%由熱變位所致
- **解決方案**: 分析車床整機溫度與熱變位的相關性，建立預測模型進行即時反向回補
- **數據來源**: 56個資料檔，記錄同一機台、不同日期、不同加工設定下的測量數據
- **預測目標**: 根據24個車床位置的溫度，預測X軸變位量(Disp.X)和Z軸變位量(Disp.Z)

## 專案結構

```
bigdata_competition/
├── README.md                 # 專案說明文件
├── requirements.txt          # Python依賴套件清單
├── config.py                # 配置檔案
├── data_loader.py           # 數據載入和預處理模組
├── feature_engineering.py   # 特徵工程模組
├── models.py                # 機器學習和深度學習模型模組
├── train.py                 # 模型訓練腳本
├── evaluate.py              # 模型評估腳本
├── data/                    # 數據目錄
│   ├── train/              # 訓練數據 (43個檔案)
│   └── test/               # 測試數據 (11個檔案)
├── models/                  # 訓練好的模型保存目錄
├── results/                 # 訓練和評估結果保存目錄
└── plots/                   # 可視化圖表保存目錄
```

## 技術架構

### 1. 數據預處理
- CSV檔案載入和合併
- 缺失值處理
- 異常值檢測
- 時間序列數據處理

### 2. 特徵工程
- **時間特徵**: 小時、分鐘、秒等週期性特徵
- **滯後特徵**: 1, 5, 10, 30秒的滯後值
- **滾動統計特徵**: 60秒窗口的均值、標準差、最大值、最小值
- **差分特徵**: 一階和二階差分
- **交互特徵**: 溫度感測器之間的乘積和比率
- **閾值特徵**: 基於溫度和變位量閾值的二值化特徵

### 3. 機器學習模型
- **隨機森林 (Random Forest)**: 處理非線性關係，提供特徵重要性
- **XGBoost**: 梯度提升樹，高效能預測
- **LightGBM**: 輕量級梯度提升機，快速訓練

### 4. 深度學習模型
- **LSTM**: 長短期記憶網路，捕捉時間序列依賴
- **Transformer**: 注意力機制，處理長期依賴關係

### 5. 模型集成
- 多模型加權平均
- 提升預測穩定性和準確性

## 安裝和環境配置

### 1. 安裝Python依賴套件

```bash
pip install -r requirements.txt
```

### 2. 創建必要的目錄結構

```bash
mkdir -p data/train data/test models results plots
```

### 3. 準備數據檔案
將競賽提供的CSV檔案放入對應目錄：
- 訓練數據 (43個檔案) → `data/train/`
- 測試數據 (11個檔案) → `data/test/`

## 使用方法

### 1. 模型訓練

```bash
# 使用訓練數據進行模型訓練
python train.py --train_data ./data/train/

# 同時指定訓練和測試數據
python train.py --train_data ./data/train/ --test_data ./data/test/
```

### 2. 模型評估

```bash
# 評估已訓練的模型
python evaluate.py --model_dir ./models/ --test_data ./data/test/

# 使用特徵名稱檔案進行特徵重要性分析
python evaluate.py --model_dir ./models/ --test_data ./data/test/ --feature_file ./results/feature_names.txt
```

## 配置說明

### 主要配置參數 (`config.py`)

```python
# 數據配置
DATA_CONFIG = {
    'temp_sensor_count': 24,            # 溫度感測器數量
    'displacement_columns': ['Disp.X', 'Disp.Z'],  # 變位量欄位
    'sample_rate': 1,                   # 採樣率(秒)
}

# 模型配置
MODEL_CONFIG = {
    'test_size': 0.2,                  # 驗證集比例
    'cv_folds': 5,                     # 交叉驗證折數
}

# 特徵工程配置
FEATURE_CONFIG = {
    'window_size': 60,                  # 滑動窗口大小(秒)
    'lag_features': [1, 5, 10, 30],    # 滯後特徵時間點
    'rolling_features': ['mean', 'std', 'min', 'max'],  # 滾動統計特徵
}
```

## 輸出結果

### 1. 訓練結果
- `results/training_results.json`: 各模型評估指標
- `results/feature_names.txt`: 特徵名稱列表
- `results/*_feature_importance.csv`: 特徵重要性排序

### 2. 評估結果
- `results/evaluation_results.json`: 詳細評估結果
- `results/evaluation_summary.csv`: 評估結果摘要表格

### 3. 可視化圖表
- `plots/model_performance_comparison.png`: 模型性能比較
- `plots/*_prediction_vs_actual.png`: 預測值vs實際值散點圖
- `plots/*_residual_analysis.png`: 殘差分析圖
- `plots/*_feature_importance.png`: 特徵重要性圖

### 4. 訓練好的模型
- `models/*.joblib`: 機器學習模型
- `models/dl_*`: 深度學習模型目錄

## 評估指標

- **MSE (Mean Squared Error)**: 均方誤差
- **MAE (Mean Absolute Error)**: 平均絕對誤差
- **RMSE (Root Mean Squared Error)**: 均方根誤差
- **R² (R-squared)**: 決定係數

## 注意事項

1. **數據格式**: 確保CSV檔案包含正確的欄位名稱
2. **記憶體需求**: 特徵工程會大幅增加數據維度，建議使用足夠的記憶體
3. **GPU支援**: 深度學習模型訓練建議使用GPU加速
4. **中文字體**: 圖表顯示需要安裝中文字體

## 故障排除

### 常見問題

1. **TensorFlow安裝失敗**
   ```bash
   pip install tensorflow-cpu  # CPU版本
   ```

2. **中文字體顯示問題**
   ```python
   # 在evaluate.py中修改字體設定
   plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
   ```

3. **記憶體不足**
   - 減少特徵工程參數
   - 使用較小的滾動窗口
   - 分批處理數據

## 競賽策略建議

1. **特徵選擇**: 根據特徵重要性選擇最相關的特徵
2. **模型調優**: 使用網格搜索或貝葉斯優化調整超參數
3. **集成方法**: 結合多個模型的優勢
4. **交叉驗證**: 確保模型的泛化能力
5. **少樣本學習**: 考慮競賽的few-shot learning特性

## 聯絡資訊

如有問題或建議，請聯繫專案維護者。

## 授權

本專案僅供2025年全國智慧製造大數據分析競賽使用。
