# 車床熱變位預測模型 - 快速開始指南

## 🚀 5分鐘快速開始

### 1. 環境準備

```bash
# 安裝Python依賴套件
pip install -r requirements.txt

# 創建必要目錄
mkdir data\train data\test models results plots
```

### 2. 測試系統

```bash
# 運行系統測試，創建示例數據
python example_usage.py
```

### 3. 使用競賽數據

將競賽提供的CSV檔案放入對應目錄：
- **訓練數據** (43個檔案) → `data/train/`
- **測試數據** (11個檔案) → `data/test/`

### 4. 訓練模型

```bash
# 訓練所有模型
python train.py --train_data ./data/train/

# 或同時指定訓練和測試數據
python train.py --train_data ./data/train/ --test_data ./data/test/
```

### 5. 評估模型

```bash
# 評估已訓練的模型
python evaluate.py --model_dir ./models/ --test_data ./data/test/
```

## 📊 預期結果

訓練完成後，您將獲得：

- **訓練好的模型**: `models/` 目錄
- **評估結果**: `results/` 目錄  
- **可視化圖表**: `plots/` 目錄
- **特徵重要性**: 幫助理解哪些溫度感測器最重要

## 🔧 常見問題

### Q: 安裝套件失敗？
```bash
# 使用國內鏡像
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple/
```

### Q: 記憶體不足？
- 減少 `config.py` 中的特徵工程參數
- 使用較小的滾動窗口大小

### Q: 深度學習模型無法訓練？
```bash
# 安裝CPU版本
pip install tensorflow-cpu
```

## 📁 檔案說明

| 檔案 | 功能 |
|------|------|
| `config.py` | 系統配置參數 |
| `data_loader.py` | 數據載入和預處理 |
| `feature_engineering.py` | 特徵工程和創建 |
| `models.py` | 機器學習和深度學習模型 |
| `train.py` | 模型訓練主腳本 |
| `evaluate.py` | 模型評估和可視化 |
| `example_usage.py` | 系統測試和示例 |

## 🎯 競賽重點

1. **特徵工程**: 充分利用24個溫度感測器的時序信息
2. **模型選擇**: 結合機器學習和深度學習的優勢
3. **集成方法**: 多模型融合提升預測精度
4. **少樣本學習**: 適應競賽的數據分布特點

## 📞 需要幫助？

1. 檢查日誌檔案: `training.log`, `evaluation.log`
2. 查看錯誤信息和堆疊追蹤
3. 確認數據格式和目錄結構
4. 檢查Python版本和套件安裝

---

**祝您在競賽中取得好成績！** 🏆
