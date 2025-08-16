# -*- coding: utf-8 -*-
"""
車床熱變位預測模型使用示例
"""

import os
import sys
import logging
import numpy as np
import pandas as pd
from pathlib import Path

# 設定日誌
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def create_sample_data():
    """創建示例數據用於測試"""
    logger.info("創建示例數據...")
    
    # 創建示例溫度數據 (24個感測器，1000個樣本)
    np.random.seed(42)
    n_samples = 1000
    n_sensors = 24
    
    # 生成溫度數據 (模擬車床工作時的溫度變化)
    temp_data = np.random.normal(50, 10, (n_samples, n_sensors))
    
    # 添加時間趨勢
    time_trend = np.linspace(0, 1, n_samples).reshape(-1, 1)
    temp_data += time_trend * 20  # 溫度隨時間上升
    
    # 生成變位量數據 (基於溫度的線性組合)
    disp_x = np.sum(temp_data * np.random.randn(n_sensors), axis=1) * 0.001 + np.random.normal(0, 0.01, n_samples)
    disp_z = np.sum(temp_data * np.random.randn(n_sensors), axis=1) * 0.001 + np.random.normal(0, 0.01, n_samples)
    
    # 創建數據框
    temp_columns = [f"Temp.{i+1}" for i in range(n_sensors)]
    disp_columns = ['Disp.X', 'Disp.Z']
    
    df = pd.DataFrame(temp_data, columns=temp_columns)
    df[disp_columns] = np.column_stack([disp_x, disp_z])
    df['Time'] = pd.date_range('2024-01-01', periods=n_samples, freq='1S')
    
    return df, temp_columns, disp_columns

def save_sample_data():
    """保存示例數據到CSV檔案"""
    logger.info("保存示例數據...")
    
    # 創建示例數據
    df, temp_columns, disp_columns = create_sample_data()
    
    # 保存到訓練和測試目錄
    train_dir = Path("data/train")
    test_dir = Path("data/test")
    
    # 分割數據
    train_size = int(len(df) * 0.8)
    train_df = df.iloc[:train_size]
    test_df = df.iloc[train_size:]
    
    # 保存訓練數據 (模擬多個檔案)
    for i in range(5):
        start_idx = i * (train_size // 5)
        end_idx = (i + 1) * (train_size // 5) if i < 4 else train_size
        file_path = train_dir / f"train_data_{i+1:02d}.csv"
        train_df.iloc[start_idx:end_idx].to_csv(file_path, index=False, encoding='utf-8-sig')
        logger.info(f"保存訓練數據: {file_path}")
    
    # 保存測試數據
    test_df.to_csv(test_dir / "test_data.csv", index=False, encoding='utf-8-sig')
    logger.info(f"保存測試數據: {test_dir / 'test_data.csv'}")
    
    logger.info("示例數據創建完成！")
    return True

def test_data_loader():
    """測試數據載入器"""
    logger.info("測試數據載入器...")
    
    try:
        from data_loader import DataLoader
        
        # 測試載入訓練數據
        train_loader = DataLoader("data/train")
        train_dataframes = train_loader.load_csv_files()
        
        if train_dataframes:
            logger.info(f"成功載入 {len(train_dataframes)} 個訓練數據檔案")
            
            # 合併數據
            combined_df = train_loader.combine_dataframes(train_dataframes)
            logger.info(f"合併後數據形狀: {combined_df.shape}")
            
            # 預處理數據
            processed_df = train_loader.preprocess_data(combined_df)
            logger.info(f"預處理後數據形狀: {processed_df.shape}")
            
            return True
        else:
            logger.error("沒有找到訓練數據檔案")
            return False
            
    except Exception as e:
        logger.error(f"測試數據載入器失敗: {e}")
        return False

def test_feature_engineering():
    """測試特徵工程"""
    logger.info("測試特徵工程...")
    
    try:
        from feature_engineering import FeatureEngineer
        
        # 載入示例數據
        df, temp_columns, disp_columns = create_sample_data()
        
        # 創建特徵工程器
        feature_engineer = FeatureEngineer()
        
        # 創建所有特徵
        engineered_df = feature_engineer.engineer_all_features(
            df, temp_columns, disp_columns, 'Time'
        )
        
        logger.info(f"特徵工程後數據形狀: {engineered_df.shape}")
        logger.info(f"新增特徵數量: {engineered_df.shape[1] - df.shape[1]}")
        
        return True
        
    except Exception as e:
        logger.error(f"測試特徵工程失敗: {e}")
        return False

def test_models():
    """測試模型創建"""
    logger.info("測試模型創建...")
    
    try:
        from models import create_model, create_dl_model
        
        # 創建示例數據
        X = np.random.randn(100, 50)
        y = np.random.randn(100, 2)
        
        # 測試機器學習模型
        rf_model = create_model('random_forest')
        logger.info(f"成功創建隨機森林模型: {rf_model.model_name}")
        
        # 測試深度學習模型 (如果TensorFlow可用)
        try:
            lstm_model = create_dl_model('lstm')
            logger.info(f"成功創建LSTM模型: {lstm_model.model_name}")
        except ImportError:
            logger.warning("TensorFlow未安裝，跳過深度學習模型測試")
        
        return True
        
    except Exception as e:
        logger.error(f"測試模型創建失敗: {e}")
        return False

def main():
    """主函數"""
    logger.info("開始系統測試...")
    
    # 1. 創建示例數據
    if not save_sample_data():
        logger.error("創建示例數據失敗")
        return
    
    # 2. 測試數據載入器
    if not test_data_loader():
        logger.error("數據載入器測試失敗")
        return
    
    # 3. 測試特徵工程
    if not test_feature_engineering():
        logger.error("特徵工程測試失敗")
        return
    
    # 4. 測試模型創建
    if not test_models():
        logger.error("模型創建測試失敗")
        return
    
    logger.info("所有測試通過！系統準備就緒。")
    logger.info("\n下一步操作:")
    logger.info("1. 將競賽CSV檔案放入 data/train/ 和 data/test/ 目錄")
    logger.info("2. 運行 python train.py --train_data ./data/train/ 進行模型訓練")
    logger.info("3. 運行 python evaluate.py --model_dir ./models/ --test_data ./data/test/ 進行模型評估")

if __name__ == "__main__":
    main()
