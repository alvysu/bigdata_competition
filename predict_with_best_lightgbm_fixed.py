# -*- coding: utf-8 -*-
"""
使用最佳參數訓練LightGBM模型並對114999_Answer_csv資料夾中的資料進行預測 - 修正版
"""

import os
import logging
import pandas as pd
import numpy as np
from pathlib import Path
import joblib
from models import LightGBMModel
from data_loader import DataLoader
from feature_engineering import FeatureEngineer
from config import DATA_CONFIG

# 設定日誌
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('lightgbm_prediction_fixed.log', encoding='utf-8'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

def main():
    """主函數"""
    logger.info("開始使用最佳參數訓練LightGBM模型...")
    
    # 最佳參數
    best_params = {
        'n_estimators': 663,
        'max_depth': 9,
        'learning_rate': 0.040314226041984536,
        'subsample': 0.9706657051778311,
        'colsample_bytree': 0.9884762261851507,
        'reg_alpha': 0.015499652439325731,
        'reg_lambda': 1.6335558502952443,
        'num_leaves': 212
    }
    
    logger.info(f"使用最佳參數: {best_params}")
    
    # 檢查訓練資料是否存在
    train_data_path = "data/train"
    if not os.path.exists(train_data_path):
        logger.error(f"訓練資料路徑不存在: {train_data_path}")
        return
    
    # 載入訓練資料
    logger.info("載入訓練資料...")
    train_loader = DataLoader(train_data_path)
    train_dataframes = train_loader.load_csv_files()
    
    if not train_dataframes:
        logger.error("沒有找到訓練資料")
        return
    
    # 合併訓練資料
    train_combined = train_loader.combine_dataframes(train_dataframes)
    logger.info(f"訓練資料形狀: {train_combined.shape}")
    
    # 特徵工程
    logger.info("進行特徵工程...")
    feature_engineer = FeatureEngineer()
    
    # 獲取溫度欄位
    temp_cols = train_loader.get_temperature_columns(train_combined)
    logger.info(f"溫度欄位數量: {len(temp_cols)}")
    
    # 準備訓練特徵和目標
    X_train = train_combined[temp_cols].values
    y_train = train_combined[DATA_CONFIG['displacement_columns']].values
    
    # 處理缺失值
    X_train = np.nan_to_num(X_train, nan=0.0)
    y_train = np.nan_to_num(y_train, nan=0.0)
    
    logger.info(f"訓練特徵形狀: {X_train.shape}")
    logger.info(f"訓練目標形狀: {y_train.shape}")
    
    # 創建並訓練LightGBM模型
    logger.info("創建LightGBM模型...")
    lightgbm_model = LightGBMModel(best_params)
    
    logger.info("開始訓練模型...")
    lightgbm_model.train(X_train, y_train)
    logger.info("模型訓練完成")
    
    # 保存模型
    model_save_path = "models/best_lightgbm_model_fixed.joblib"
    os.makedirs("models", exist_ok=True)
    joblib.dump(lightgbm_model, model_save_path)
    logger.info(f"模型已保存到: {model_save_path}")
    
    # 載入114999_Answer_csv資料夾中的資料進行預測
    logger.info("開始載入114999_Answer_csv資料夾中的資料...")
    answer_data_path = "114999_Answer_csv"
    
    if not os.path.exists(answer_data_path):
        logger.error(f"答案資料路徑不存在: {answer_data_path}")
        return
    
    # 獲取所有CSV檔案路徑
    csv_files = [f for f in os.listdir(answer_data_path) if f.endswith('.csv')]
    csv_files.sort()  # 確保順序一致
    logger.info(f"找到 {len(csv_files)} 個CSV檔案")
    
    # 對每個檔案進行預測
    processed_files = 0
    
    for i, csv_file in enumerate(csv_files):
        logger.info(f"處理檔案 {i+1}/{len(csv_files)}: {csv_file}")
        
        # 構建完整檔案路徑
        file_path = os.path.join(answer_data_path, csv_file)
        
        try:
            # 直接讀取CSV檔案
            df = pd.read_csv(file_path)
            logger.info(f"檔案 {csv_file} 載入成功，形狀: {df.shape}")
            
            # 獲取溫度欄位
            temp_cols_answer = train_loader.get_temperature_columns(df)
            
            if len(temp_cols_answer) != len(temp_cols):
                logger.warning(f"檔案 {csv_file} 的溫度欄位數量不匹配，跳過")
                continue
            
            # 準備預測特徵
            X_pred = df[temp_cols_answer].values
            X_pred = np.nan_to_num(X_pred, nan=0.0)
            
            logger.info(f"預測特徵形狀: {X_pred.shape}")
            
            # 進行預測
            predictions = lightgbm_model.predict(X_pred)
            logger.info(f"預測完成，結果形狀: {predictions.shape}")
            
            # 直接用預測結果替換原始欄位
            df['Disp. X'] = predictions[:, 0]
            df['Disp. Z'] = predictions[:, 1]
            
            # 移除所有新增的欄位，只保留原始欄位
            original_columns = ['Time', 'PT01', 'PT02', 'PT03', 'PT04', 'PT05', 'PT06', 'PT07', 'PT08', 'PT09', 'PT10', 'PT11', 'PT12', 'PT13', 'TC01', 'TC02', 'TC03', 'TC04', 'TC05', 'TC06', 'TC07', 'TC08', 'Spindle Motor', 'X Motor', 'Z Motor', 'Disp. X', 'Disp. Z']
            
            # 只保留原始欄位
            df_clean = df[original_columns].copy()
            
            # 保存到原檔案位置，保持原有欄位順序
            df_clean.to_csv(file_path, index=False, encoding='utf-8-sig')
            
            processed_files += 1
            logger.info(f"檔案 {csv_file} 預測完成並保存，樣本數: {len(predictions)}")
            
            # 驗證保存結果
            df_verify = pd.read_csv(file_path)
            logger.info(f"驗證: 保存後檔案形狀: {df_verify.shape}")
            logger.info(f"驗證: Disp. X 非空值數量: {df_verify['Disp. X'].notna().sum()}")
            logger.info(f"驗證: Disp. Z 非空值數量: {df_verify['Disp. Z'].notna().sum()}")
            
        except Exception as e:
            logger.error(f"檔案 {csv_file} 處理失敗: {e}")
            import traceback
            traceback.print_exc()
    
    if processed_files > 0:
        logger.info(f"成功處理 {processed_files} 個檔案")
        logger.info("所有預測結果已直接添加到原始檔案中")
        
        # 顯示第一個處理的檔案的預測結果摘要
        if len(csv_files) > 0:
            first_file_path = os.path.join(answer_data_path, csv_files[0])
            first_df = pd.read_csv(first_file_path)
            logger.info("預測結果摘要:")
            logger.info(f"X軸位移預測範圍: {first_df['Disp. X'].min():.6f} ~ {first_df['Disp. X'].max():.6f}")
            logger.info(f"Z軸位移預測範圍: {first_df['Disp. Z'].min():.6f} ~ {first_df['Disp. Z'].max():.6f}")
            
            # 顯示前幾行預測結果
            logger.info("\n前5行預測結果:")
            print(first_df[['Disp. X', 'Disp. Z']].head())
            
            # 顯示後幾行預測結果
            logger.info("\n後5行預測結果:")
            print(first_df[['Disp. X', 'Disp. Z']].tail())
        
    else:
        logger.error("沒有成功處理任何檔案")
    
    logger.info("程式執行完成")

if __name__ == "__main__":
    main()
