# -*- coding: utf-8 -*-
"""
調試預測過程的每個步驟
"""

import os
import pandas as pd
import numpy as np
import joblib
from models import LightGBMModel
from data_loader import DataLoader
from config import DATA_CONFIG

def main():
    """主函數"""
    print("開始調試預測過程...")
    
    # 檢查模型是否存在
    model_path = "models/best_lightgbm_model.joblib"
    if not os.path.exists(model_path):
        print(f"模型檔案不存在: {model_path}")
        return
    
    # 載入模型
    print("載入訓練好的模型...")
    lightgbm_model = joblib.load(model_path)
    print("模型載入成功")
    
    # 載入114999_Answer_csv資料夾中的資料
    answer_data_path = "114999_Answer_csv"
    answer_loader = DataLoader(answer_data_path)
    answer_dataframes = answer_loader.load_csv_files()
    
    if not answer_dataframes:
        print("沒有找到答案資料")
        return
    
    print(f"找到 {len(answer_dataframes)} 個答案資料檔案")
    
    # 檢查第一個檔案
    first_df = answer_dataframes[0]
    print(f"\n第一個檔案形狀: {first_df.shape}")
    print(f"第一個檔案欄位: {list(first_df.columns)}")
    
    # 獲取溫度欄位
    temp_cols = answer_loader.get_temperature_columns(first_df)
    print(f"溫度欄位數量: {len(temp_cols)}")
    
    # 準備預測特徵
    print("\n準備預測特徵...")
    X_pred = first_df[temp_cols].values
    print(f"特徵矩陣形狀: {X_pred.shape}")
    
    # 檢查缺失值
    print(f"特徵矩陣缺失值數量: {np.isnan(X_pred).sum()}")
    
    # 處理缺失值
    X_pred_clean = np.nan_to_num(X_pred, nan=0.0)
    print(f"處理缺失值後的特徵矩陣形狀: {X_pred_clean.shape}")
    
    # 進行預測
    print("\n開始預測...")
    try:
        predictions = lightgbm_model.predict(X_pred_clean)
        print(f"預測結果形狀: {predictions.shape}")
        print(f"預測結果範圍:")
        print(f"  X軸: {predictions[:, 0].min():.6f} ~ {predictions[:, 0].max():.6f}")
        print(f"  Z軸: {predictions[:, 1].min():.6f} ~ {predictions[:, 1].max():.6f}")
        
        # 檢查預測結果的完整性
        print(f"\n預測結果完整性檢查:")
        print(f"總預測數: {len(predictions)}")
        print(f"非空預測數 (X軸): {np.sum(~np.isnan(predictions[:, 0]))}")
        print(f"非空預測數 (Z軸): {np.sum(~np.isnan(predictions[:, 1]))}")
        
        # 檢查前幾行和後幾行預測結果
        print(f"\n前5行X軸預測結果:")
        print(predictions[:5, 0])
        print(f"\n後5行X軸預測結果:")
        print(predictions[-5:, 0])
        
        # 模擬替換原始欄位
        print(f"\n模擬替換原始欄位...")
        df_test = first_df.copy()
        
        # 直接用預測結果替換原始欄位
        df_test['Disp. X'] = predictions[:, 0]
        df_test['Disp. Z'] = predictions[:, 1]
        
        print(f"替換後資料形狀: {df_test.shape}")
        print(f"替換後Disp. X範圍: {df_test['Disp. X'].min():.6f} ~ {df_test['Disp. X'].max():.6f}")
        print(f"替換後Disp. Z範圍: {df_test['Disp. Z'].min():.6f} ~ {df_test['Disp. Z'].max():.6f}")
        
        # 檢查替換後的完整性
        print(f"\n替換後完整性檢查:")
        print(f"總行數: {len(df_test)}")
        print(f"非空行數 (Disp. X): {df_test['Disp. X'].notna().sum()}")
        print(f"非空行數 (Disp. Z): {df_test['Disp. Z'].notna().sum()}")
        
        # 檢查前幾行和後幾行
        print(f"\n前5行替換後的Disp. X值:")
        print(df_test['Disp. X'].head())
        print(f"\n後5行替換後的Disp. Z值:")
        print(df_test['Disp. Z'].tail())
        
    except Exception as e:
        print(f"預測失敗: {e}")
        import traceback
        traceback.print_exc()
    
    print("\n調試完成")

if __name__ == "__main__":
    main()
