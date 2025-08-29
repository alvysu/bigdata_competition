# -*- coding: utf-8 -*-
"""
調試資料載入問題
"""

import os
import pandas as pd
import numpy as np
from data_loader import DataLoader
from config import DATA_CONFIG

def main():
    """主函數"""
    print("開始調試資料載入...")
    
    # 檢查114999_Answer_csv資料夾
    answer_data_path = "114999_Answer_csv"
    if not os.path.exists(answer_data_path):
        print(f"答案資料路徑不存在: {answer_data_path}")
        return
    
    # 列出所有CSV檔案
    csv_files = [f for f in os.listdir(answer_data_path) if f.endswith('.csv')]
    print(f"找到 {len(csv_files)} 個CSV檔案")
    
    # 檢查第一個檔案的詳細情況
    if len(csv_files) > 0:
        first_file = csv_files[0]
        file_path = os.path.join(answer_data_path, first_file)
        print(f"\n檢查檔案: {first_file}")
        
        # 直接讀取檔案
        df_direct = pd.read_csv(file_path)
        print(f"直接讀取 - 形狀: {df_direct.shape}")
        print(f"直接讀取 - 欄位: {list(df_direct.columns)}")
        
        # 使用DataLoader讀取
        answer_loader = DataLoader(answer_data_path)
        dataframes = answer_loader.load_csv_files()
        
        if dataframes:
            print(f"\nDataLoader載入 - 檔案數量: {len(dataframes)}")
            first_df = dataframes[0]
            print(f"DataLoader載入 - 第一個檔案形狀: {first_df.shape}")
            print(f"DataLoader載入 - 第一個檔案欄位: {list(first_df.columns)}")
            
            # 檢查是否有file_name欄位
            if 'file_name' in first_df.columns:
                print(f"發現file_name欄位，唯一值: {first_df['file_name'].unique()}")
            
            # 檢查溫度欄位
            temp_cols = answer_loader.get_temperature_columns(first_df)
            print(f"溫度欄位數量: {len(temp_cols)}")
            print(f"溫度欄位: {temp_cols}")
            
            # 檢查位移欄位
            disp_cols = answer_loader.get_displacement_columns(first_df)
            print(f"位移欄位數量: {len(disp_cols)}")
            print(f"位移欄位: {disp_cols}")
            
            # 檢查資料的完整性
            print(f"\n資料完整性檢查:")
            print(f"總行數: {len(first_df)}")
            print(f"非空行數 (Disp. X): {first_df['Disp. X'].notna().sum()}")
            print(f"非空行數 (Disp. Z): {first_df['Disp. Z'].notna().sum()}")
            
            # 檢查前幾行和後幾行
            print(f"\n前5行Disp. X值:")
            print(first_df['Disp. X'].head())
            print(f"\n後5行Disp. X值:")
            print(first_df['Disp. X'].tail())
            
        else:
            print("DataLoader沒有載入到任何檔案")
    
    print("\n調試完成")

if __name__ == "__main__":
    main()
