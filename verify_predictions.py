# -*- coding: utf-8 -*-
"""
驗證所有檔案的預測結果
"""

import os
import pandas as pd
import numpy as np

def main():
    """主函數"""
    print("開始驗證預測結果...")
    
    # 檢查114999_Answer_csv資料夾
    answer_data_path = "114999_Answer_csv"
    if not os.path.exists(answer_data_path):
        print(f"答案資料路徑不存在: {answer_data_path}")
        return
    
    # 列出所有CSV檔案
    csv_files = [f for f in os.listdir(answer_data_path) if f.endswith('.csv')]
    csv_files.sort()
    print(f"找到 {len(csv_files)} 個CSV檔案")
    
    # 檢查每個檔案的預測結果
    for i, csv_file in enumerate(csv_files):
        if csv_file.endswith('_backup.csv'):
            continue  # 跳過備份檔案
            
        file_path = os.path.join(answer_data_path, csv_file)
        print(f"\n{i+1}. 檢查檔案: {csv_file}")
        
        try:
            df = pd.read_csv(file_path)
            print(f"   檔案形狀: {df.shape}")
            print(f"   欄位數量: {len(df.columns)}")
            
            # 檢查是否有Disp. X和Disp. Z欄位
            if 'Disp. X' in df.columns and 'Disp. Z' in df.columns:
                # 檢查預測結果的完整性
                disp_x_non_null = df['Disp. X'].notna().sum()
                disp_z_non_null = df['Disp. Z'].notna().sum()
                total_rows = len(df)
                
                print(f"   總行數: {total_rows}")
                print(f"   Disp. X 非空值: {disp_x_non_null}")
                print(f"   Disp. Z 非空值: {disp_z_non_null}")
                
                if disp_x_non_null == total_rows and disp_z_non_null == total_rows:
                    print(f"   ✅ 預測完整 - 所有 {total_rows} 行都有預測結果")
                    
                    # 顯示預測範圍
                    disp_x_min, disp_x_max = df['Disp. X'].min(), df['Disp. X'].max()
                    disp_z_min, disp_z_max = df['Disp. Z'].min(), df['Disp. Z'].max()
                    print(f"   X軸預測範圍: {disp_x_min:.6f} ~ {disp_x_max:.6f}")
                    print(f"   Z軸預測範圍: {disp_z_min:.6f} ~ {disp_z_max:.6f}")
                    
                    # 顯示前幾行和後幾行
                    print(f"   前3行Disp. X: {df['Disp. X'].head(3).tolist()}")
                    print(f"   後3行Disp. X: {df['Disp. Z'].tail(3).tolist()}")
                else:
                    print(f"   ❌ 預測不完整 - 只有部分行有預測結果")
            else:
                print(f"   ❌ 缺少位移欄位")
                
        except Exception as e:
            print(f"   ❌ 讀取檔案失敗: {e}")
    
    print("\n驗證完成")

if __name__ == "__main__":
    main()
