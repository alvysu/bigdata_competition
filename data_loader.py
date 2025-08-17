# -*- coding: utf-8 -*-
"""
數據載入和預處理模組
"""

import os
import pandas as pd
import numpy as np
from typing import List, Tuple, Dict, Optional
import logging
from pathlib import Path
from config import DATA_CONFIG

# 設定日誌
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class DataLoader:
    """數據載入器類別"""
    
    def __init__(self, data_path: str):
        """
        初始化數據載入器
        
        Args:
            data_path: 數據檔案路徑
        """
        self.data_path = Path(data_path)
        self.temp_sensor_count = DATA_CONFIG['temp_sensor_count']
        self.displacement_columns = DATA_CONFIG['displacement_columns']
        self.time_column = DATA_CONFIG['time_column']
        
    def load_csv_files(self, file_pattern: str = "*.csv") -> List[pd.DataFrame]:
        """
        載入指定路徑下的所有CSV檔案
        
        Args:
            file_pattern: 檔案模式
            
        Returns:
            載入的數據框列表
        """
        csv_files = list(self.data_path.glob(file_pattern))
        logger.info(f"找到 {len(csv_files)} 個CSV檔案")
        
        dataframes = []
        for file_path in csv_files:
            try:
                df = pd.read_csv(file_path)
                df['file_name'] = file_path.stem
                dataframes.append(df)
                logger.info(f"成功載入: {file_path.name}, 形狀: {df.shape}")
            except Exception as e:
                logger.error(f"載入檔案 {file_path.name} 失敗: {e}")
                
        return dataframes
    
    def combine_dataframes(self, dataframes: List[pd.DataFrame]) -> pd.DataFrame:
        """
        合併多個數據框
        
        Args:
            dataframes: 數據框列表
            
        Returns:
            合併後的數據框
        """
        if not dataframes:
            raise ValueError("沒有數據框可以合併")
            
        combined_df = pd.concat(dataframes, ignore_index=True)
        logger.info(f"合併後數據框形狀: {combined_df.shape}")
        return combined_df
    
    def get_temperature_columns(self, df: pd.DataFrame) -> List[str]:
        """
        獲取溫度欄位名稱
        
        Args:
            df: 數據框
            
        Returns:
            溫度欄位名稱列表
        """
        # 定義溫度相關欄位模式
        temperature_patterns = [
            'PT', 'TC',  # 壓力傳感器和溫度傳感器
            'Motor',      # 馬達溫度
            'Spindle'     # 主軸
        ]
        
        temperature_cols = []
        for col in df.columns:
            if any(pattern in col for pattern in temperature_patterns):
                temperature_cols.append(col)
        
        # 排除時間和變位量欄位
        temperature_cols = [col for col in temperature_cols 
                          if col not in [self.time_column] + self.displacement_columns]
        
        logger.info(f"找到溫度欄位: {temperature_cols}")
        return temperature_cols
    
    def get_displacement_columns(self, df: pd.DataFrame) -> List[str]:
        """
        獲取變位量欄位名稱
        
        Args:
            df: 數據框
            
        Returns:
            變位量欄位名稱列表
        """
        displacement_cols = [col for col in df.columns if col in self.displacement_columns]
        
        if not displacement_cols:
            # 嘗試其他可能的命名模式
            displacement_cols = [col for col in df.columns if 'disp' in col.lower() or '變位' in col]
            
        logger.info(f"找到變位量欄位: {displacement_cols}")
        return displacement_cols
    
    def preprocess_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        數據預處理
        
        Args:
            df: 原始數據框
            
        Returns:
            預處理後的數據框
        """
        logger.info("開始數據預處理...")
        
        # 複製數據框避免修改原始數據
        processed_df = df.copy()
        
        # 處理時間欄位
        if self.time_column in processed_df.columns:
            try:
                processed_df[self.time_column] = pd.to_datetime(processed_df[self.time_column])
                processed_df = processed_df.sort_values(self.time_column)
            except Exception as e:
                logger.warning(f"時間欄位處理失敗: {e}")
        
        # 獲取特徵欄位
        temp_columns = self.get_temperature_columns(processed_df)
        disp_columns = self.get_displacement_columns(processed_df)
        
        # 檢查缺失值
        missing_info = processed_df[temp_columns + disp_columns].isnull().sum()
        logger.info(f"缺失值統計:\n{missing_info}")
        
        # 處理缺失值 - 使用前向填充
        processed_df[temp_columns + disp_columns] = processed_df[temp_columns + disp_columns].fillna(method='ffill')
        
        # 檢查異常值
        for col in temp_columns + disp_columns:
            Q1 = processed_df[col].quantile(0.25)
            Q3 = processed_df[col].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            
            outliers = ((processed_df[col] < lower_bound) | (processed_df[col] > upper_bound)).sum()
            if outliers > 0:
                logger.info(f"欄位 {col} 發現 {outliers} 個異常值")
        
        logger.info("數據預處理完成")
        return processed_df
    
    def split_train_test(self, df: pd.DataFrame, test_size: float = 0.2) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        分割訓練集和測試集
        
        Args:
            df: 數據框
            test_size: 測試集比例
            
        Returns:
            訓練集和測試集
        """
        # 按時間順序分割
        split_idx = int(len(df) * (1 - test_size))
        train_df = df.iloc[:split_idx].copy()
        test_df = df.iloc[split_idx:].copy()
        
        logger.info(f"訓練集大小: {len(train_df)}, 測試集大小: {len(test_df)}")
        return train_df, test_df
    
    def prepare_features_targets(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """
        準備特徵和目標變數
        
        Args:
            df: 數據框
            
        Returns:
            特徵矩陣和目標矩陣
        """
        temp_columns = self.get_temperature_columns(df)
        disp_columns = self.get_displacement_columns(df)
        
        if not temp_columns or not disp_columns:
            raise ValueError("無法找到溫度或變位量欄位")
        
        # 準備特徵 (溫度數據)
        X = df[temp_columns].values
        
        # 準備目標 (變位量數據)
        y = df[disp_columns].values
        
        logger.info(f"特徵矩陣形狀: {X.shape}, 目標矩陣形狀: {y.shape}")
        return X, y

def main():
    """主函數 - 用於測試"""
    # 測試數據載入器
    data_loader = DataLoader("./data/train/")
    
    # 載入數據
    dataframes = data_loader.load_csv_files()
    
    if dataframes:
        # 合併數據
        combined_df = data_loader.combine_dataframes(dataframes)
        
        # 預處理數據
        processed_df = data_loader.preprocess_data(combined_df)
        
        # 準備特徵和目標
        X, y = data_loader.prepare_features_targets(processed_df)
        
        print(f"數據載入完成！")
        print(f"特徵矩陣形狀: {X.shape}")
        print(f"目標矩陣形狀: {y.shape}")

if __name__ == "__main__":
    main()
