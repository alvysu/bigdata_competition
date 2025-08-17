# -*- coding: utf-8 -*-
"""
特徵工程模組
"""

import pandas as pd
import numpy as np
from typing import List, Tuple, Dict, Optional
import logging
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from config import FEATURE_CONFIG

# 設定日誌
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class FeatureEngineer:
    """特徵工程類別"""
    
    def __init__(self):
        """初始化特徵工程器"""
        self.window_size = FEATURE_CONFIG['window_size']
        self.lag_features = FEATURE_CONFIG['lag_features']
        self.rolling_features = FEATURE_CONFIG['rolling_features']
        self.temp_threshold = FEATURE_CONFIG['temperature_threshold']
        self.disp_threshold = FEATURE_CONFIG['displacement_threshold']
        
        # 初始化標準化器
        self.scaler_X = StandardScaler()
        self.scaler_y = StandardScaler()
        
    def create_lag_features(self, df: pd.DataFrame, columns: List[str], lags: List[int]) -> pd.DataFrame:
        """
        創建滯後特徵
        
        Args:
            df: 數據框
            columns: 要創建滯後特徵的欄位
            lags: 滯後時間點列表
            
        Returns:
            包含滯後特徵的數據框
        """
        logger.info(f"創建滯後特徵，欄位: {columns}, 滯後時間: {lags}")
        
        result_df = df.copy()
        
        for col in columns:
            for lag in lags:
                lag_col_name = f"{col}_lag_{lag}"
                result_df[lag_col_name] = df[col].shift(lag)
                
        # 移除包含NaN的行
        result_df = result_df.dropna()
        
        logger.info(f"滯後特徵創建完成，數據框形狀: {result_df.shape}")
        return result_df
    
    def create_rolling_features(self, df: pd.DataFrame, columns: List[str], window: int, 
                               features: List[str]) -> pd.DataFrame:
        """
        創建滾動統計特徵
        
        Args:
            df: 數據框
            columns: 要創建滾動特徵的欄位
            window: 滾動窗口大小
            features: 統計特徵類型
            
        Returns:
            包含滾動特徵的數據框
        """
        logger.info(f"創建滾動特徵，欄位: {columns}, 窗口大小: {window}")
        
        result_df = df.copy()
        
        for col in columns:
            for feature in features:
                if feature == 'mean':
                    result_df[f"{col}_rolling_mean_{window}"] = df[col].rolling(window=window).mean()
                elif feature == 'std':
                    result_df[f"{col}_rolling_std_{window}"] = df[col].rolling(window=window).std()
                elif feature == 'min':
                    result_df[f"{col}_rolling_min_{window}"] = df[col].rolling(window=window).min()
                elif feature == 'max':
                    result_df[f"{col}_rolling_max_{window}"] = df[col].rolling(window=window).max()
                elif feature == 'median':
                    result_df[f"{col}_rolling_median_{window}"] = df[col].rolling(window=window).median()
                elif feature == 'var':
                    result_df[f"{col}_rolling_var_{window}"] = df[col].rolling(window=window).var()
        
        # 移除包含NaN的行
        result_df = result_df.dropna()
        
        logger.info(f"滾動特徵創建完成，數據框形狀: {result_df.shape}")
        return result_df
    
    def create_difference_features(self, df: pd.DataFrame, columns: List[str]) -> pd.DataFrame:
        """
        創建差分特徵
        
        Args:
            df: 數據框
            columns: 要創建差分特徵的欄位
            
        Returns:
            包含差分特徵的數據框
        """
        logger.info(f"創建差分特徵，欄位: {columns}")
        
        result_df = df.copy()
        
        for col in columns:
            # 一階差分
            result_df[f"{col}_diff_1"] = df[col].diff(1)
            # 二階差分
            result_df[f"{col}_diff_2"] = df[col].diff(2)
            
        # 移除包含NaN的行
        result_df = result_df.dropna()
        
        logger.info(f"差分特徵創建完成，數據框形狀: {result_df.shape}")
        return result_df
    
    def create_interaction_features(self, df: pd.DataFrame, temp_columns: List[str]) -> pd.DataFrame:
        """
        創建溫度交互特徵
        
        Args:
            df: 數據框
            temp_columns: 溫度欄位列表
            
        Returns:
            包含交互特徵的數據框
        """
        logger.info(f"創建溫度交互特徵，欄位數量: {len(temp_columns)}")
        
        result_df = df.copy()
        
        # 創建溫度乘積特徵
        for i in range(len(temp_columns)):
            for j in range(i+1, len(temp_columns)):
                col1, col2 = temp_columns[i], temp_columns[j]
                result_df[f"{col1}_{col2}_product"] = df[col1] * df[col2]
                # 避免除零和無窮大值
                ratio = df[col1] / (df[col2] + 1e-8)
                ratio = np.where(np.isinf(ratio), 0, ratio)
                ratio = np.where(np.isnan(ratio), 0, ratio)
                result_df[f"{col1}_{col2}_ratio"] = ratio
        
        # 創建溫度統計特徵
        temp_data = df[temp_columns]
        result_df['temp_mean'] = temp_data.mean(axis=1)
        result_df['temp_std'] = temp_data.std(axis=1)
        result_df['temp_max'] = temp_data.max(axis=1)
        result_df['temp_min'] = temp_data.min(axis=1)
        result_df['temp_range'] = result_df['temp_max'] - result_df['temp_min']
        
        # 清理無窮大和NaN值
        for col in result_df.columns:
            if col.startswith(('temp_', 'PT', 'TC', 'Motor', 'Spindle')):
                result_df[col] = result_df[col].replace([np.inf, -np.inf], 0)
                result_df[col] = result_df[col].fillna(0)
        
        logger.info(f"交互特徵創建完成，數據框形狀: {result_df.shape}")
        return result_df
    
    def create_threshold_features(self, df: pd.DataFrame, temp_columns: List[str], 
                                disp_columns: List[str]) -> pd.DataFrame:
        """
        創建閾值特徵
        
        Args:
            df: 數據框
            temp_columns: 溫度欄位列表
            disp_columns: 變位量欄位列表
            
        Returns:
            包含閾值特徵的數據框
        """
        logger.info("創建閾值特徵")
        
        result_df = df.copy()
        
        # 溫度閾值特徵
        for col in temp_columns:
            result_df[f"{col}_above_threshold"] = (df[col] > self.temp_threshold).astype(int)
            threshold_ratio = df[col] / self.temp_threshold
            threshold_ratio = np.where(np.isinf(threshold_ratio), 0, threshold_ratio)
            threshold_ratio = np.where(np.isnan(threshold_ratio), 0, threshold_ratio)
            result_df[f"{col}_threshold_ratio"] = threshold_ratio
        
        # 變位量閾值特徵
        for col in disp_columns:
            result_df[f"{col}_above_threshold"] = (abs(df[col]) > self.disp_threshold).astype(int)
            threshold_ratio = abs(df[col]) / self.disp_threshold
            threshold_ratio = np.where(np.isinf(threshold_ratio), 0, threshold_ratio)
            threshold_ratio = np.where(np.isnan(threshold_ratio), 0, threshold_ratio)
            result_df[f"{col}_threshold_ratio"] = threshold_ratio
        
        logger.info(f"閾值特徵創建完成，數據框形狀: {result_df.shape}")
        return result_df
    
    def create_time_features(self, df: pd.DataFrame, time_column: str) -> pd.DataFrame:
        """
        創建時間特徵
        
        Args:
            df: 數據框
            time_column: 時間欄位名稱
            
        Returns:
            包含時間特徵的數據框
        """
        logger.info(f"創建時間特徵，時間欄位: {time_column}")
        
        result_df = df.copy()
        
        if time_column in result_df.columns:
            try:
                # 轉換為datetime
                result_df[time_column] = pd.to_datetime(result_df[time_column])
                
                # 提取時間特徵
                result_df['hour'] = result_df[time_column].dt.hour
                result_df['minute'] = result_df[time_column].dt.minute
                result_df['second'] = result_df[time_column].dt.second
                result_df['time_since_start'] = (result_df[time_column] - result_df[time_column].min()).dt.total_seconds()
                
                # 週期性特徵
                result_df['hour_sin'] = np.sin(2 * np.pi * result_df['hour'] / 24)
                result_df['hour_cos'] = np.cos(2 * np.pi * result_df['hour'] / 24)
                result_df['minute_sin'] = np.sin(2 * np.pi * result_df['minute'] / 60)
                result_df['minute_cos'] = np.cos(2 * np.pi * result_df['minute'] / 60)
                
            except Exception as e:
                logger.warning(f"時間特徵創建失敗: {e}")
        
        logger.info(f"時間特徵創建完成，數據框形狀: {result_df.shape}")
        return result_df
    
    def scale_features(self, X_train: np.ndarray, X_test: Optional[np.ndarray] = None, 
                      y_train: Optional[np.ndarray] = None, y_test: Optional[np.ndarray] = None,
                      scale_targets: bool = True) -> Tuple[np.ndarray, Optional[np.ndarray], 
                                                         Optional[np.ndarray], Optional[np.ndarray]]:
        """
        特徵標準化
        
        Args:
            X_train: 訓練集特徵
            X_test: 測試集特徵
            y_train: 訓練集目標
            y_test: 測試集目標
            scale_targets: 是否標準化目標變數
            
        Returns:
            標準化後的特徵和目標
        """
        logger.info("開始特徵標準化...")
        
        # 標準化特徵
        X_train_scaled = self.scaler_X.fit_transform(X_train)
        X_test_scaled = None
        if X_test is not None:
            X_test_scaled = self.scaler_X.transform(X_test)
        
        # 標準化目標變數
        y_train_scaled = None
        y_test_scaled = None
        if scale_targets and y_train is not None:
            y_train_scaled = self.scaler_y.fit_transform(y_train)
            if y_test is not None:
                y_test_scaled = self.scaler_y.transform(y_test)
        
        logger.info("特徵標準化完成")
        return X_train_scaled, X_test_scaled, y_train_scaled, y_test_scaled
    
    def engineer_all_features(self, df: pd.DataFrame, temp_columns: List[str], 
                            disp_columns: List[str], time_column: str) -> pd.DataFrame:
        """
        創建所有特徵
        
        Args:
            df: 原始數據框
            temp_columns: 溫度欄位列表
            disp_columns: 變位量欄位列表
            time_column: 時間欄位名稱
            
        Returns:
            包含所有特徵的數據框
        """
        logger.info("開始創建所有特徵...")
        
        # 創建各種特徵
        result_df = df.copy()
        
        # 1. 滯後特徵
        all_columns = temp_columns + disp_columns
        result_df = self.create_lag_features(result_df, all_columns, self.lag_features)
        
        # 2. 滾動特徵
        result_df = self.create_rolling_features(result_df, all_columns, self.window_size, self.rolling_features)
        
        # 3. 差分特徵
        result_df = self.create_difference_features(result_df, all_columns)
        
        # 4. 交互特徵
        result_df = self.create_interaction_features(result_df, temp_columns)
        
        # 5. 閾值特徵
        result_df = self.create_threshold_features(result_df, temp_columns, disp_columns)
        
        # 6. 時間特徵
        result_df = self.create_time_features(result_df, time_column)
        
        # 移除包含NaN的行
        # 只移除完全為NaN的行，而不是包含任何NaN的行
        result_df = result_df.dropna(how='all')
        
        # 對於特徵列，用前向填充處理NaN值
        feature_columns = [col for col in result_df.columns if col not in [time_column] + temp_columns + disp_columns]
        if feature_columns:
            result_df[feature_columns] = result_df[feature_columns].fillna(method='ffill')
            # 如果還有NaN值，用0填充
            result_df[feature_columns] = result_df[feature_columns].fillna(0)
        
        logger.info(f"所有特徵創建完成，最終數據框形狀: {result_df.shape}")
        return result_df
    
    def get_feature_importance(self, model, feature_names: List[str]) -> pd.DataFrame:
        """
        獲取特徵重要性
        
        Args:
            model: 訓練好的模型
            feature_names: 特徵名稱列表
            
        Returns:
            特徵重要性數據框
        """
        if hasattr(model, 'feature_importances_'):
            importance = model.feature_importances_
        elif hasattr(model, 'coef_'):
            importance = np.abs(model.coef_)
            if len(importance.shape) > 1:
                importance = np.mean(importance, axis=0)
        else:
            logger.warning("模型沒有特徵重要性屬性")
            return pd.DataFrame()
        
        feature_importance_df = pd.DataFrame({
            'feature': feature_names,
            'importance': importance
        }).sort_values('importance', ascending=False)
        
        return feature_importance_df

def main():
    """主函數 - 用於測試"""
    # 創建示例數據
    np.random.seed(42)
    n_samples = 1000
    
    # 創建示例溫度數據
    temp_data = np.random.normal(50, 10, (n_samples, 24))
    disp_data = np.random.normal(0, 0.05, (n_samples, 2))
    
    # 創建示例數據框
    temp_columns = [f"Temp.{i}" for i in range(1, 25)]
    disp_columns = ['Disp.X', 'Disp.Z']
    
    df = pd.DataFrame(temp_data, columns=temp_columns)
    df[disp_columns] = disp_data
    df['Time'] = pd.date_range('2024-01-01', periods=n_samples, freq='1S')
    
    print(f"原始數據框形狀: {df.shape}")
    
    # 初始化特徵工程器
    feature_engineer = FeatureEngineer()
    
    # 創建所有特徵
    engineered_df = feature_engineer.engineer_all_features(df, temp_columns, disp_columns, 'Time')
    
    print(f"特徵工程後數據框形狀: {engineered_df.shape}")
    print(f"新增特徵數量: {engineered_df.shape[1] - df.shape[1]}")

if __name__ == "__main__":
    main()
