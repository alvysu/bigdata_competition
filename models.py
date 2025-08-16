# -*- coding: utf-8 -*-
"""
機器學習和深度學習模型模組
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Any
import logging
import joblib
import os
from pathlib import Path

# 機器學習模型
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.svm import SVR
from sklearn.neural_network import MLPRegressor
from sklearn.model_selection import cross_val_score, GridSearchCV
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# 深度學習模型
try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers
    TENSORFLOW_AVAILABLE = True
except ImportError:
    TENSORFLOW_AVAILABLE = False
    logging.warning("TensorFlow未安裝，深度學習功能將不可用")

from config import MODEL_CONFIG, OUTPUT_CONFIG

# 設定日誌
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class MLModel:
    """機器學習模型基類"""
    
    def __init__(self, model_name: str, model_params: Dict[str, Any] = None):
        """
        初始化機器學習模型
        
        Args:
            model_name: 模型名稱
            model_params: 模型參數
        """
        self.model_name = model_name
        self.model_params = model_params or {}
        self.model = None
        self.is_trained = False
        
    def train(self, X_train: np.ndarray, y_train: np.ndarray) -> None:
        """
        訓練模型
        
        Args:
            X_train: 訓練特徵
            y_train: 訓練目標
        """
        raise NotImplementedError("子類必須實現train方法")
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        預測
        
        Args:
            X: 輸入特徵
            
        Returns:
            預測結果
        """
        if not self.is_trained:
            raise ValueError("模型尚未訓練")
        return self.model.predict(X)
    
    def evaluate(self, X: np.ndarray, y_true: np.ndarray) -> Dict[str, float]:
        """
        評估模型
        
        Args:
            X: 測試特徵
            y_true: 真實目標
            
        Returns:
            評估指標字典
        """
        if not self.is_trained:
            raise ValueError("模型尚未訓練")
            
        y_pred = self.predict(X)
        
        metrics = {}
        for i, target_name in enumerate(['Disp.X', 'Disp.Z']):
            metrics[f'{target_name}_mse'] = mean_squared_error(y_true[:, i], y_pred[:, i])
            metrics[f'{target_name}_mae'] = mean_absolute_error(y_true[:, i], y_pred[:, i])
            metrics[f'{target_name}_rmse'] = np.sqrt(metrics[f'{target_name}_mse'])
            metrics[f'{target_name}_r2'] = r2_score(y_true[:, i], y_pred[:, i])
        
        # 整體指標
        metrics['overall_mse'] = mean_squared_error(y_true, y_pred)
        metrics['overall_mae'] = mean_absolute_error(y_true, y_pred)
        metrics['overall_rmse'] = np.sqrt(metrics['overall_mse'])
        
        return metrics
    
    def save_model(self, filepath: str) -> None:
        """
        保存模型
        
        Args:
            filepath: 保存路徑
        """
        if self.model is not None:
            joblib.dump(self.model, filepath)
            logger.info(f"模型已保存到: {filepath}")
    
    def load_model(self, filepath: str) -> None:
        """
        載入模型
        
        Args:
            filepath: 模型檔案路徑
        """
        if os.path.exists(filepath):
            self.model = joblib.load(filepath)
            self.is_trained = True
            logger.info(f"模型已從 {filepath} 載入")
        else:
            raise FileNotFoundError(f"模型檔案不存在: {filepath}")

class RandomForestModel(MLModel):
    """隨機森林模型"""
    
    def __init__(self, model_params: Dict[str, Any] = None):
        super().__init__("RandomForest", model_params)
        self.model = RandomForestRegressor(**self.model_params)
    
    def train(self, X_train: np.ndarray, y_train: np.ndarray) -> None:
        """訓練隨機森林模型"""
        logger.info("開始訓練隨機森林模型...")
        self.model.fit(X_train, y_train)
        self.is_trained = True
        logger.info("隨機森林模型訓練完成")
    
    def get_feature_importance(self, feature_names: List[str]) -> pd.DataFrame:
        """獲取特徵重要性"""
        if not self.is_trained:
            raise ValueError("模型尚未訓練")
        
        importance_df = pd.DataFrame({
            'feature': feature_names,
            'importance': self.model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        return importance_df

class XGBoostModel(MLModel):
    """XGBoost模型"""
    
    def __init__(self, model_params: Dict[str, Any] = None):
        try:
            import xgboost as xgb
            super().__init__("XGBoost", model_params)
            self.model = xgb.XGBRegressor(**self.model_params)
        except ImportError:
            raise ImportError("請安裝xgboost套件: pip install xgboost")
    
    def train(self, X_train: np.ndarray, y_train: np.ndarray) -> None:
        """訓練XGBoost模型"""
        logger.info("開始訓練XGBoost模型...")
        self.model.fit(X_train, y_train)
        self.is_trained = True
        logger.info("XGBoost模型訓練完成")

class LightGBMModel(MLModel):
    """LightGBM模型"""
    
    def __init__(self, model_params: Dict[str, Any] = None):
        try:
            import lightgbm as lgb
            super().__init__("LightGBM", model_params)
            # 為X軸和Z軸分別創建模型
            self.model_x = lgb.LGBMRegressor(**self.model_params)
            self.model_z = lgb.LGBMRegressor(**self.model_params)
            self.model = None  # 保持兼容性
        except ImportError:
            raise ImportError("請安裝lightgbm套件: pip install lightgbm")
    
    def train(self, X_train: np.ndarray, y_train: np.ndarray) -> None:
        """訓練LightGBM模型"""
        logger.info("開始訓練LightGBM模型...")
        
        # 分別訓練X軸和Z軸模型
        y_train_x = y_train[:, 0]  # Disp.X
        y_train_z = y_train[:, 1]  # Disp.Z
        
        self.model_x.fit(X_train, y_train_x)
        self.model_z.fit(X_train, y_train_z)
        
        self.is_trained = True
        logger.info("LightGBM模型訓練完成")
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """預測"""
        if not self.is_trained:
            raise ValueError("模型尚未訓練")
        
        # 分別預測X軸和Z軸
        pred_x = self.model_x.predict(X).reshape(-1, 1)
        pred_z = self.model_z.predict(X).reshape(-1, 1)
        
        # 合併預測結果
        return np.hstack([pred_x, pred_z])
    
    def get_feature_importance(self, feature_names: List[str]) -> pd.DataFrame:
        """獲取特徵重要性（使用X軸模型的重要性）"""
        if not self.is_trained:
            raise ValueError("模型尚未訓練")
        
        importance_df = pd.DataFrame({
            'feature': feature_names,
            'importance': self.model_x.feature_importances_
        }).sort_values('importance', ascending=False)
        
        return importance_df

class DLModel:
    """深度學習模型基類"""
    
    def __init__(self, model_name: str, model_params: Dict[str, Any] = None):
        """
        初始化深度學習模型
        
        Args:
            model_name: 模型名稱
            model_params: 模型參數
        """
        if not TENSORFLOW_AVAILABLE:
            raise ImportError("TensorFlow未安裝，無法使用深度學習模型")
            
        self.model_name = model_name
        self.model_params = model_params or {}
        self.model = None
        self.is_trained = False
        self.history = None
        
    def build_model(self, input_shape: Tuple[int, ...], output_shape: int) -> None:
        """
        構建模型架構
        
        Args:
            input_shape: 輸入特徵形狀
            output_shape: 輸出目標數量
        """
        raise NotImplementedError("子類必須實現build_model方法")
    
    def train(self, X_train: np.ndarray, y_train: np.ndarray, 
              X_val: Optional[np.ndarray] = None, y_val: Optional[np.ndarray] = None) -> None:
        """
        訓練模型
        
        Args:
            X_train: 訓練特徵
            y_train: 訓練目標
            X_val: 驗證特徵
            y_val: 驗證目標
        """
        if self.model is None:
            raise ValueError("模型尚未構建")
        
        # 準備驗證數據
        validation_data = None
        if X_val is not None and y_val is not None:
            validation_data = (X_val, y_val)
        
        # 訓練模型
        self.history = self.model.fit(
            X_train, y_train,
            validation_data=validation_data,
            epochs=self.model_params.get('epochs', 100),
            batch_size=self.model_params.get('batch_size', 32),
            verbose=1
        )
        
        self.is_trained = True
        logger.info("深度學習模型訓練完成")
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """預測"""
        if not self.is_trained:
            raise ValueError("模型尚未訓練")
        return self.model.predict(X)
    
    def evaluate(self, X: np.ndarray, y_true: np.ndarray) -> Dict[str, float]:
        """評估模型"""
        if not self.is_trained:
            raise ValueError("模型尚未訓練")
            
        y_pred = self.predict(X)
        
        metrics = {}
        for i, target_name in enumerate(['Disp.X', 'Disp.Z']):
            metrics[f'{target_name}_mse'] = mean_squared_error(y_true[:, i], y_pred[:, i])
            metrics[f'{target_name}_mae'] = mean_absolute_error(y_true[:, i], y_pred[:, i])
            metrics[f'{target_name}_rmse'] = np.sqrt(metrics[f'{target_name}_mse'])
            metrics[f'{target_name}_r2'] = r2_score(y_true[:, i], y_pred[:, i])
        
        return metrics
    
    def save_model(self, filepath: str) -> None:
        """保存模型"""
        if self.model is not None:
            self.model.save(filepath)
            logger.info(f"模型已保存到: {filepath}")
    
    def load_model(self, filepath: str) -> None:
        """載入模型"""
        if os.path.exists(filepath):
            self.model = keras.models.load_model(filepath)
            self.is_trained = True
            logger.info(f"模型已從 {filepath} 載入")
        else:
            raise FileNotFoundError(f"模型檔案不存在: {filepath}")

class LSTMModel(DLModel):
    """LSTM模型"""
    
    def build_model(self, input_shape: Tuple[int, ...], output_shape: int) -> None:
        """構建LSTM模型"""
        logger.info("構建LSTM模型...")
        
        # 重塑輸入為3D (samples, timesteps, features)
        if len(input_shape) == 2:
            # 如果輸入是2D，假設每個樣本代表一個時間序列
            timesteps = 1
            features = input_shape[1]
        else:
            timesteps, features = input_shape[1], input_shape[2]
        
        # 使用配置中的units參數
        units = self.model_params.get('units', [128, 64, 32])
        if isinstance(units, list):
            lstm_units = units
        else:
            lstm_units = [units, units // 2, units // 4]
        
        self.model = keras.Sequential([
            layers.LSTM(
                units=lstm_units[0],
                return_sequences=True,
                input_shape=(timesteps, features),
                dropout=self.model_params.get('dropout', 0.3),
                recurrent_dropout=self.model_params.get('recurrent_dropout', 0.2)
            ),
            layers.LSTM(
                units=lstm_units[1],
                return_sequences=True,
                dropout=self.model_params.get('dropout', 0.3),
                recurrent_dropout=self.model_params.get('recurrent_dropout', 0.2)
            ),
            layers.LSTM(
                units=lstm_units[2],
                return_sequences=False,
                dropout=self.model_params.get('dropout', 0.3),
                recurrent_dropout=self.model_params.get('recurrent_dropout', 0.2)
            ),
            layers.Dropout(self.model_params.get('dropout', 0.3)),
            layers.Dense(32, activation='relu'),
            layers.Dropout(self.model_params.get('dropout', 0.3)),
            layers.Dense(output_shape)
        ])
        
        # 編譯模型
        optimizer = keras.optimizers.Adam(
            learning_rate=self.model_params.get('learning_rate', 0.001)
        )
        
        self.model.compile(
            optimizer=optimizer,
            loss='mse',
            metrics=['mae']
        )
        
        logger.info("LSTM模型構建完成")
    
    def train(self, X_train: np.ndarray, y_train: np.ndarray, 
              X_val: Optional[np.ndarray] = None, y_val: Optional[np.ndarray] = None) -> None:
        """訓練LSTM模型"""
        if self.model is None:
            raise ValueError("模型尚未構建")
        
        # 重塑輸入為3D (samples, timesteps, features)
        if len(X_train.shape) == 2:
            X_train_reshaped = X_train.reshape(X_train.shape[0], 1, X_train.shape[1])
            if X_val is not None:
                X_val_reshaped = X_val.reshape(X_val.shape[0], 1, X_val.shape[1])
            else:
                X_val_reshaped = None
        else:
            X_train_reshaped = X_train
            X_val_reshaped = X_val
        
        # 準備驗證數據
        validation_data = None
        if X_val_reshaped is not None and y_val is not None:
            validation_data = (X_val_reshaped, y_val)
        
        # 早停機制
        callbacks = []
        if self.model_params.get('patience', 20):
            early_stopping = keras.callbacks.EarlyStopping(
                monitor='val_loss',
                patience=self.model_params.get('patience', 20),
                restore_best_weights=True
            )
            callbacks.append(early_stopping)
        
        # 訓練模型
        self.history = self.model.fit(
            X_train_reshaped, y_train,
            validation_data=validation_data,
            epochs=self.model_params.get('epochs', 150),
            batch_size=self.model_params.get('batch_size', 64),
            callbacks=callbacks,
            verbose=1
        )
        
        self.is_trained = True
        logger.info("LSTM模型訓練完成")
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """預測"""
        if not self.is_trained:
            raise ValueError("模型尚未訓練")
        
        # 重塑輸入為3D
        if len(X.shape) == 2:
            X_reshaped = X.reshape(X.shape[0], 1, X.shape[1])
        else:
            X_reshaped = X
        
        return self.model.predict(X_reshaped)

class TransformerModel(DLModel):
    """Transformer模型"""
    
    def build_model(self, input_shape: Tuple[int, ...], output_shape: int) -> None:
        """構建Transformer模型"""
        logger.info("構建Transformer模型...")
        
        # 簡化的Transformer架構，適應2D輸入
        d_model = self.model_params.get('d_model', 128)  # 減少維度
        n_heads = self.model_params.get('n_heads', 8)    # 減少頭數
        n_layers = self.model_params.get('n_layers', 3)  # 減少層數
        dropout = self.model_params.get('dropout', 0.2)
        
        # 輸入層 - 直接使用2D輸入
        inputs = layers.Input(shape=input_shape[1:])
        
        # 特徵投影到d_model維度
        x = layers.Dense(d_model, activation='relu')(inputs)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(dropout)(x)
        
        # 簡化的Transformer區塊
        for i in range(n_layers):
            # 多頭注意力 - 使用1D輸入
            attn_output = layers.MultiHeadAttention(
                num_heads=n_heads, 
                key_dim=max(1, d_model // n_heads),  # 確保key_dim至少為1
                dropout=dropout
            )(x, x)
            attn_output = layers.Dropout(dropout)(attn_output)
            x = layers.LayerNormalization(epsilon=1e-6)(x + attn_output)
            
            # 前饋神經網路
            ffn_output = layers.Dense(d_model * 2, activation='relu')(x)
            ffn_output = layers.Dropout(dropout)(ffn_output)
            ffn_output = layers.Dense(d_model)(ffn_output)
            ffn_output = layers.Dropout(dropout)(ffn_output)
            x = layers.LayerNormalization(epsilon=1e-6)(x + ffn_output)
        
        # 輸出層 - 使用Flatten而不是GlobalAveragePooling1D
        x = layers.Flatten()(x)
        x = layers.Dropout(dropout)(x)
        x = layers.Dense(128, activation='relu')(x)
        x = layers.Dropout(dropout)(x)
        x = layers.Dense(64, activation='relu')(x)
        x = layers.Dropout(dropout)(x)
        outputs = layers.Dense(output_shape)(x)
        
        self.model = keras.Model(inputs=inputs, outputs=outputs)
        
        # 編譯模型
        optimizer = keras.optimizers.Adam(
            learning_rate=self.model_params.get('learning_rate', 0.0001)
        )
        
        self.model.compile(
            optimizer=optimizer,
            loss='mse',
            metrics=['mae']
        )
        
        logger.info("Transformer模型構建完成")
    
    def train(self, X_train: np.ndarray, y_train: np.ndarray, 
              X_val: Optional[np.ndarray] = None, y_val: Optional[np.ndarray] = None) -> None:
        """訓練Transformer模型"""
        if self.model is None:
            raise ValueError("模型尚未構建")
        
        # 準備驗證數據
        validation_data = None
        if X_val is not None and y_val is not None:
            validation_data = (X_val, y_val)
        
        # 早停機制
        callbacks = []
        if self.model_params.get('patience', 20):
            early_stopping = keras.callbacks.EarlyStopping(
                monitor='val_loss',
                patience=self.model_params.get('patience', 20),
                restore_best_weights=True
            )
            callbacks.append(early_stopping)
        
        # 訓練模型
        self.history = self.model.fit(
            X_train, y_train,
            validation_data=validation_data,
            epochs=self.model_params.get('epochs', 150),
            batch_size=self.model_params.get('batch_size', 64),
            callbacks=callbacks,
            verbose=1
        )
        
        self.is_trained = True
        logger.info("Transformer模型訓練完成")

class ModelEnsemble:
    """模型集成類別"""
    
    def __init__(self, models: List[MLModel], weights: Optional[List[float]] = None):
        """
        初始化模型集成
        
        Args:
            models: 模型列表
            weights: 模型權重
        """
        self.models = models
        self.weights = weights or [1.0 / len(models)] * len(models)
        
        if len(self.weights) != len(models):
            raise ValueError("模型數量與權重數量不匹配")
    
    def train_all(self, X_train: np.ndarray, y_train: np.ndarray) -> None:
        """訓練所有模型"""
        logger.info("開始訓練所有模型...")
        
        for i, model in enumerate(self.models):
            logger.info(f"訓練模型 {i+1}/{len(self.models)}: {model.model_name}")
            model.train(X_train, y_train)
        
        logger.info("所有模型訓練完成")
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """集成預測"""
        predictions = []
        
        for model in self.models:
            if model.is_trained:
                pred = model.predict(X)
                predictions.append(pred)
            else:
                raise ValueError(f"模型 {model.model_name} 尚未訓練")
        
        # 加權平均
        weighted_pred = np.zeros_like(predictions[0])
        for pred, weight in zip(predictions, self.weights):
            weighted_pred += weight * pred
        
        return weighted_pred
    
    def evaluate(self, X: np.ndarray, y_true: np.ndarray) -> Dict[str, float]:
        """評估集成模型"""
        y_pred = self.predict(X)
        
        metrics = {}
        for i, target_name in enumerate(['Disp.X', 'Disp.Z']):
            metrics[f'{target_name}_mse'] = mean_squared_error(y_true[:, i], y_pred[:, i])
            metrics[f'{target_name}_mae'] = mean_absolute_error(y_true[:, i], y_pred[:, i])
            metrics[f'{target_name}_rmse'] = np.sqrt(metrics[f'{target_name}_mse'])
            metrics[f'{target_name}_r2'] = r2_score(y_true[:, i], y_pred[:, i])
        
        return metrics

def create_model(model_type: str, model_params: Dict[str, Any] = None) -> MLModel:
    """
    創建模型實例
    
    Args:
        model_type: 模型類型
        model_params: 模型參數
        
    Returns:
        模型實例
    """
    if model_type == 'random_forest':
        return RandomForestModel(model_params)
    elif model_type == 'xgboost':
        return XGBoostModel(model_params)
    elif model_type == 'lightgbm':
        return LightGBMModel(model_params)
    else:
        raise ValueError(f"不支援的模型類型: {model_type}")

def create_dl_model(model_type: str, model_params: Dict[str, Any] = None) -> DLModel:
    """
    創建深度學習模型實例
    
    Args:
        model_type: 模型類型
        model_params: 模型參數
        
    Returns:
        深度學習模型實例
    """
    if model_type == 'lstm':
        return LSTMModel(model_params)
    elif model_type == 'transformer':
        return TransformerModel(model_params)
    else:
        raise ValueError(f"不支援的深度學習模型類型: {model_type}")

def main():
    """主函數 - 用於測試"""
    # 創建示例數據
    np.random.seed(42)
    n_samples = 1000
    n_features = 100
    
    X = np.random.randn(n_samples, n_features)
    y = np.random.randn(n_samples, 2)
    
    print(f"示例數據形狀: X={X.shape}, y={y.shape}")
    
    # 測試機器學習模型
    print("\n=== 測試機器學習模型 ===")
    
    # 隨機森林
    rf_model = RandomForestModel()
    rf_model.train(X, y)
    rf_metrics = rf_model.evaluate(X, y)
    print(f"隨機森林模型評估: {rf_metrics}")
    
    # 測試深度學習模型
    if TENSORFLOW_AVAILABLE:
        print("\n=== 測試深度學習模型 ===")
        
        # LSTM模型
        lstm_model = LSTMModel()
        lstm_model.build_model(X.shape, y.shape[1])
        lstm_model.train(X, y)
        lstm_metrics = lstm_model.evaluate(X, y)
        print(f"LSTM模型評估: {lstm_metrics}")
    
    print("\n模型測試完成！")

if __name__ == "__main__":
    main()
