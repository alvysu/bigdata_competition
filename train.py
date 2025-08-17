# -*- coding: utf-8 -*-
"""
車床熱變位預測模型訓練腳本
"""

import os
import sys
import logging
import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple, Any
import numpy as np
import pandas as pd
from datetime import datetime

# 導入自定義模組
from data_loader import DataLoader
from feature_engineering import FeatureEngineer
from models import create_model, create_dl_model, ModelEnsemble
from config import MODEL_CONFIG, OUTPUT_CONFIG

# 設定日誌
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('training.log', encoding='utf-8'),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)

class ModelTrainer:
    """模型訓練器類別"""
    
    def __init__(self, config: Dict[str, Any]):
        """
        初始化模型訓練器
        
        Args:
            config: 配置字典
        """
        self.config = config
        self.data_loader = None
        self.feature_engineer = None
        self.models = {}
        self.results = {}
        self.training_results = {}  # 恢復這個屬性
        self.feature_names = []
        
        # 創建輸出目錄
        self._create_output_directories()
        
    def _create_output_directories(self):
        """創建輸出目錄"""
        directories = [
            OUTPUT_CONFIG['model_save_path'],
            OUTPUT_CONFIG['results_save_path'],
            OUTPUT_CONFIG['plots_save_path']
        ]
        
        for directory in directories:
            Path(directory).mkdir(parents=True, exist_ok=True)
            logger.info(f"創建目錄: {directory}")
    
    def load_and_preprocess_data(self, train_data_path: str, test_data_path: str = None):
        """
        載入和預處理數據
        
        Args:
            train_data_path: 訓練數據路徑
            test_data_path: 測試數據路徑
        """
        logger.info("開始載入和預處理數據...")
        
        # 載入訓練數據
        self.data_loader = DataLoader(train_data_path)
        train_dataframes = self.data_loader.load_csv_files()
        
        if not train_dataframes:
            raise ValueError("沒有找到訓練數據檔案")
        
        # 合併訓練數據
        self.train_data = self.data_loader.combine_dataframes(train_dataframes)
        logger.info(f"訓練數據載入完成，形狀: {self.train_data.shape}")
        
        # 預處理訓練數據
        self.train_data_processed = self.data_loader.preprocess_data(self.train_data)
        
        # 載入測試數據（如果提供）
        if test_data_path and os.path.exists(test_data_path):
            test_loader = DataLoader(test_data_path)
            test_dataframes = test_loader.load_csv_files()
            
            if test_dataframes:
                self.test_data = test_loader.combine_dataframes(test_dataframes)
                self.test_data_processed = test_loader.preprocess_data(self.test_data)
                logger.info(f"測試數據載入完成，形狀: {self.test_data.shape}")
            else:
                logger.warning("沒有找到測試數據檔案")
                self.test_data = None
                self.test_data_processed = None
        else:
            # 從訓練數據中分割測試集
            self.train_data_processed, self.test_data_processed = self.data_loader.split_train_test(
                self.train_data_processed, test_size=0.2
            )
            logger.info("從訓練數據中分割測試集")
        
        # 獲取特徵和目標欄位
        self.temp_columns = self.data_loader.get_temperature_columns(self.train_data_processed)
        self.disp_columns = self.data_loader.get_displacement_columns(self.train_data_processed)
        self.time_column = self.config.get('time_column', 'Time')
        
        logger.info(f"溫度欄位數量: {len(self.temp_columns)}")
        logger.info(f"變位量欄位數量: {len(self.disp_columns)}")
        
        # 特徵工程
        self.feature_engineer = FeatureEngineer()
        self.train_data_engineered = self.feature_engineer.engineer_all_features(
            self.train_data_processed, self.temp_columns, self.disp_columns, self.time_column
        )
        
        if self.test_data_processed is not None:
            self.test_data_engineered = self.feature_engineer.engineer_all_features(
                self.test_data_processed, self.temp_columns, self.disp_columns, self.time_column
            )
        
        logger.info("數據載入和預處理完成")
    
    def prepare_features_targets(self):
        """準備特徵和目標變數"""
        logger.info("準備特徵和目標變數...")
        
        # 獲取所有特徵欄位（排除目標變數和時間欄位）
        feature_columns = [col for col in self.train_data_engineered.columns 
                          if col not in self.disp_columns + [self.time_column, 'file_name']]
        
        # 準備訓練數據
        X_train = self.train_data_engineered[feature_columns].values
        y_train = self.train_data_engineered[self.disp_columns].values
        
        # 準備測試數據
        if hasattr(self, 'test_data_engineered'):
            X_test = self.test_data_engineered[feature_columns].values
            y_test = self.test_data_engineered[self.disp_columns].values
        else:
            X_test = None
            y_test = None
        
        # 特徵標準化
        X_train_scaled, X_test_scaled, y_train_scaled, y_test_scaled = self.feature_engineer.scale_features(
            X_train, X_test, y_train, y_test
        )
        
        # 保存特徵名稱和數據
        self.feature_names = feature_columns
        self.X_train = X_train_scaled
        self.X_test = X_test_scaled
        self.y_train = y_train_scaled
        self.y_test = y_test_scaled
        
        logger.info(f"特徵準備完成，特徵數量: {len(feature_columns)}")
        logger.info(f"訓練集形狀: X={X_train_scaled.shape}, y={y_train_scaled.shape}")
        if X_test_scaled is not None:
            logger.info(f"測試集形狀: X={X_test_scaled.shape}, y={y_test_scaled.shape}")
    
    def train_ml_models(self):
        """訓練機器學習模型"""
        logger.info("開始訓練機器學習模型...")
        
        ml_models_config = self.config.get('ml_models', {})
        
        for model_name, model_params in ml_models_config.items():
            try:
                logger.info(f"訓練模型: {model_name}")
                
                # 創建模型
                model = create_model(model_name, model_params)
                
                # 訓練模型
                model.train(self.X_train, self.y_train)
                
                # 評估模型
                if self.X_test is not None:
                    metrics = model.evaluate(self.X_test, self.y_test)
                    self.results[model_name] = metrics
                    logger.info(f"{model_name} 模型評估結果: {metrics}")
                
                # 保存模型
                model_save_path = os.path.join(OUTPUT_CONFIG['model_save_path'], f"{model_name}.joblib")
                model.save_model(model_save_path)
                
                # 保存特徵重要性（如果可用）
                if hasattr(model, 'get_feature_importance'):
                    importance_df = model.get_feature_importance(self.feature_names)
                    importance_save_path = os.path.join(
                        OUTPUT_CONFIG['results_save_path'], f"{model_name}_feature_importance.csv"
                    )
                    importance_df.to_csv(importance_save_path, index=False, encoding='utf-8-sig')
                    logger.info(f"{model_name} 特徵重要性已保存")
                
                self.models[model_name] = model
                
            except Exception as e:
                logger.error(f"訓練模型 {model_name} 失敗: {e}")
        
        logger.info("機器學習模型訓練完成")
    
    def train_dl_models(self):
        """訓練深度學習模型"""
        logger.info("開始訓練深度學習模型...")
        
        dl_models_config = self.config.get('dl_models', {})
        
        for model_name, model_params in dl_models_config.items():
            try:
                logger.info(f"訓練深度學習模型: {model_name}")
                
                # 創建模型
                model = create_dl_model(model_name, model_params)
                
                # 構建模型架構
                model.build_model(self.X_train.shape, self.y_train.shape[1])
                
                # 訓練模型
                if self.X_test is not None:
                    model.train(self.X_train, self.y_train, self.X_test, self.y_test)
                else:
                    model.train(self.X_train, self.y_train)
                
                # 評估模型
                if self.X_test is not None:
                    metrics = model.evaluate(self.X_test, self.y_test)
                    self.results[f"dl_{model_name}"] = metrics
                    logger.info(f"{model_name} 深度學習模型評估結果: {metrics}")
                
                # 保存模型
                model_save_path = os.path.join(OUTPUT_CONFIG['model_save_path'], f"dl_{model_name}")
                try:
                    model.save_model(model_save_path)
                    logger.info(f"深度學習模型 {model_name} 已保存到: {model_save_path}")
                except Exception as e:
                    logger.error(f"保存深度學習模型 {model_name} 失敗: {e}")
                    # 嘗試創建目錄後再保存
                    os.makedirs(os.path.dirname(model_save_path), exist_ok=True)
                    try:
                        model.save_model(model_save_path)
                        logger.info(f"深度學習模型 {model_name} 已保存到: {model_save_path}")
                    except Exception as e2:
                        logger.error(f"重試保存深度學習模型 {model_name} 仍然失敗: {e2}")
                
                self.models[f"dl_{model_name}"] = model
                
            except Exception as e:
                logger.error(f"訓練深度學習模型 {model_name} 失敗: {e}")
        
        logger.info("深度學習模型訓練完成")
    
    def create_ensemble_model(self, model_names: List[str], weights: List[float] = None):
        """
        創建集成模型
        
        Args:
            model_names: 要集成的模型名稱列表
            weights: 模型權重
        """
        logger.info("創建集成模型...")
        
        # 獲取已訓練的模型
        ensemble_models = []
        for name in model_names:
            if name in self.models:
                ensemble_models.append(self.models[name])
            else:
                logger.warning(f"模型 {name} 不存在，跳過集成")
        
        if len(ensemble_models) < 2:
            logger.warning("可用模型數量不足，無法創建集成模型")
            return
        
        # 創建集成模型
        ensemble = ModelEnsemble(ensemble_models, weights)
        
        # 評估集成模型
        if self.X_test is not None:
            ensemble_metrics = ensemble.evaluate(self.X_test, self.y_test)
            self.results['ensemble'] = ensemble_metrics
            logger.info(f"集成模型評估結果: {ensemble_metrics}")
        
        self.models['ensemble'] = ensemble
        logger.info("集成模型創建完成")
    
    def save_results(self):
        """保存訓練結果"""
        logger.info("保存訓練結果...")
        
        # 將results複製到training_results
        self.training_results = self.results.copy()
        
        # 保存評估結果
        results_save_path = os.path.join(OUTPUT_CONFIG['results_save_path'], 'training_results.json')
        
        # 轉換numpy類型為Python原生類型
        results_to_save = {}
        for model_name, metrics in self.training_results.items():
            results_to_save[model_name] = {}
            for metric_name, value in metrics.items():
                if isinstance(value, np.number):
                    results_to_save[model_name][metric_name] = float(value)
                else:
                    results_to_save[model_name][metric_name] = value
        
        with open(results_save_path, 'w', encoding='utf-8') as f:
            json.dump(results_to_save, f, indent=2, ensure_ascii=False)
        
        logger.info(f"訓練結果已保存到: {results_save_path}")
        
        # 保存特徵名稱
        feature_names_save_path = os.path.join(OUTPUT_CONFIG['results_save_path'], 'feature_names.txt')
        with open(feature_names_save_path, 'w', encoding='utf-8') as f:
            for feature in self.feature_names:
                f.write(f"{feature}\n")
        
        logger.info(f"特徵名稱已保存到: {feature_names_save_path}")
        
        # 比較並更新最佳結果
        self.compare_and_update_best_results()
    
    def compare_and_update_best_results(self) -> None:
        """比較當前結果與最佳結果，如果更好則更新"""
        logger.info("比較當前結果與最佳結果...")
        
        best_results_file = os.path.join(OUTPUT_CONFIG['results_save_path'], 'best_results.json')
        
        # 計算當前結果的整體分數
        current_score = self.calculate_overall_score(self.training_results)
        
        # 檢查是否存在最佳結果文件
        if os.path.exists(best_results_file):
            try:
                with open(best_results_file, 'r', encoding='utf-8') as f:
                    best_results = json.load(f)
                best_score = best_results.get('overall_score', 0)
                
                logger.info(f"當前結果分數: {current_score:.6f}")
                logger.info(f"最佳結果分數: {best_score:.6f}")
                
                if current_score > best_score:
                    # 當前結果更好，更新最佳結果
                    best_results = {
                        'overall_score': current_score,
                        'timestamp': datetime.now().isoformat(),
                        'results': self.training_results,
                        'feature_names': self.feature_names,
                        'model_config': MODEL_CONFIG
                    }
                    
                    with open(best_results_file, 'w', encoding='utf-8') as f:
                        json.dump(best_results, f, indent=2, ensure_ascii=False)
                    
                    logger.info("🎉 新的最佳結果！已更新best_results.json")
                else:
                    logger.info("📊 當前結果未超越最佳結果")
                    
            except Exception as e:
                logger.error(f"讀取最佳結果文件失敗: {e}")
                self.create_initial_best_results(best_results_file, current_score)
        else:
            # 創建初始最佳結果
            self.create_initial_best_results(best_results_file, current_score)
    
    def create_initial_best_results(self, best_results_file: str, current_score: float) -> None:
        """創建初始最佳結果文件"""
        best_results = {
            'overall_score': current_score,
            'timestamp': datetime.now().isoformat(),
            'results': self.training_results,
            'feature_names': self.feature_names,
            'model_config': MODEL_CONFIG
        }
        
        with open(best_results_file, 'w', encoding='utf-8') as f:
            json.dump(best_results, f, indent=2, ensure_ascii=False)
        
        logger.info("📝 創建初始最佳結果文件")
    
    def calculate_overall_score(self, results: Dict[str, Any]) -> float:
        """計算整體分數（用於比較）"""
        # 使用加權RMSE作為整體分數
        # 分數越高越好，所以我們取負值
        overall_scores = []
        
        for model_name, metrics in results.items():
            if model_name == 'ensemble':
                # 集成模型給予更高權重
                if 'overall_rmse' in metrics:
                    overall_scores.append(-metrics['overall_rmse'] * 1.2)
                else:
                    # 如果沒有overall_rmse，計算一個
                    x_rmse = metrics.get('Disp.X_rmse', 1.0)
                    z_rmse = metrics.get('Disp.Z_rmse', 1.0)
                    overall_scores.append(-(x_rmse + z_rmse) / 2 * 1.2)
            else:
                # 單一模型
                if 'overall_rmse' in metrics:
                    overall_scores.append(-metrics['overall_rmse'])
                else:
                    x_rmse = metrics.get('Disp.X_rmse', 1.0)
                    z_rmse = metrics.get('Disp.Z_rmse', 1.0)
                    overall_scores.append(-(x_rmse + z_rmse) / 2)
        
        # 返回平均分數
        return sum(overall_scores) / len(overall_scores) if overall_scores else 0.0
    
    def run_training(self, train_data_path: str, test_data_path: str = None):
        """
        執行完整的訓練流程
        
        Args:
            train_data_path: 訓練數據路徑
            test_data_path: 測試數據路徑
        """
        logger.info("開始執行模型訓練流程...")
        
        try:
            # 1. 載入和預處理數據
            self.load_and_preprocess_data(train_data_path, test_data_path)
            
            # 2. 準備特徵和目標變數
            self.prepare_features_targets()
            
            # 3. 訓練機器學習模型
            self.train_ml_models()
            
            # 4. 訓練深度學習模型
            self.train_dl_models()
            
            # 5. 創建集成模型
            ml_model_names = list(self.config.get('ml_models', {}).keys())
            if len(ml_model_names) > 1:
                self.create_ensemble_model(ml_model_names)
            
            # 6. 保存結果
            self.save_results()
            
            logger.info("模型訓練流程執行完成！")
            
        except Exception as e:
            logger.error(f"訓練流程執行失敗: {e}")
            raise

def main():
    """主函數"""
    parser = argparse.ArgumentParser(description='車床熱變位預測模型訓練')
    parser.add_argument('--train_data', type=str, required=True, help='訓練數據路徑')
    parser.add_argument('--test_data', type=str, help='測試數據路徑')
    parser.add_argument('--config', type=str, default='config.py', help='配置文件路徑')
    
    args = parser.parse_args()
    
    # 檢查訓練數據路徑
    if not os.path.exists(args.train_data):
        logger.error(f"訓練數據路徑不存在: {args.train_data}")
        sys.exit(1)
    
    # 檢查測試數據路徑
    if args.test_data and not os.path.exists(args.test_data):
        logger.error(f"測試數據路徑不存在: {args.test_data}")
        sys.exit(1)
    
    try:
        # 創建訓練器
        trainer = ModelTrainer(MODEL_CONFIG)
        
        # 執行訓練
        trainer.run_training(args.train_data, args.test_data)
        
        logger.info("訓練完成！")
        
    except Exception as e:
        logger.error(f"訓練失敗: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
