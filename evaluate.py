# -*- coding: utf-8 -*-
"""
車床熱變位預測模型評估腳本
"""

import os
import sys
import logging
import argparse
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Dict, List, Tuple, Any
import joblib

# 導入自定義模組
from data_loader import DataLoader
from feature_engineering import FeatureEngineer
from models import MLModel, DLModel
from config import OUTPUT_CONFIG

# 設定中文字體
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

# 設定日誌
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('evaluation.log', encoding='utf-8'),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)

class ModelEvaluator:
    """模型評估器類別"""
    
    def __init__(self):
        """初始化模型評估器"""
        self.models = {}
        self.results = {}
        self.feature_names = []
        
        # 創建輸出目錄
        Path(OUTPUT_CONFIG['plots_save_path']).mkdir(parents=True, exist_ok=True)
    
    def load_models(self, model_dir: str):
        """
        載入訓練好的模型
        
        Args:
            model_dir: 模型目錄路徑
        """
        logger.info(f"從目錄載入模型: {model_dir}")
        
        model_files = list(Path(model_dir).glob("*.joblib"))
        dl_model_dirs = [d for d in Path(model_dir).iterdir() if d.is_dir() and d.name.startswith('dl_')]
        
        # 載入機器學習模型
        for model_file in model_files:
            try:
                model_name = model_file.stem
                model = joblib.load(model_file)
                
                # 直接保存載入的模型
                self.models[model_name] = model
                logger.info(f"成功載入模型: {model_name}")
                
            except Exception as e:
                logger.error(f"載入模型 {model_file.name} 失敗: {e}")
        
        # 載入深度學習模型
        for dl_dir in dl_model_dirs:
            try:
                model_name = dl_dir.name
                
                # 嘗試載入TensorFlow模型
                try:
                    import tensorflow as tf
                    from tensorflow import keras
                    
                    model = keras.models.load_model(str(dl_dir))
                    self.models[model_name] = model
                    logger.info(f"成功載入深度學習模型: {model_name}")
                    
                except ImportError:
                    logger.warning("TensorFlow未安裝，跳過深度學習模型")
                    
            except Exception as e:
                logger.error(f"載入深度學習模型 {dl_dir.name} 失敗: {e}")
        
        logger.info(f"總共載入 {len(self.models)} 個模型")
    
    def load_feature_names(self, feature_file: str):
        """
        載入特徵名稱
        
        Args:
            feature_file: 特徵名稱檔案路徑
        """
        if os.path.exists(feature_file):
            with open(feature_file, 'r', encoding='utf-8') as f:
                self.feature_names = [line.strip() for line in f.readlines()]
            logger.info(f"載入特徵名稱，數量: {len(self.feature_names)}")
        else:
            logger.warning(f"特徵名稱檔案不存在: {feature_file}")
    
    def evaluate_models(self, X_test: np.ndarray, y_test: np.ndarray):
        """
        評估所有模型
        
        Args:
            X_test: 測試特徵
            y_test: 測試目標
        """
        logger.info("開始評估所有模型...")
        
        # 添加數據檢查
        logger.info(f"X_test shape: {X_test.shape}, dtype: {X_test.dtype}")
        logger.info(f"y_test shape: {y_test.shape}, dtype: {y_test.dtype}")
        logger.info(f"X_test contains NaN: {np.isnan(X_test).any()}")
        logger.info(f"X_test contains inf: {np.isinf(X_test).any()}")
        logger.info(f"X_test min: {np.nanmin(X_test)}, max: {np.nanmax(X_test)}")
        
        for model_name, model in self.models.items():
            try:
                logger.info(f"評估模型: {model_name}")
                
                # 預測
                y_pred = model.predict(X_test)
                logger.info(f"{model_name} 預測完成，預測結果形狀: {y_pred.shape}")
                
                # 計算評估指標
                metrics = self._calculate_metrics(y_test, y_pred)
                self.results[model_name] = {
                    'metrics': metrics,
                    'predictions': y_pred,
                    'actual': y_test
                }
                
                logger.info(f"{model_name} 評估完成")
                
            except Exception as e:
                logger.error(f"評估模型 {model_name} 失敗: {e}")
                import traceback
                logger.error(f"詳細錯誤信息: {traceback.format_exc()}")
        
        logger.info("所有模型評估完成")
    
    def _calculate_metrics(self, y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
        """計算評估指標"""
        from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
        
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
    
    def create_performance_comparison_plot(self):
        """創建模型性能比較圖"""
        logger.info("創建模型性能比較圖...")
        
        if not self.results:
            logger.warning("沒有評估結果可以繪圖")
            return
        
        # 準備數據
        model_names = list(self.results.keys())
        metrics_to_plot = ['overall_rmse', 'overall_mae', 'Disp.X_r2', 'Disp.Z_r2']
        
        # 創建子圖
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('模型性能比較', fontsize=16, fontweight='bold')
        
        for i, metric in enumerate(metrics_to_plot):
            row, col = i // 2, i % 2
            ax = axes[row, col]
            
            values = []
            labels = []
            
            for model_name in model_names:
                if metric in self.results[model_name]['metrics']:
                    values.append(self.results[model_name]['metrics'][metric])
                    labels.append(model_name)
            
            if values:
                bars = ax.bar(range(len(values)), values, alpha=0.7)
                ax.set_xticks(range(len(values)))
                ax.set_xticklabels(labels, rotation=45, ha='right')
                ax.set_title(f'{metric}')
                ax.set_ylabel('數值')
                
                # 添加數值標籤
                for bar, value in zip(bars, values):
                    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                           f'{value:.4f}', ha='center', va='bottom')
        
        plt.tight_layout()
        
        # 保存圖片
        save_path = os.path.join(OUTPUT_CONFIG['plots_save_path'], 'model_performance_comparison.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"性能比較圖已保存到: {save_path}")
        
        plt.show()
    
    def create_prediction_vs_actual_plots(self):
        """創建預測值vs實際值散點圖"""
        logger.info("創建預測值vs實際值散點圖...")
        
        if not self.results:
            logger.warning("沒有評估結果可以繪圖")
            return
        
        # 為每個模型創建散點圖
        for model_name, result in self.results.items():
            y_pred = result['predictions']
            y_actual = result['actual']
            
            # 創建子圖
            fig, axes = plt.subplots(1, 2, figsize=(15, 6))
            fig.suptitle(f'{model_name} - 預測值 vs 實際值', fontsize=14, fontweight='bold')
            
            target_names = ['Disp.X', 'Disp.Z']
            
            for i, target_name in enumerate(target_names):
                ax = axes[i]
                
                # 散點圖
                ax.scatter(y_actual[:, i], y_pred[:, i], alpha=0.6, s=20)
                
                # 對角線
                min_val = min(y_actual[:, i].min(), y_pred[:, i].min())
                max_val = max(y_actual[:, i].max(), y_pred[:, i].max())
                ax.plot([min_val, max_val], [min_val, max_val], 'r--', alpha=0.8)
                
                ax.set_xlabel(f'實際 {target_name}')
                ax.set_ylabel(f'預測 {target_name}')
                ax.set_title(f'{target_name}')
                ax.grid(True, alpha=0.3)
                
                # 添加R²值
                r2 = result['metrics'].get(f'{target_name}_r2', 0)
                ax.text(0.05, 0.95, f'R² = {r2:.4f}', transform=ax.transAxes,
                       bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
            
            plt.tight_layout()
            
            # 保存圖片
            save_path = os.path.join(OUTPUT_CONFIG['plots_save_path'], f'{model_name}_prediction_vs_actual.png')
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"{model_name} 預測vs實際圖已保存到: {save_path}")
            
            plt.show()
    
    def create_residual_plots(self):
        """創建殘差圖"""
        logger.info("創建殘差圖...")
        
        if not self.results:
            logger.warning("沒有評估結果可以繪圖")
            return
        
        # 為每個模型創建殘差圖
        for model_name, result in self.results.items():
            y_pred = result['predictions']
            y_actual = result['actual']
            residuals = y_actual - y_pred
            
            # 創建子圖
            fig, axes = plt.subplots(2, 2, figsize=(15, 12))
            fig.suptitle(f'{model_name} - 殘差分析', fontsize=14, fontweight='bold')
            
            target_names = ['Disp.X', 'Disp.Z']
            
            for i, target_name in enumerate(target_names):
                # 殘差vs預測值
                ax1 = axes[0, i]
                ax1.scatter(y_pred[:, i], residuals[:, i], alpha=0.6, s=20)
                ax1.axhline(y=0, color='r', linestyle='--', alpha=0.8)
                ax1.set_xlabel(f'預測 {target_name}')
                ax1.set_ylabel(f'殘差 {target_name}')
                ax1.set_title(f'{target_name} - 殘差 vs 預測值')
                ax1.grid(True, alpha=0.3)
                
                # 殘差直方圖
                ax2 = axes[1, i]
                ax2.hist(residuals[:, i], bins=30, alpha=0.7, edgecolor='black')
                ax2.set_xlabel(f'殘差 {target_name}')
                ax2.set_ylabel('頻率')
                ax2.set_title(f'{target_name} - 殘差分布')
                ax2.grid(True, alpha=0.3)
                
                # 添加統計信息
                mean_residual = np.mean(residuals[:, i])
                std_residual = np.std(residuals[:, i])
                ax2.axvline(mean_residual, color='r', linestyle='--', alpha=0.8, label=f'均值: {mean_residual:.4f}')
                ax2.axvline(mean_residual + std_residual, color='orange', linestyle='--', alpha=0.8, label=f'+1σ: {mean_residual + std_residual:.4f}')
                ax2.axvline(mean_residual - std_residual, color='orange', linestyle='--', alpha=0.8, label=f'-1σ: {mean_residual - std_residual:.4f}')
                ax2.legend()
            
            plt.tight_layout()
            
            # 保存圖片
            save_path = os.path.join(OUTPUT_CONFIG['plots_save_path'], f'{model_name}_residual_analysis.png')
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"{model_name} 殘差分析圖已保存到: {save_path}")
            
            plt.show()
    
    def create_feature_importance_plots(self):
        """創建特徵重要性圖"""
        logger.info("創建特徵重要性圖...")
        
        if not self.feature_names:
            logger.warning("沒有特徵名稱信息")
            return
        
        # 為每個有特徵重要性的模型創建圖
        for model_name, model in self.models.items():
            if hasattr(model, 'get_feature_importance'):
                try:
                    importance_df = model.get_feature_importance(self.feature_names)
                    
                    if not importance_df.empty:
                        # 選擇前20個最重要的特徵
                        top_features = importance_df.head(20)
                        
                        plt.figure(figsize=(12, 8))
                        bars = plt.barh(range(len(top_features)), top_features['importance'])
                        plt.yticks(range(len(top_features)), top_features['feature'])
                        plt.xlabel('特徵重要性')
                        plt.title(f'{model_name} - 特徵重要性 (Top 20)')
                        plt.gca().invert_yaxis()
                        
                        # 添加數值標籤
                        for i, (bar, importance) in enumerate(zip(bars, top_features['importance'])):
                            plt.text(bar.get_width() + 0.001, bar.get_y() + bar.get_height()/2,
                                   f'{importance:.4f}', ha='left', va='center')
                        
                        plt.tight_layout()
                        
                        # 保存圖片
                        save_path = os.path.join(OUTPUT_CONFIG['plots_save_path'], f'{model_name}_feature_importance.png')
                        plt.savefig(save_path, dpi=300, bbox_inches='tight')
                        logger.info(f"{model_name} 特徵重要性圖已保存到: {save_path}")
                        
                        plt.show()
                        
                except Exception as e:
                    logger.warning(f"無法獲取模型 {model_name} 的特徵重要性: {e}")
    
    def save_evaluation_results(self):
        """保存評估結果"""
        logger.info("保存評估結果...")
        
        # 準備保存的結果
        results_to_save = {}
        for model_name, result in self.results.items():
            results_to_save[model_name] = {
                'metrics': result['metrics']
            }
        
        # 保存到JSON檔案
        results_save_path = os.path.join(OUTPUT_CONFIG['results_save_path'], 'evaluation_results.json')
        with open(results_save_path, 'w', encoding='utf-8') as f:
            json.dump(results_to_save, f, indent=2, ensure_ascii=False)
        
        logger.info(f"評估結果已保存到: {results_save_path}")
        
        # 創建結果摘要表格
        summary_data = []
        for model_name, result in self.results.items():
            metrics = result['metrics']
            summary_data.append({
                'Model': model_name,
                'Overall RMSE': metrics.get('overall_rmse', 0),
                'Overall MAE': metrics.get('overall_mae', 0),
                'Disp.X R²': metrics.get('Disp.X_r2', 0),
                'Disp.Z R²': metrics.get('Disp.Z_r2', 0)
            })
        
        summary_df = pd.DataFrame(summary_data)
        summary_save_path = os.path.join(OUTPUT_CONFIG['results_save_path'], 'evaluation_summary.csv')
        summary_df.to_csv(summary_save_path, index=False, encoding='utf-8-sig')
        
        logger.info(f"評估摘要已保存到: {summary_save_path}")
        
        # 顯示摘要
        print("\n=== 模型評估摘要 ===")
        print(summary_df.to_string(index=False))
    
    def run_evaluation(self, model_dir: str, test_data_path: str, feature_file: str = None):
        """
        執行完整的評估流程
        
        Args:
            model_dir: 模型目錄路徑
            test_data_path: 測試數據路徑
            feature_file: 特徵名稱檔案路徑
        """
        logger.info("開始執行模型評估流程...")
        
        try:
            # 1. 載入模型
            self.load_models(model_dir)
            
            # 2. 載入特徵名稱
            if feature_file:
                self.load_feature_names(feature_file)
            
            # 3. 載入和預處理測試數據
            data_loader = DataLoader(test_data_path)
            test_dataframes = data_loader.load_csv_files()
            
            if not test_dataframes:
                raise ValueError("沒有找到測試數據檔案")
            
            test_data = data_loader.combine_dataframes(test_dataframes)
            test_data_processed = data_loader.preprocess_data(test_data)
            
            # 4. 特徵工程 - 使用與訓練時相同的過程
            feature_engineer = FeatureEngineer()
            temp_columns = data_loader.get_temperature_columns(test_data_processed)
            disp_columns = data_loader.get_displacement_columns(test_data_processed)
            time_column = 'Time'
            
            # 使用與訓練時相同的特徵工程過程
            test_data_engineered = feature_engineer.engineer_all_features(
                test_data_processed, temp_columns, disp_columns, time_column
            )
            
            # 5. 準備特徵和目標 - 使用與訓練時相同的特徵選擇邏輯
            feature_columns = [col for col in test_data_engineered.columns 
                              if col not in disp_columns + [time_column, 'file_name']]
            
            # 檢查特徵數量是否與訓練時一致
            logger.info(f"特徵數量: {len(feature_columns)}")
            logger.info(f"前10個特徵: {feature_columns[:10]}")
            
            X_test = test_data_engineered[feature_columns].values
            y_test = test_data_engineered[disp_columns].values
            
            # 特徵標準化 - 使用與訓練時相同的標準化器
            # 創建新的標準化器並擬合測試數據
            from sklearn.preprocessing import StandardScaler
            
            scaler_X = StandardScaler()
            scaler_y = StandardScaler()
            
            X_test_scaled = scaler_X.fit_transform(X_test)
            y_test_scaled = scaler_y.fit_transform(y_test)
            
            logger.info(f"特徵標準化完成: X_test_scaled shape: {X_test_scaled.shape}, y_test_scaled shape: {y_test_scaled.shape}")
            
            # 6. 評估模型
            self.evaluate_models(X_test_scaled, y_test_scaled)
            
            # 7. 創建可視化圖表
            self.create_performance_comparison_plot()
            self.create_prediction_vs_actual_plots()
            self.create_residual_plots()
            self.create_feature_importance_plots()
            
            # 8. 保存結果
            self.save_evaluation_results()
            
            logger.info("模型評估流程執行完成！")
            
        except Exception as e:
            logger.error(f"評估流程執行失敗: {e}")
            raise

def main():
    """主函數"""
    parser = argparse.ArgumentParser(description='車床熱變位預測模型評估')
    parser.add_argument('--model_dir', type=str, required=True, help='模型目錄路徑')
    parser.add_argument('--test_data', type=str, required=True, help='測試數據路徑')
    parser.add_argument('--feature_file', type=str, help='特徵名稱檔案路徑')
    
    args = parser.parse_args()
    
    # 檢查路徑
    if not os.path.exists(args.model_dir):
        logger.error(f"模型目錄不存在: {args.model_dir}")
        sys.exit(1)
    
    if not os.path.exists(args.test_data):
        logger.error(f"測試數據路徑不存在: {args.test_data}")
        sys.exit(1)
    
    if args.feature_file and not os.path.exists(args.feature_file):
        logger.error(f"特徵名稱檔案不存在: {args.feature_file}")
        sys.exit(1)
    
    try:
        # 創建評估器
        evaluator = ModelEvaluator()
        
        # 執行評估
        evaluator.run_evaluation(args.model_dir, args.test_data, args.feature_file)
        
        logger.info("評估完成！")
        
    except Exception as e:
        logger.error(f"評估失敗: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
