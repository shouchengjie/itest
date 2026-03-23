## src/__init__.py
"""
垃圾分类检测系统

提供完整的垃圾分类检测功能：
- 数据分析和可视化
- 模型训练
- 模型推理
- 训练曲线可视化
"""

__version__ = "1.0.0"
__author__ = "Garbage Classification System"

from .data_analysis import DataAnalyzer, analyze_dataset
from .data_visualization import DataVisualizer, visualize_dataset, visualize_all_datasets
from .train import YOLOTrainer, train_model
from .inference import YOLOInference
from .learning_curves import LearningCurveVisualizer

__all__ = [
    'DataAnalyzer',
    'analyze_dataset',
    'DataVisualizer',
    'visualize_dataset',
    'visualize_all_datasets',
    'YOLOTrainer',
    'train_model',
    'YOLOInference',
    'LearningCurveVisualizer',
]