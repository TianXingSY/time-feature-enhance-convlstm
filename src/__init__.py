# -*- coding: utf-8 -*-
"""
降水预测项目 - 主模块

使用方式:
    1. 在项目根目录运行训练脚本
    2. 或将项目根目录添加到 PYTHONPATH
"""

from .data_process import PrecipitationDataset, get_dataloaders
from .model import ConvLSTM, Conv3DNet, UNetLSTM, PrecipitationTransformer
from .utils import compute_metrics, visualize_prediction, plot_training_history

__all__ = [
    'PrecipitationDataset',
    'get_dataloaders',
    'ConvLSTM',
    'Conv3DNet',
    'UNetLSTM',
    'PrecipitationTransformer',
    'compute_metrics',
    'visualize_prediction',
    'plot_training_history'
]
