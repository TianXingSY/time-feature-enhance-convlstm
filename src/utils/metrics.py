# -*- coding: utf-8 -*-
"""
评估指标和工具函数
"""

import torch
import numpy as np
from typing import Dict


def compute_metrics(pred: torch.Tensor, target: torch.Tensor) -> Dict[str, float]:
    """
    计算预测指标

    Args:
        pred: 预测值 (batch, seq, channel, H, W)
        target: 真实值 (batch, seq, channel, H, W)

    Returns:
        包含各种指标的字典
    """
    pred = pred.detach().cpu()
    target = target.detach().cpu()

    # MSE
    mse = torch.mean((pred - target) ** 2).item()

    # RMSE
    rmse = np.sqrt(mse)

    # MAE
    mae = torch.mean(torch.abs(pred - target)).item()

    # 相关系数
    pred_flat = pred.flatten()
    target_flat = target.flatten()

    pred_mean = torch.mean(pred_flat)
    target_mean = torch.mean(target_flat)

    numerator = torch.sum((pred_flat - pred_mean) * (target_flat - target_mean))
    denominator = torch.sqrt(
        torch.sum((pred_flat - pred_mean) ** 2) *
        torch.sum((target_flat - target_mean) ** 2)
    )

    corr = (numerator / (denominator + 1e-8)).item()

    return {
        'mse': mse,
        'rmse': rmse,
        'mae': mae,
        'corr': corr
    }


def denormalize_log1p(data: np.ndarray) -> np.ndarray:
    """反归一化 log1p 变换的数据，转回 m 单位"""
    return (np.expm1(data)) / 1000


def denormalize_minmax(data: np.ndarray, data_min: float, data_max: float) -> np.ndarray:
    """反归一化 minmax 变换的数据"""
    return data * (data_max - data_min) + data_min


def denormalize_standard(data: np.ndarray, data_mean: float, data_std: float) -> np.ndarray:
    """反归一化 standard 变换的数据"""
    return data * data_std + data_mean
