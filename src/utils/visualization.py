# -*- coding: utf-8 -*-
"""
可视化工具
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import matplotlib
matplotlib.use('Agg')  # 非交互式后端

# 配置中文字体
import platform
if platform.system() == 'Windows':
    plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'Arial Unicode MS']
else:
    plt.rcParams['font.sans-serif'] = ['WenQuanYi Micro Hei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题


def visualize_prediction(
    inputs: torch.Tensor,
    targets: torch.Tensor,
    predictions: torch.Tensor,
    save_path: str,
    sample_idx: int = 0,
    time_steps: list | None = None
):
    """
    可视化预测结果

    Args:
        inputs: 输入序列 (batch, n_input, C_in, H, W)
            - C_in=1: 仅降水
            - C_in=7: [降水(0通道) + 6维时间特征]
        targets: 真实值 (batch, n_output, 1, H, W)
        predictions: 预测值 (batch, n_output, 1, H, W)
        save_path: 保存路径
        sample_idx: 批次中的样本索引
        time_steps: 要可视化的时间步索引
    """
    if time_steps is None:
        time_steps = [0, 5, 11]

    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    
    # 提取单个样本
    input_seq = inputs[sample_idx].cpu().numpy()  # (n_input, C_in, H, W)
    target_seq = targets[sample_idx].cpu().numpy()  # (n_output, 1, H, W)
    pred_seq = predictions[sample_idx].cpu().numpy()  # (n_output, 1, H, W)

    # 创建子图
    n_steps = len(time_steps)
    fig, axes = plt.subplots(3, n_steps + 1, figsize=(4 * (n_steps + 1), 12))

    # 显示最后一个输入帧（第0通道默认是降水）
    input_last_precip = input_seq[-1, 0]
    vmax_in = float(np.max(input_last_precip)) if np.isfinite(input_last_precip).any() else 1.0
    im = axes[0, 0].imshow(input_last_precip, cmap='viridis', vmin=0, vmax=vmax_in)
    axes[0, 0].set_title(f'最后输入帧 (t={0})', fontsize=12)
    axes[0, 0].axis('off')
    axes[1, 0].axis('off')
    axes[2, 0].axis('off')
    
    # 显示预测的时间步
    for i, t in enumerate(time_steps):
        col = i + 1
        
        # 真实值
        im = axes[0, col].imshow(target_seq[t, 0], cmap='viridis', vmin=0, vmax=target_seq.max())
        axes[0, col].set_title(f'真实 (t+{t+1}h)', fontsize=12)
        axes[0, col].axis('off')
        
        # 预测值
        axes[1, col].imshow(pred_seq[t, 0], cmap='viridis', vmin=0, vmax=target_seq.max())
        axes[1, col].set_title(f'预测 (t+{t+1}h)', fontsize=12)
        axes[1, col].axis('off')
        
        # 误差
        error = np.abs(target_seq[t, 0] - pred_seq[t, 0])
        axes[2, col].imshow(error, cmap='hot', vmin=0, vmax=error.max())
        axes[2, col].set_title(f'误差 (t+{t+1}h)', fontsize=12)
        axes[2, col].axis('off')
    
    plt.colorbar(im, ax=axes, fraction=0.02, pad=0.04)

    # 包裹 tight_layout 以避免警告
    try:
        plt.tight_layout()
    except:
        pass
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_training_history(history: dict, save_path: str):
    """
    绘制训练历史
    
    Args:
        history: 包含训练历史的字典 {'train_loss': [...], 'val_loss': [...], ...}
        save_path: 保存路径
    """
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # Loss
    axes[0, 0].plot(history['train_loss'], label='Train Loss')
    axes[0, 0].plot(history['val_loss'], label='Val Loss')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].set_title('Training and Validation Loss')
    axes[0, 0].legend()
    axes[0, 0].grid(True)
    
    # MAE
    if 'train_mae' in history:
        axes[0, 1].plot(history['train_mae'], label='Train MAE')
        axes[0, 1].plot(history['val_mae'], label='Val MAE')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('MAE')
        axes[0, 1].set_title('Mean Absolute Error')
        axes[0, 1].legend()
        axes[0, 1].grid(True)
    
    # Correlation
    if 'train_corr' in history:
        axes[1, 0].plot(history['train_corr'], label='Train Corr')
        axes[1, 0].plot(history['val_corr'], label='Val Corr')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('Correlation')
        axes[1, 0].set_title('Correlation Coefficient')
        axes[1, 0].legend()
        axes[1, 0].grid(True)
    
    # Learning rate
    if 'lr' in history:
        axes[1, 1].plot(history['lr'])
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('Learning Rate')
        axes[1, 1].set_title('Learning Rate Schedule')
        axes[1, 1].grid(True)
    
    try:
        plt.tight_layout()
    except:
        pass

    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
