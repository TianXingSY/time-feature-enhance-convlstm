# -*- coding: utf-8 -*-
"""
DeepRain 训练脚本
基于 Kim et al. 2017 论文的完整实现
"""

import torch
import torch.nn as nn
import sys
from pathlib import Path

# 添加项目根目录到路径
project_root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(project_root))

from src.data_process.dataset import get_cached_dataloaders
from src.model.deep_rain import get_model
from src.trainer.trainer import Trainer

# 导入集中配置
from config import (
    get_data_config, get_train_config, get_path_config,
    get_model_config, get_model_save_dir, get_summary_dir, print_config
)


def main():
    model_key = 'deep_rain'

    # 加载配置
    data_cfg = get_data_config()
    train_cfg = get_train_config(model_key)
    path_cfg = get_path_config()
    model_cfg = get_model_config(model_key)

    # 打印配置
    print_config()

    # 设备和保存目录
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    SAVE_DIR = get_model_save_dir(model_key, create=True)  # 模型保存目录
    SUMMARY_DIR = get_summary_dir(model_key, create=True)  # TensorBoard日志目录
    MODEL_NAME = 'DeepRain'

    print(f"\n设备: {DEVICE}")
    print(f"保存目录: {SAVE_DIR}")
    print(f"TensorBoard: {SUMMARY_DIR}")

    # ==================== 加载数据（使用缓存）====================
    print("\n加载数据（使用预处理缓存）...")
    train_loader, val_loader, test_loader, input_channels = get_cached_dataloaders(
        data_folder=str(path_cfg['data_folder']),
        cache_dir=str(path_cfg['cache_dir']),
        n_input=data_cfg['n_input'],
        n_output=data_cfg['n_output'],
        batch_size=train_cfg['batch_size'],
        train_months=data_cfg['train_months'],
        val_months=data_cfg['val_months'],
        test_months=data_cfg['test_months'],
        transform=data_cfg['transform'],
        num_workers=train_cfg['num_workers'],
        use_time_features=data_cfg.get('use_time_features', True)
    )

    # ==================== 创建模型 ====================
    print("\n创建模型...")
    model = get_model(
        n_input=data_cfg['n_input'],
        n_output=data_cfg['n_output'],
        device=DEVICE,
        input_channels=input_channels,
        **model_cfg,
    )

    # 打印模型信息
    total_params = sum(p.numel() for p in model.parameters())
    print(f"模型参数量: {total_params:,}")
    print(f"模型大小: {total_params * 4 / 1024 / 1024:.2f} MB")

    # ==================== 训练设置 ====================
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=train_cfg['learning_rate'],
        weight_decay=train_cfg['weight_decay']
    )

    # 使用配置中的学习率调度器参数
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='min',
        factor=train_cfg.get('scheduler_factor', 0.5),
        patience=train_cfg.get('scheduler_patience', 5),
        min_lr=train_cfg.get('scheduler_min_lr', 1e-7)
    )

    # ==================== 开始训练 ====================
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        device=DEVICE,
        save_dir=str(SAVE_DIR),
        model_name=MODEL_NAME,
        accumulation_steps=train_cfg.get('gradient_accumulation_steps', 1),
        summary_dir=str(SUMMARY_DIR),  # 传入独立的TensorBoard目录
    )

    history = trainer.train(epochs=train_cfg['epochs'], early_stop_patience=train_cfg['early_stop_patience'])

    print(f"\n训练完成！结果已保存到: {SAVE_DIR}")


if __name__ == '__main__':
    main()
