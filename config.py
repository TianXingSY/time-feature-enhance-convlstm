# -*- coding: utf-8 -*-
"""
项目配置文件 - 修改此文件即可适配不同数据量和模型参数
"""
from pathlib import Path

# ==================== 路径配置 ====================
PROJECT_ROOT = Path(__file__).resolve().parent
PATH_CONFIG = {
    'data_folder': '/mnt/data2/GEE_ERA5_DeepLearning/',#PROJECT_ROOT / 'GEE_ERA5_DeepLearning',
    'cache_dir': '/mnt/data/',#PROJECT_ROOT / 'processed_data' / 'cache',
    # 训练输出目录（用于保存模型、日志等）
    'output_dir': '/mnt/outputs/',#PROJECT_ROOT / 'outputs',  # 可修改为服务器路径，如: Path('/data/outputs')
    # TensorBoard日志目录（独立于模型保存目录）
    'summary_dir': PROJECT_ROOT / 'summary',  # 可修改为服务器路径，如: Path('/mnt/summary')
}

# ==================== 数据集配置 ====================
DATA_CONFIG = {
    # 数据划分（按自然月）
    'train_months': 12,
    'val_months': 2,
    'test_months': 2,
    # 时间窗口
    'n_input': 24,
    'n_output': 12,
    # 数据变换: 'log1p', 'minmax', 'standard', None
    'transform': 'log1p',
    # 时间特征开关（如果为 True，输入通道数为 7；否则为 1）
    'use_time_features': True,
}

# ==================== 训练配置（全局默认）====================
TRAIN_CONFIG = {
    'batch_size': 1,
    'epochs': 50,
    'learning_rate': 1e-3,
    'weight_decay': 1e-3,
    'num_workers': 0,
    'early_stop_patience': 10,
    'gradient_accumulation_steps': 1,
}

# ==================== 训练配置（模型覆盖）====================
TRAIN_OVERRIDES = {
    'unet_lstm': {
        'batch_size': 4,          # 减小batch size以适应更大的模型
        'learning_rate': 5e-4,    # 降低学习率以稳定训练
        'weight_decay': 1e-4,     # 增加正则化防止过拟合
        'gradient_accumulation_steps': 2,
        'early_stop_patience': 15,
    },
    'convlstm': {
        'batch_size': 8,
        'learning_rate': 5e-4,    # 降低学习率（从1e-3降到5e-4）
        'weight_decay': 1e-4,     # 增加正则化（从1e-5到1e-4）
        'gradient_accumulation_steps': 1,
        'early_stop_patience': 12,
        # 学习率调度器参数
        'scheduler_factor': 0.5,   # 衰减因子
        'scheduler_patience': 3,   # 更激进的衰减（从5降到3）
        'scheduler_min_lr': 1e-6,  # 最小学习率
    },
    'conv3d': {
        'batch_size': 4,
        'learning_rate': 5e-4,
        'weight_decay': 1e-4,
        'gradient_accumulation_steps': 2,
        'early_stop_patience': 15,
        'scheduler_factor': 0.5,
        'scheduler_patience': 3,
        'scheduler_min_lr': 1e-6,
    },
    'transformer': {
        'batch_size': 4,
        'learning_rate': 3e-4,
        'weight_decay': 1e-4,
        'early_stop_patience': 20,
        'gradient_accumulation_steps': 2,
        'scheduler_factor': 0.5,
        'scheduler_patience': 4,   # Transformer可以稍微宽容一点
        'scheduler_min_lr': 1e-6,
    },
    'deep_rain': {
        'batch_size': 4,
        'learning_rate': 1e-3,
        'weight_decay': 1e-4,
        'early_stop_patience': 10,
        'gradient_accumulation_steps': 1,
        'scheduler_factor': 0.5,
        'scheduler_patience': 3,
        'scheduler_min_lr': 1e-6,
    },
}

# ==================== 模型结构配置 ====================
# 只保留各模型 get_model() 真正使用的参数
MODEL_CONFIGS = {
    'unet_lstm': {
        'feature_dim': 128,       # 增加特征维度以保留更多信息
        'lstm_hidden': 128,       # 增加LSTM隐藏维度
        'bottleneck_dim': 64,     # 瓶颈维度
        'lstm_layers': 2,         # LSTM层数
        'lstm_dropout': 0.15,     # 降低dropout防止欠拟合
        'fc_dropout': 0.15,
        'unet_dropout': 0.1,
        'pooling': 'gap',
    },
    'convlstm': {
        'hidden_dim': 64,
        'num_layers': 3,
        'kernel_size': 3,
    },
    'conv3d': {
        'base_channels': 48,      # 增加基础通道数
        'dropout': 0.1,           # 添加dropout控制过拟合
    },
    'transformer': {
        'd_model': 256,           # 增加模型维度
        'nhead': 8,
        'num_layers': 4,
        'dim_feedforward': 1024,  # 增加前馈层维度
        'dropout': 0.15,          # 适当增加dropout
        'spatial_features': 64,   # 空间特征通道数
        'spatial_size': 10,       # 增大空间特征尺寸
    },
    'deep_rain': {
        'base_channels': 32,
        'convlstm_hidden_dims': [64, 128, 64],
        'kernel_size': 3,
    },
}


# ==================== 配置访问函数 ====================
def get_path_config():
    """获取路径配置，确保所有路径都是Path对象"""
    config = PATH_CONFIG.copy()
    # 确保所有路径值都是Path对象
    for key, value in config.items():
        if value is not None and not isinstance(value, Path):
            config[key] = Path(value)
    return config


def get_data_config():
    return DATA_CONFIG.copy()


def get_train_config(model_name: str = None):
    """获取训练配置（传入模型名则合并模型专属覆盖）"""
    base = TRAIN_CONFIG.copy()
    if model_name and model_name in TRAIN_OVERRIDES:
        base.update(TRAIN_OVERRIDES[model_name])
    return base


def get_model_config(model_name: str):
    """获取模型结构配置"""
    if model_name not in MODEL_CONFIGS:
        raise ValueError(f"未知模型: {model_name}, 可用: {list(MODEL_CONFIGS.keys())}")
    return MODEL_CONFIGS[model_name].copy()


def get_model_save_dir(model_name: str, create: bool = True):
    """获取模型保存目录（在output_dir下）

    Args:
        model_name: 模型名称 (如 'conv3d', 'transformer' 等)
        create: 是否自动创建目录

    Returns:
        Path: 模型保存目录路径
    """
    output_dir = PATH_CONFIG['output_dir']

    # 确保output_dir是Path对象
    if not isinstance(output_dir, Path):
        output_dir = Path(output_dir)

    model_dir = output_dir / model_name

    if create:
        model_dir.mkdir(parents=True, exist_ok=True)
        # 创建子目录
        (model_dir / 'checkpoints').mkdir(exist_ok=True)
        (model_dir / 'visualizations').mkdir(exist_ok=True)

    return model_dir


def get_summary_dir(model_name: str, create: bool = True):
    """获取TensorBoard日志目录（在summary_dir下）

    Args:
        model_name: 模型名称 (如 'conv3d', 'transformer' 等)
        create: 是否自动创建目录

    Returns:
        Path: TensorBoard日志目录路径
    """
    summary_root = PATH_CONFIG['summary_dir']

    # 确保summary_root是Path对象
    if not isinstance(summary_root, Path):
        summary_root = Path(summary_root)

    summary_dir = summary_root / model_name

    if create:
        summary_dir.mkdir(parents=True, exist_ok=True)

    return summary_dir


def validate_config():
    """验证配置有效性"""
    d = get_data_config()
    assert d['train_months'] >= 1 and d['val_months'] >= 1 and d['test_months'] >= 1
    assert d['n_input'] >= 1 and d['n_output'] >= 1
    for name in TRAIN_OVERRIDES:
        t = get_train_config(name)
        assert t['batch_size'] >= 1 and t['epochs'] >= 1 and t['learning_rate'] > 0
        assert int(t.get('gradient_accumulation_steps', 1)) >= 1
    print("✅ 配置验证通过")
    return True


def print_config():
    """打印当前配置"""
    print("=" * 60)
    print("当前配置")
    print("=" * 60)
    print("\n路径:")
    for k, v in PATH_CONFIG.items():
        print(f"  {k}: {v}")
    print("\n数据:")
    for k, v in DATA_CONFIG.items():
        print(f"  {k}: {v}")
    print("\n训练（按模型）:")
    for name in TRAIN_OVERRIDES:
        t = get_train_config(name)
        print(
            f"  [{name}] batch={t['batch_size']}, lr={t['learning_rate']}, wd={t['weight_decay']}, "
            f"patience={t['early_stop_patience']}, accum={t.get('gradient_accumulation_steps', 1)}"
        )
    print("=" * 60)


if __name__ == '__main__':
    validate_config()
    print_config()
