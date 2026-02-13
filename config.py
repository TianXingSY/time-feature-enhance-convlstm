# -*- coding: utf-8 -*-
"""
项目配置文件 - 修改此文件即可适配不同数据量和模型参数
"""
from pathlib import Path

# ==================== 路径配置 ====================
PROJECT_ROOT = Path(__file__).resolve().parent
PATH_CONFIG = {
    'data_folder': '/mnt/data',#PROJECT_ROOT / 'GEE_ERA5_DeepLearning',
    'cache_dir': PROJECT_ROOT / 'processed_data' / 'cache',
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
        'batch_size': 8,  # 统一为 ConvLSTM 的配置
        'learning_rate': 1e-3,  # 统一为 ConvLSTM 的配置
        'weight_decay': 1e-5,  # 统一为 ConvLSTM 的配置
        'gradient_accumulation_steps': 1,  # 统一为 ConvLSTM 的配置
    },
    'convlstm': {
        'batch_size': 8,
        'learning_rate': 1e-3,
        'weight_decay': 1e-5,
        'gradient_accumulation_steps': 1,
    },
    'conv3d': {
        'batch_size': 8,
        'learning_rate': 1e-3,
        'weight_decay': 1e-5,
        'gradient_accumulation_steps': 1,
    },
    'transformer': {
        'batch_size': 8,  # 统一为 ConvLSTM 的配置
        'learning_rate': 1e-3,  # 统一为 ConvLSTM 的配置
        'weight_decay': 1e-5,  # 统一为 ConvLSTM 的配置
        'early_stop_patience': 15,
        'gradient_accumulation_steps': 1,
    },
    'deep_rain': {
        'batch_size': 4,
        'learning_rate': 1e-3,
        'weight_decay': 1e-4,
        'early_stop_patience': 10,
        'gradient_accumulation_steps': 1,
    },
}

# ==================== 模型结构配置 ====================
# 只保留各模型 get_model() 真正使用的参数
MODEL_CONFIGS = {
    'unet_lstm': {
        'feature_dim': 64,        # 降低特征维度以减少复杂度
        'lstm_hidden': 64,      # 降低LSTM隐藏维度
        'bottleneck_dim': 32,   # 降低瓶颈维度
        'pooling': 'gap',       # 保持全局平均池化
    },
    'convlstm': {
        'hidden_dim': 64,
        'num_layers': 3,
        'kernel_size': 3,
    },
    'conv3d': {
        'base_channels': 32,
    },
    'transformer': {
        'd_model': 128,
        'nhead': 8,
        'num_layers': 4,
        'dim_feedforward': 512,
        'dropout': 0.1,
        'spatial_size': 8,  # 空间特征尺寸：8, 16, 20, 24 等。越大表达能力越强，显存占用越高
    },
    'deep_rain': {
        'base_channels': 32,
        'convlstm_hidden_dims': [64, 128, 64],
        'kernel_size': 3,
    },
}


# ==================== 配置访问函数 ====================
def get_path_config():
    return PATH_CONFIG.copy()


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
