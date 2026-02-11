# -*- coding: utf-8 -*-
"""
快速测试评估系统
"""

import sys
from pathlib import Path

project_root = Path(__file__).resolve().parent
sys.path.insert(0, str(project_root))

# 检查必要的文件和目录
print("="*60)
print("检查评估系统...")
print("="*60)

# 1. 检查评估模块
try:
    from evaluation.hourly_evaluation import (
        compute_hourly_metrics,
        compute_intensity_based_metrics,
        visualize_hourly_metrics,
        visualize_statistics,
        visualize_intensity_metrics,
        save_sample_predictions,
        save_results
    )
    print("✓ 评估模块导入成功")
except Exception as e:
    print(f"✗ 评估模块导入失败: {e}")
    sys.exit(1)

# 2. 检查实验目录和模型检查点
experiments_dir = project_root / 'experiments'
models = ['convlstm', 'conv3d', 'transformer', 'unet_lstm']

print("\n检查模型检查点:")
available_models = []
for model_name in models:
    checkpoint_path = experiments_dir / model_name / 'checkpoints' / 'best.pth'
    if checkpoint_path.exists():
        print(f"  ✓ {model_name}: {checkpoint_path}")
        available_models.append(model_name)
    else:
        print(f"  ✗ {model_name}: 检查点不存在")

if not available_models:
    print("\n⚠ 警告: 没有找到任何模型检查点！")
    print("   请先训练模型，或确保检查点位于正确位置。")
else:
    print(f"\n可用模型: {', '.join(available_models)}")

# 3. 检查数据缓存
cache_dir = project_root / 'processed_data' / 'cache'
if cache_dir.exists():
    cache_files = list(cache_dir.glob('*'))
    print(f"\n✓ 数据缓存目录存在: {len(cache_files)} 个文件")
else:
    print("\n⚠ 数据缓存目录不存在，首次运行时会自动创建")

# 4. 创建结果目录
results_dir = project_root / 'evaluation' / 'results'
results_dir.mkdir(parents=True, exist_ok=True)
print(f"\n✓ 结果目录: {results_dir}")

print("\n" + "="*60)
print("系统检查完成！")
print("="*60)

if available_models:
    print("\n可以运行评估了！")
    print("\n使用示例:")
    print(f"  python evaluate_hourly.py --model {available_models[0]}")
    print(f"  python evaluate_hourly.py --model all")
else:
    print("\n请先训练模型后再进行评估。")
    print("\n训练示例:")
    print("  cd experiments/convlstm")
    print("  python train_convlstm.py")

