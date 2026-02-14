# -*- coding: utf-8 -*-
"""
统一训练脚本 - 从项目根目录启动任何模型的训练

用法:
    python train.py --model conv3d
    python train.py --model transformer
    python train.py --model unet_lstm
    python train.py --model convlstm
    python train.py --model deep_rain
"""

import argparse
import sys
from pathlib import Path

# 添加项目根目录到路径
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))


def main():
    parser = argparse.ArgumentParser(description='训练降水预测模型')
    parser.add_argument(
        '--model',
        type=str,
        required=True,
        choices=['conv3d', 'transformer', 'unet_lstm', 'convlstm', 'deep_rain'],
        help='选择要训练的模型'
    )
    parser.add_argument(
        '--gpu',
        type=int,
        default=None,
        help='指定GPU设备编号（可选，用于多GPU环境）'
    )

    args = parser.parse_args()

    # 设置GPU（如果指定）
    if args.gpu is not None:
        import os
        os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)
        print(f"使用GPU: {args.gpu}")

    # 导入对应模型的训练脚本
    model_name = args.model
    print(f"\n{'='*60}")
    print(f"开始训练模型: {model_name.upper()}")
    print(f"{'='*60}\n")

    if model_name == 'conv3d':
        from experiments.conv3d.train_conv3d import main as train_main
    elif model_name == 'transformer':
        from experiments.transformer.train_transformer import main as train_main
    elif model_name == 'unet_lstm':
        from experiments.unet_lstm.train_unet_lstm import main as train_main
    elif model_name == 'convlstm':
        from experiments.convlstm.train_convlstm import main as train_main
    elif model_name == 'deep_rain':
        from experiments.deep_rain.train_deeprain import main as train_main
    else:
        raise ValueError(f"未知模型: {model_name}")

    # 运行训练
    train_main()


if __name__ == '__main__':
    main()

