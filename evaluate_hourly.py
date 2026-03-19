# -*- coding: utf-8 -*-
"""
逐小时预测准确性评估 - 便捷运行脚本

使用示例:
    python evaluate_hourly.py --model convlstm
    python evaluate_hourly.py --model all
    python evaluate_hourly.py --model convlstm,transformer,unet_lstm
"""

import torch
import numpy as np
import argparse
import sys
from pathlib import Path

# 添加项目根目录到路径
project_root = Path(__file__).resolve().parent
sys.path.insert(0, str(project_root))

from src.data_process.dataset import get_cached_dataloaders
from config import (
    get_data_config, get_path_config, get_model_config, get_model_save_dir
)

# 导入评估函数
from evaluation.hourly_evaluation import (
    compute_hourly_metrics,
    compute_intensity_based_metrics,
    compute_ts_scores,
    visualize_hourly_metrics,
    visualize_statistics,
    visualize_intensity_metrics,
    visualize_ts_scores,
    visualize_scatter_plot,
    save_sample_predictions,
    save_results
)


def load_model_checkpoint(model_name: str, checkpoint_path: Path, device: torch.device):
    """
    加载模型检查点

    Args:
        model_name: 模型名称
        checkpoint_path: 检查点路径
        device: 计算设备

    Returns:
        加载好的模型，如果失败返回None
    """
    if not checkpoint_path.exists():
        print(f"⚠ 检查点不存在: {checkpoint_path}")
        return None

    try:
        # 动态导入对应的模型
        if model_name == 'convlstm':
            from src.model.convlstm import get_model
        elif model_name == 'conv3d':
            from src.model.conv3d import get_model
        elif model_name == 'transformer':
            from src.model.transformer import get_model
        elif model_name == 'unet_lstm':
            from src.model.unet_lstm import get_model
        elif model_name == 'deep_rain':
            from src.model.deep_rain import get_model
        else:
            print(f"⚠ 未知模型: {model_name}")
            return None

        # 获取配置
        data_cfg = get_data_config()
        model_cfg = get_model_config(model_name)
        input_channels = 7 if data_cfg.get('use_time_features', True) else 1

        # 创建模型
        if model_name in ['convlstm', 'unet_lstm']:
            model = get_model(
                n_output=data_cfg['n_output'],
                device=device,
                input_channels=input_channels,
                **model_cfg
            )
        elif model_name in ['conv3d', 'transformer']:
            model = get_model(
                n_input=data_cfg['n_input'],
                n_output=data_cfg['n_output'],
                device=device,
                input_channels=input_channels,
                **model_cfg
            )
        elif model_name == 'deep_rain':
            model = get_model(
                n_input=data_cfg['n_input'],
                n_output=data_cfg['n_output'],
                device=device,
                input_channels=input_channels,
                **model_cfg
            )
        else:
            return None

        # 加载检查点
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()

        print(f"✓ 成功加载模型: {model_name}")
        return model

    except Exception as e:
        print(f"⚠ 加载模型 {model_name} 失败: {e}")
        return None


def evaluate_model(
    model_name: str,
    model,
    test_loader,
    device: torch.device,
    save_dir: Path,
    data_cfg: dict
) -> tuple:
    """
    评估单个模型

    Returns:
        (hourly_result, intensity_result, ts_result, hourly_predictions, hourly_targets)
    """
    print(f"\n{'='*60}")
    print(f"评估模型: {model_name.upper()}")
    print(f"{'='*60}")

    # 计算逐小时指标
    result, hourly_predictions, hourly_targets = compute_hourly_metrics(
        model=model,
        test_loader=test_loader,
        device=device,
        n_output=data_cfg['n_output'],
        transform=data_cfg.get('transform', 'log1p')
    )

    # 按降水强度分类评估
    intensity_result = compute_intensity_based_metrics(
        hourly_predictions=hourly_predictions,
        hourly_targets=hourly_targets,
        transform=data_cfg['transform']
    )

    # 计算逐小时 TS 评分
    ts_result = compute_ts_scores(
        hourly_predictions=hourly_predictions,
        hourly_targets=hourly_targets,
        transform=data_cfg.get('transform', 'log1p')
    )

    # 保存样例预测
    save_sample_predictions(
        model=model,
        test_loader=test_loader,
        device=device,
        save_dir=save_dir,
        model_name=model_name,
        n_samples=5,
        n_output=data_cfg['n_output'],
        transform=data_cfg.get('transform', 'log1p')
    )

    print(f"\n模型 {model_name} 评估完成！")

    return result, intensity_result, ts_result, hourly_predictions, hourly_targets


def main():
    parser = argparse.ArgumentParser(description='逐小时预测准确性评估')
    parser.add_argument('--model', type=str, default='all',
                       help='要评估的模型: convlstm/conv3d/transformer/unet_lstm/deep_rain/all 或用逗号分隔的多个模型')
    parser.add_argument('--batch_size', type=int, default=8,
                       help='批大小 (默认: 8)')
    parser.add_argument('--device', type=str, default='auto',
                       help='计算设备: cuda/cpu/auto (默认: auto)')
    parser.add_argument('--sample_timestamp', type=str, default='2020070723',
                       help='散点图使用的样本时间戳 (默认: 2020070723)')

    args = parser.parse_args()

    # 确定计算设备
    if args.device == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(args.device)

    print(f"\n计算设备: {device}")

    # 确定要评估的模型
    all_models = ['convlstm', 'conv3d', 'transformer', 'unet_lstm']  # 不包括deep_rain

    if args.model == 'all':
        models_to_evaluate = all_models
    else:
        models_to_evaluate = [m.strip() for m in args.model.split(',')]

    print(f"待评估模型: {', '.join(models_to_evaluate)}")

    # 加载配置
    data_cfg = get_data_config()
    path_cfg = get_path_config()

    # 创建评估结果目录结构
    eval_root = project_root / 'evaluation' / 'results'
    eval_root.mkdir(parents=True, exist_ok=True)

    # 创建分类文件夹
    comparison_dir = eval_root / 'comparison_charts'
    statistics_dir = eval_root / 'statistics_charts'
    intensity_dir = eval_root / 'intensity_charts'
    scatter_dir = eval_root / 'scatter_plots'
    samples_dir = eval_root / 'sample_predictions'

    for directory in [comparison_dir, statistics_dir, intensity_dir, scatter_dir, samples_dir]:
        directory.mkdir(exist_ok=True)

    # 加载测试数据
    print("\n" + "="*60)
    print("加载测试数据...")
    print("="*60)

    _, _, test_loader, input_channels = get_cached_dataloaders(
        data_folder=str(path_cfg['data_folder']),
        cache_dir=str(path_cfg['cache_dir']),
        n_input=data_cfg['n_input'],
        n_output=data_cfg['n_output'],
        batch_size=args.batch_size,
        train_months=data_cfg['train_months'],
        val_months=data_cfg['val_months'],
        test_months=data_cfg['test_months'],
        transform=data_cfg['transform'],
        num_workers=0,
        use_time_features=data_cfg.get('use_time_features', True)
    )

    print(f"✓ 测试集样本数: {len(test_loader.dataset)}")

    # 评估所有模型
    results_dict = {}
    intensity_dict = {}
    ts_dict = {}
    models_dict = {}  # 保存模型对象供散点图使用

    for model_name in models_to_evaluate:
        # 检查点路径 - 使用配置的输出目录
        model_save_dir = get_model_save_dir(model_name, create=False)
        checkpoint_path = model_save_dir / 'checkpoints' / 'best.pth'

        # 加载模型
        model = load_model_checkpoint(model_name, checkpoint_path, device)

        if model is None:
            print(f"⚠ 跳过模型: {model_name}")
            results_dict[model_name] = None
            continue

        # 保存模型对象
        models_dict[model_name] = model

        # 评估模型 - 样例预测保存到统一的samples_dir
        try:
            result, intensity_result, ts_result, _, _ = evaluate_model(
                model_name=model_name,
                model=model,
                test_loader=test_loader,
                device=device,
                save_dir=samples_dir,  # 修改为统一的样例目录
                data_cfg=data_cfg
            )

            results_dict[model_name] = result
            intensity_dict[model_name] = intensity_result
            ts_dict[model_name] = ts_result

            # 保存单个模型的结果JSON到根目录
            single_result_path = eval_root / f'{model_name}_metrics.json'
            save_results(
                results_dict={model_name: result},
                intensity_dict={model_name: intensity_result},
                ts_dict={model_name: ts_result},
                save_path=str(single_result_path)
            )

        except Exception as e:
            print(f"⚠ 评估模型 {model_name} 时出错: {e}")
            import traceback
            traceback.print_exc()
            results_dict[model_name] = None

    # 过滤掉失败的模型
    valid_results = {k: v for k, v in results_dict.items() if v is not None}
    valid_intensity = {k: v for k, v in intensity_dict.items() if k in valid_results}
    valid_ts = {k: v for k, v in ts_dict.items() if k in valid_results}

    if not valid_results:
        print("\n⚠ 没有成功评估的模型！")
        return

    # 生成对比可视化
    print("\n" + "="*60)
    print("生成多模型对比可视化...")
    print("="*60)

    # 基础对比图 - 保存到comparison_dir
    comparison_save_path = comparison_dir / 'hourly_metrics_comparison.png'
    visualize_hourly_metrics(
        metrics_dict=valid_results,
        save_path=str(comparison_save_path),
        n_output=data_cfg['n_output']
    )

    # 统计分析图（4张图）- 保存到statistics_dir
    visualize_statistics(
        metrics_dict=valid_results,
        save_dir=statistics_dir,
        n_output=data_cfg['n_output']
    )

    # 降水强度分类图 - 保存到intensity_dir
    if valid_intensity:
        intensity_save_path = intensity_dir / 'intensity_based_metrics.png'
        visualize_intensity_metrics(
            intensity_dict=valid_intensity,
            save_path=str(intensity_save_path),
            n_output=data_cfg['n_output']
        )

    # TS 评分折线图 - 保存到intensity_dir（同类指标放一起）
    if valid_ts:
        ts_save_path = intensity_dir / 'ts_score_hourly.png'
        visualize_ts_scores(
            ts_dict=valid_ts,
            save_path=str(ts_save_path),
            n_output=data_cfg['n_output']
        )

    # 散点图 - 保存到scatter_dir
    if models_dict:
        valid_models = {k: v for k, v in models_dict.items() if k in valid_results}
        if valid_models:
            visualize_scatter_plot(
                test_loader=test_loader,
                models_dict=valid_models,
                device=device,
                save_dir=str(scatter_dir),
                sample_timestamp=args.sample_timestamp,
                n_output=data_cfg['n_output'],
                transform=data_cfg.get('transform', 'log1p')
            )

    # 保存汇总结果到根目录
    summary_path = eval_root / 'evaluation_summary.json'
    save_results(
        results_dict=valid_results,
        intensity_dict=valid_intensity,
        ts_dict=valid_ts,
        save_path=str(summary_path)
    )

    # 打印总结
    print("\n" + "="*60)
    print("评估完成总结")
    print("="*60)

    for model_name, result in valid_results.items():
        if result:
            stats = result['statistics']['average']
            print(f"\n{model_name.upper()}:")
            print(f"  平均 MAE:  {stats['mae']:.4f}")
            print(f"  平均 RMSE: {stats['rmse']:.4f}")
            print(f"  平均 Corr: {stats['corr']:.4f}")
            if model_name in valid_ts:
                ts = valid_ts[model_name]
                for cat in ['light_rain', 'moderate_rain', 'heavy_rain', 'storm_rain']:
                    vals = [v for k, v in ts[cat].items() if k != 'mean' and not np.isnan(v)]
                    mean_ts = np.mean(vals) if vals else float('nan')
                    print(f"  平均 TS ({cat}): {mean_ts:.4f}")

    print(f"\n所有结果已保存到: {eval_root}")
    print("\n文件组织结构:")
    print(f"  📁 {comparison_dir.name}/")
    print(f"      - hourly_metrics_comparison.png (多模型对比图)")
    print(f"  📁 {statistics_dir.name}/")
    print(f"      - hourly_metrics_average.png")
    print(f"      - hourly_metrics_best.png")
    print(f"      - hourly_metrics_worst.png")
    print(f"      - hourly_metrics_std.png")
    print(f"  📁 {intensity_dir.name}/")
    print(f"      - intensity_based_metrics.png (降水强度分类图)")
    print(f"  📁 {scatter_dir.name}/")
    print(f"      - scatter_{{model}}_{{timestamp}}.png (每个模型单独的散点图)")
    print(f"  📁 {samples_dir.name}/")
    print(f"      - {{model}}/ (各模型的预测样例)")
    print(f"  📄 evaluation_summary.json (汇总结果)")
    print(f"  📄 {{model_name}}_metrics.json (各模型详细结果)")


if __name__ == '__main__':
    main()

