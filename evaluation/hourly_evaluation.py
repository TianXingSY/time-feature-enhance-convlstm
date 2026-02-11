# -*- coding: utf-8 -*-
"""
逐小时预测准确性评估

降水强度分类标准：
--------------------
参考：中国气象局降水强度标准（GB/T 28592-2012）

原始数据：
  - 单位：米(m)，来源 ERA5-Land 总降水量
  - 变换：log1p(data_m * 1000) 将米转为毫米后进行对数变换

小时降水强度分类：
  - 小雨：   < 2.5 mm/h
  - 中雨：   2.5-10 mm/h
  - 大雨：   10-25 mm/h
  - 暴雨：   25-50 mm/h
  - 大暴雨： 50-100 mm/h
  - 特大暴雨：> 100 mm/h

本评估简化为4类：
  - 无雨：< 0.01 (log1p变换后)
  - 小雨：< 2.5 mm/h
  - 中雨：2.5-10 mm/h
  - 大雨：> 10 mm/h (合并大雨及以上类别)
"""

import torch
import numpy as np
from pathlib import Path
from tqdm import tqdm
import json
from typing import Dict, List, Tuple
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # 非交互式后端
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']  # 支持中文
plt.rcParams['axes.unicode_minus'] = False


def compute_hourly_metrics(
    model,
    test_loader,
    device: torch.device,
    n_output: int = 12
) -> Tuple[Dict, List[torch.Tensor], List[torch.Tensor]]:
    """
    在测试集上计算每个小时的预测指标

    Args:
        model: 训练好的模型
        test_loader: 测试数据加载器
        device: 计算设备
        n_output: 输出时间步数（默认12小时）

    Returns:
        包含逐小时指标的字典
    """
    model.eval()

    # 初始化存储结构：每个小时的所有预测和真实值
    hourly_predictions = [[] for _ in range(n_output)]
    hourly_targets = [[] for _ in range(n_output)]

    print("\n在测试集上进行推理...")
    with torch.no_grad():
        for inputs, targets in tqdm(test_loader, desc='推理中'):
            inputs = inputs.to(device)
            targets = targets.to(device)

            outputs = model(inputs)

            # 分离每个小时的数据
            for hour in range(n_output):
                hourly_predictions[hour].append(outputs[:, hour, ...].cpu())
                hourly_targets[hour].append(targets[:, hour, ...].cpu())

    # 合并所有batch
    hourly_predictions_tensor = []
    hourly_targets_tensor = []
    for hour in range(n_output):
        hourly_predictions_tensor.append(torch.cat(hourly_predictions[hour], dim=0))
        hourly_targets_tensor.append(torch.cat(hourly_targets[hour], dim=0))

    # 计算每个小时的指标
    print("\n计算逐小时指标...")
    hourly_metrics = {}

    for hour in range(n_output):
        pred = hourly_predictions_tensor[hour]
        target = hourly_targets_tensor[hour]

        # 计算基本指标
        mse = torch.mean((pred - target) ** 2).item()
        rmse = np.sqrt(mse)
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

        hourly_metrics[f'hour_{hour+1}'] = {
            'mse': mse,
            'rmse': rmse,
            'mae': mae,
            'corr': corr
        }

    # 计算整体统计
    all_mse = [hourly_metrics[f'hour_{h+1}']['mse'] for h in range(n_output)]
    all_rmse = [hourly_metrics[f'hour_{h+1}']['rmse'] for h in range(n_output)]
    all_mae = [hourly_metrics[f'hour_{h+1}']['mae'] for h in range(n_output)]
    all_corr = [hourly_metrics[f'hour_{h+1}']['corr'] for h in range(n_output)]

    statistics = {
        'average': {
            'mse': np.mean(all_mse),
            'rmse': np.mean(all_rmse),
            'mae': np.mean(all_mae),
            'corr': np.mean(all_corr)
        },
        'best': {
            'mse': np.min(all_mse),
            'rmse': np.min(all_rmse),
            'mae': np.min(all_mae),
            'corr': np.max(all_corr)
        },
        'worst': {
            'mse': np.max(all_mse),
            'rmse': np.max(all_rmse),
            'mae': np.max(all_mae),
            'corr': np.min(all_corr)
        },
        'std': {
            'mse': np.std(all_mse),
            'rmse': np.std(all_rmse),
            'mae': np.std(all_mae),
            'corr': np.std(all_corr)
        }
    }

    result = {
        'metrics_by_hour': hourly_metrics,
        'statistics': statistics,
        'total_samples': len(test_loader.dataset)
    }

    return result, hourly_predictions_tensor, hourly_targets_tensor


def compute_intensity_based_metrics(
    hourly_predictions: List[torch.Tensor],
    hourly_targets: List[torch.Tensor],
    transform: str = 'log1p'
) -> Dict:
    """
    按降水强度分类评估

    Args:
        hourly_predictions: 每小时的预测列表
        hourly_targets: 每小时的真实值列表
        transform: 数据变换类型

    Returns:
        按强度分类的指标字典
    """
    print("\n按降水强度分类评估...")

    n_output = len(hourly_predictions)

    # ============================================================
    # 降水强度分类标准（参考中国气象局标准）
    # ============================================================
    # 数据说明：
    #   - 原始数据单位：米(m)
    #   - log1p变换：log1p(data_m * 1000) 将米转为毫米后变换
    #
    # 中国气象局降水强度标准（小时降水量）：
    #   - 小雨：  1小时降水量 < 2.5 mm
    #   - 中雨：  1小时降水量 2.5-10 mm
    #   - 大雨：  1小时降水量 10-25 mm
    #   - 暴雨：  1小时降水量 25-50 mm
    #   - 大暴雨：1小时降水量 50-100 mm
    #   - 特大暴雨：1小时降水量 > 100 mm
    #
    # 本评估分类（简化为4类）：
    #   - 无雨：  < 0.01 (变换后)
    #   - 小雨：  0.01 到 log1p(2.5) ≈ 1.253
    #   - 中雨：  log1p(2.5) 到 log1p(10) ≈ 2.398
    #   - 大雨：  > log1p(10) ≈ 2.398 (包含大雨及以上)
    # ============================================================

    if transform == 'log1p':
        # log1p变换后的阈值
        # 数据变换：log1p(原始m值 * 1000)
        # 所以阈值：log1p(毫米数)，例如 2.5mm → log1p(2.5) ≈ 1.253
        threshold_light = np.log1p(2.5)      # ≈ 1.253
        threshold_moderate = np.log1p(10)    # ≈ 2.398
        print(f"  使用 log1p 变换阈值:")
        print(f"    小雨阈值: log1p(2.5) = {threshold_light:.3f}")
        print(f"    中雨阈值: log1p(10) = {threshold_moderate:.3f}")
    else:
        # 如果没有变换，直接使用原始阈值（单位：m）
        threshold_light = 2.5 / 1000    # 转为米
        threshold_moderate = 10.0 / 1000
        print(f"  使用原始数据阈值（单位：m）:")
        print(f"    小雨阈值: {threshold_light:.6f} m")
        print(f"    中雨阈值: {threshold_moderate:.6f} m")

    intensity_metrics = {
        'light_rain': {},      # 小雨
        'moderate_rain': {},   # 中雨
        'heavy_rain': {},      # 大雨
        'no_rain': {}          # 无雨
    }

    for hour in range(n_output):
        pred = hourly_predictions[hour]
        target = hourly_targets[hour]

        # 分类掩码
        no_rain_mask = target < 0.01  # 基本无降水
        light_rain_mask = (target >= 0.01) & (target < threshold_light)
        moderate_rain_mask = (target >= threshold_light) & (target < threshold_moderate)
        heavy_rain_mask = target >= threshold_moderate

        for category, mask in [
            ('no_rain', no_rain_mask),
            ('light_rain', light_rain_mask),
            ('moderate_rain', moderate_rain_mask),
            ('heavy_rain', heavy_rain_mask)
        ]:
            if mask.sum() > 0:
                pred_cat = pred[mask]
                target_cat = target[mask]

                mse = torch.mean((pred_cat - target_cat) ** 2).item()
                mae = torch.mean(torch.abs(pred_cat - target_cat)).item()

                # 相关系数
                pred_flat = pred_cat.flatten()
                target_flat = target_cat.flatten()

                if len(pred_flat) > 1:
                    pred_mean = torch.mean(pred_flat)
                    target_mean = torch.mean(target_flat)

                    numerator = torch.sum((pred_flat - pred_mean) * (target_flat - target_mean))
                    denominator = torch.sqrt(
                        torch.sum((pred_flat - pred_mean) ** 2) *
                        torch.sum((target_flat - target_mean) ** 2)
                    )
                    corr = (numerator / (denominator + 1e-8)).item()
                else:
                    corr = 0.0

                intensity_metrics[category][f'hour_{hour+1}'] = {
                    'mse': mse,
                    'mae': mae,
                    'corr': corr,
                    'count': mask.sum().item()
                }
            else:
                intensity_metrics[category][f'hour_{hour+1}'] = {
                    'mse': 0.0,
                    'mae': 0.0,
                    'corr': 0.0,
                    'count': 0
                }

    return intensity_metrics


def visualize_hourly_metrics(
    metrics_dict: Dict[str, Dict],
    save_path: str,
    n_output: int = 12
):
    """
    可视化逐小时指标 - 多模型对比（显示每个小时的趋势变化）

    Args:
        metrics_dict: {model_name: metrics_data}
        save_path: 保存路径
        n_output: 输出时间步数
    """
    print(f"\n生成可视化图表...")

    hours = list(range(1, n_output + 1))

    # 定义不同模型的线型和颜色
    styles = [
        {'color': '#1f77b4', 'linestyle': '-', 'marker': 'o'},   # 蓝色实线
        {'color': '#ff7f0e', 'linestyle': '--', 'marker': 's'},  # 橙色虚线
        {'color': '#2ca02c', 'linestyle': '-.', 'marker': '^'},  # 绿色点划线
        {'color': '#d62728', 'linestyle': ':', 'marker': 'D'},   # 红色点线
        {'color': '#9467bd', 'linestyle': '-', 'marker': 'v'},   # 紫色实线
    ]

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle('逐小时预测准确性评估 - 多模型对比\n（展示预测时长1-12小时的指标变化趋势）',
                 fontsize=16, fontweight='bold')

    metrics_names = ['mse', 'rmse', 'mae', 'corr']
    titles = ['MSE (Mean Squared Error)', 'RMSE (Root Mean Squared Error)',
              'MAE (Mean Absolute Error)', 'Correlation Coefficient']

    for idx, (metric_name, title) in enumerate(zip(metrics_names, titles)):
        ax = axes[idx // 2, idx % 2]

        for model_idx, (model_name, data) in enumerate(metrics_dict.items()):
            if data is None:
                continue

            values = [data['metrics_by_hour'][f'hour_{h}'][metric_name] for h in hours]
            style = styles[model_idx % len(styles)]

            ax.plot(hours, values,
                   label=model_name,
                   linewidth=2.5,
                   markersize=8,
                   **style)

        ax.set_xlabel('预测小时（未来第N小时）', fontsize=12, fontweight='bold')
        ax.set_ylabel(metric_name.upper(), fontsize=12, fontweight='bold')
        ax.set_title(title, fontsize=13, fontweight='bold')
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.legend(loc='best', fontsize=10, framealpha=0.9)
        ax.set_xticks(hours)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✓ 保存图表: {save_path}")


def visualize_statistics(
    metrics_dict: Dict[str, Dict],
    save_dir: Path,
    n_output: int = 12
):
    """
    生成4张统计图：平均、最佳、最差、标准差
    这些图展示每个模型在12小时预测中的统计汇总（单值柱状图）

    Args:
        metrics_dict: {model_name: metrics_data}
        save_dir: 保存目录
        n_output: 输出时间步数
    """
    print("\n生成统计分析图表...")

    # 定义模型颜色
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']

    stat_types = ['average', 'best', 'worst', 'std']
    stat_titles = ['平均状况', '最佳状况', '最差状况', '标准差']
    stat_descriptions = [
        '各模型在12小时预测中的平均表现',
        '各模型在12小时预测中的最佳表现',
        '各模型在12小时预测中的最差表现',
        '各模型在12小时预测中的标准差（波动程度）'
    ]

    for stat_type, stat_title, stat_desc in zip(stat_types, stat_titles, stat_descriptions):
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle(f'逐小时预测 - {stat_title} - 多模型对比\n{stat_desc}',
                     fontsize=16, fontweight='bold')

        metrics_names = ['mse', 'rmse', 'mae', 'corr']
        titles = ['MSE', 'RMSE', 'MAE', 'Correlation']

        for idx, (metric_name, title) in enumerate(zip(metrics_names, titles)):
            ax = axes[idx // 2, idx % 2]

            model_names = []
            values = []

            for model_name, data in metrics_dict.items():
                if data is None:
                    continue

                # 从statistics字段获取统计值
                stat_value = data['statistics'][stat_type][metric_name]
                model_names.append(model_name)
                values.append(stat_value)

            # 绘制柱状图
            x_pos = np.arange(len(model_names))
            bars = ax.bar(x_pos, values,
                         color=[colors[i % len(colors)] for i in range(len(model_names))],
                         alpha=0.8, edgecolor='black', linewidth=1.5)

            # 在柱子上添加数值标签
            for i, (bar, val) in enumerate(zip(bars, values)):
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{val:.4f}',
                       ha='center', va='bottom', fontsize=9, fontweight='bold')

            ax.set_xlabel('模型', fontsize=12, fontweight='bold')
            ax.set_ylabel(f'{title} ({stat_title})', fontsize=12, fontweight='bold')
            ax.set_title(f'{title} - {stat_title}', fontsize=13, fontweight='bold')
            ax.set_xticks(x_pos)
            ax.set_xticklabels(model_names, rotation=45, ha='right')
            ax.grid(True, alpha=0.3, linestyle='--', axis='y')

        plt.tight_layout()
        save_path = save_dir / f'hourly_metrics_{stat_type}.png'
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"✓ 保存 {stat_title} 图表: {save_path}")


def visualize_intensity_metrics(
    intensity_dict: Dict[str, Dict],
    save_path: str,
    n_output: int = 12
):
    """
    可视化按降水强度分类的指标 - 多模型横向对比

    设计：每个模型一个子图，横向排列成一行
    每个子图内展示4条曲线：无雨/小雨/中雨/大雨的MAE变化

    Args:
        intensity_dict: {model_name: intensity_metrics}
        save_path: 保存路径
        n_output: 输出时间步数
    """
    print("\n生成降水强度分类图表...")

    if not intensity_dict:
        print("⚠ 没有可用的强度数据，跳过生成")
        return

    hours = list(range(1, n_output + 1))

    # 强度类别定义
    categories = ['no_rain', 'light_rain', 'moderate_rain', 'heavy_rain']
    category_labels = [
        '无雨',
        '小雨(<2.5mm/h)',
        '中雨(2.5-10mm/h)',
        '大雨(>10mm/h)'
    ]
    colors = ['#808080', '#90EE90', '#FFD700', '#FF6347']

    # 默认展示Correlation指标（相关系数，反映预测一致性）
    metric_name = 'corr'

    model_names = list(intensity_dict.keys())
    n_models = len(model_names)

    # 动态调整图片大小：每个模型6英寸宽
    fig_width = max(6 * n_models, 12)
    fig_height = 5

    # 创建子图：1行N列，共享Y轴便于对比
    fig, axes = plt.subplots(1, n_models, figsize=(fig_width, fig_height), sharey=True)
    fig.suptitle(f'按降水强度分类的逐小时预测准确性（指标：{metric_name.upper()}）',
                 fontsize=16, fontweight='bold', y=0.98)

    # 处理单模型情况（axes不是数组）
    if n_models == 1:
        axes = [axes]

    # 为每个模型绘制子图
    for ax, model_name in zip(axes, model_names):
        data = intensity_dict[model_name]

        # 绘制4条强度曲线
        for cat_idx, (category, label) in enumerate(zip(categories, category_labels)):
            values = []
            for h in hours:
                hour_key = f'hour_{h}'
                # 安全获取数据，缺失时用0
                value = data.get(category, {}).get(hour_key, {}).get(metric_name, 0.0)
                values.append(value)

            ax.plot(hours, values,
                   label=label,
                   color=colors[cat_idx],
                   linewidth=2.2,
                   marker='o',
                   markersize=5,
                   alpha=0.9)

        # 子图样式
        ax.set_title(model_name.upper(), fontsize=13, fontweight='bold')
        ax.set_xlabel('预测小时', fontsize=11, fontweight='bold')
        ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.8)
        ax.set_xticks(hours)

        # 只在第一个子图添加Y轴标签
        if ax == axes[0]:
            ax.set_ylabel(metric_name.upper(), fontsize=11, fontweight='bold')

    # 统一图例放在图外右侧
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels,
              loc='center left',
              bbox_to_anchor=(1.0, 0.5),
              fontsize=10,
              framealpha=0.95,
              title='降水强度',
              title_fontsize=11)

    # 调整布局，为右侧图例留出空间
    plt.tight_layout(rect=[0, 0, 0.92, 0.96])
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✓ 保存降水强度分类图表: {save_path}")


def save_sample_predictions(
    model,
    test_loader,
    device: torch.device,
    save_dir: Path,
    n_samples: int = 5,
    n_output: int = 12
):
    """
    保存样例预测的可视化

    Args:
        model: 训练好的模型
        test_loader: 测试数据加载器
        device: 计算设备
        save_dir: 保存目录
        n_samples: 保存的样例数量
        n_output: 输出时间步数
    """
    print(f"\n保存 {n_samples} 个预测样例...")

    model.eval()
    sample_dir = save_dir / 'sample_predictions'
    sample_dir.mkdir(exist_ok=True)

    saved_count = 0
    with torch.no_grad():
        for batch_idx, (inputs, targets) in enumerate(test_loader):
            if saved_count >= n_samples:
                break

            inputs = inputs.to(device)
            targets = targets.to(device)
            outputs = model(inputs)

            # 只保存batch中的第一个样本
            input_seq = inputs[0].cpu()      # (n_input, C, H, W)
            target_seq = targets[0].cpu()    # (n_output, C, H, W)
            output_seq = outputs[0].cpu()    # (n_output, C, H, W)

            # 创建大图：显示输入序列最后3帧 + 所有输出帧（真实和预测）
            n_input_show = min(3, input_seq.shape[0])
            n_cols = n_input_show + n_output

            fig, axes = plt.subplots(2, n_cols, figsize=(n_cols * 3, 6))
            fig.suptitle(f'预测样例 #{saved_count + 1}', fontsize=14, fontweight='bold')

            # 显示输入序列的最后几帧
            for i in range(n_input_show):
                idx = input_seq.shape[0] - n_input_show + i
                frame = input_seq[idx, 0].numpy()  # 只显示第一个通道

                axes[0, i].imshow(frame, cmap='viridis', vmin=0, vmax=frame.max())
                axes[0, i].set_title(f'Input t-{n_input_show - i}', fontsize=10)
                axes[0, i].axis('off')
                axes[1, i].axis('off')

            # 显示预测和真实值
            for t in range(n_output):
                col = n_input_show + t

                # 真实值
                target_frame = target_seq[t, 0].numpy()
                axes[0, col].imshow(target_frame, cmap='viridis', vmin=0, vmax=target_frame.max())
                axes[0, col].set_title(f'True t+{t+1}', fontsize=10)
                axes[0, col].axis('off')

                # 预测值
                output_frame = output_seq[t, 0].numpy()
                axes[1, col].imshow(output_frame, cmap='viridis', vmin=0, vmax=output_frame.max())
                axes[1, col].set_title(f'Pred t+{t+1}', fontsize=10)
                axes[1, col].axis('off')

            plt.tight_layout()
            save_path = sample_dir / f'sample_{saved_count + 1}.png'
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            plt.close()

            saved_count += 1

    print(f"✓ 已保存 {saved_count} 个样例到: {sample_dir}")


def save_results(
    results_dict: Dict[str, Dict],
    intensity_dict: Dict[str, Dict],
    save_path: str
):
    """
    保存评估结果到JSON文件

    Args:
        results_dict: {model_name: metrics_data}
        intensity_dict: {model_name: intensity_metrics}
        save_path: 保存路径
    """
    output = {
        'models': {},
        'comparison': {
            'evaluated_models': list(results_dict.keys())
        }
    }

    for model_name, data in results_dict.items():
        if data is not None:
            output['models'][model_name] = {
                'hourly_metrics': data['metrics_by_hour'],
                'statistics': data['statistics'],
                'total_samples': data['total_samples']
            }

            if model_name in intensity_dict:
                output['models'][model_name]['intensity_metrics'] = intensity_dict[model_name]

    with open(save_path, 'w', encoding='utf-8') as f:
        json.dump(output, f, indent=4, ensure_ascii=False)

    print(f"\n✓ 评估结果已保存: {save_path}")

