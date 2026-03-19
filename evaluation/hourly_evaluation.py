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
matplotlib.use('Agg')  # Non-interactive backend
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'Liberation Sans']
plt.rcParams['axes.unicode_minus'] = False


def compute_hourly_metrics(
    model,
    test_loader,
    device: torch.device,
    n_output: int = 12,
    transform: str = 'log1p'
) -> Tuple[Dict, List[torch.Tensor], List[torch.Tensor]]:
    """
    在测试集上计算每个小时的预测指标（在物理量空间评估）

    Args:
        model: 训练好的模型
        test_loader: 测试数据加载器
        device: 计算设备
        n_output: 输出时间步数（默认12小时）
        transform: 数据变换方式，用于逆变换还原物理量（mm/h）

    Returns:
        包含逐小时指标的字典（指标基于还原后的 mm/h 值计算）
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

    def inverse_transform(x: torch.Tensor) -> torch.Tensor:
        """逆变换，还原为 mm/h 物理量"""
        if transform == 'log1p':
            # log1p(data_m * 1000) -> expm1 -> mm
            return torch.clamp(torch.expm1(x), min=0.0)
        elif transform == 'minmax':
            # minmax 没有全局 min/max 信息，只能原样返回并给出警告
            return x
        elif transform == 'standard':
            # standard 同上
            return x
        else:
            return x

    # 计算每个小时的指标
    print("\n计算逐小时指标（物理量空间，单位 mm/h）...")
    hourly_metrics = {}

    for hour in range(n_output):
        # 逆变换还原为物理量（mm/h）
        pred = inverse_transform(hourly_predictions_tensor[hour])
        target = inverse_transform(hourly_targets_tensor[hour])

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
    按降水强度分类评估（在物理量空间评估，单位 mm/h）

    数据先逆变换还原为 mm/h，再按中国气象局标准划分强度类别。

    Args:
        hourly_predictions: 每小时的预测列表（变换域）
        hourly_targets: 每小时的真实值列表（变换域）
        transform: 数据变换类型，用于逆变换

    Returns:
        按强度分类的指标字典（指标基于 mm/h 物理量计算）
    """
    print("\n按降水强度分类评估（物理量空间，单位 mm/h）...")

    n_output = len(hourly_predictions)

    # ============================================================
    # 降水强度分类标准（参考中国气象局标准，GB/T 28592-2012）
    # 本评估简化为5类（均基于还原后的 mm/h 值）：
    #   - 无雨：  < 0.01 mm/h
    #   - 小雨：  0.01 ~ 2.5 mm/h
    #   - 中雨：  2.5 ~ 10 mm/h
    #   - 大雨：  10 ~ 20 mm/h
    #   - 暴雨：  >= 20 mm/h（含暴雨、大暴雨、特大暴雨）
    # ============================================================
    threshold_no_rain  = 0.01   # mm/h
    threshold_light    = 2.5    # mm/h
    threshold_moderate = 10.0   # mm/h
    threshold_heavy    = 20.0   # mm/h

    print(f"  降水强度阈值（物理量，单位 mm/h）:")
    print(f"    无雨阈值:   < {threshold_no_rain} mm/h")
    print(f"    小雨阈值:   {threshold_no_rain} ~ {threshold_light} mm/h")
    print(f"    中雨阈值:   {threshold_light} ~ {threshold_moderate} mm/h")
    print(f"    大雨阈值:   {threshold_moderate} ~ {threshold_heavy} mm/h")
    print(f"    暴雨阈值:   >= {threshold_heavy} mm/h")

    def inverse_transform(x: torch.Tensor) -> torch.Tensor:
        """逆变换，还原为 mm/h 物理量"""
        if transform == 'log1p':
            return torch.clamp(torch.expm1(x), min=0.0)
        else:
            return x

    intensity_metrics = {
        'no_rain': {},       # 无雨
        'light_rain': {},    # 小雨
        'moderate_rain': {}, # 中雨
        'heavy_rain': {},    # 大雨
        'storm_rain': {},    # 暴雨
    }

    for hour in range(n_output):
        pred   = inverse_transform(hourly_predictions[hour])
        target = inverse_transform(hourly_targets[hour])

        # 分类掩码（基于物理量 mm/h）
        no_rain_mask       = target < threshold_no_rain
        light_rain_mask    = (target >= threshold_no_rain)  & (target < threshold_light)
        moderate_rain_mask = (target >= threshold_light)    & (target < threshold_moderate)
        heavy_rain_mask    = (target >= threshold_moderate) & (target < threshold_heavy)
        storm_rain_mask    = target >= threshold_heavy

        for category, mask in [
            ('no_rain',       no_rain_mask),
            ('light_rain',    light_rain_mask),
            ('moderate_rain', moderate_rain_mask),
            ('heavy_rain',    heavy_rain_mask),
            ('storm_rain',    storm_rain_mask),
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


def compute_ts_scores(
    hourly_predictions: List[torch.Tensor],
    hourly_targets: List[torch.Tensor],
    transform: str = 'log1p'
) -> Dict:
    """
    计算逐小时 TS（Threat Score / Critical Success Index）评分

    TS = hits / (hits + misses + false_alarms)

    按降水强度分4个阈值等级（物理量空间，单位 mm/h）：
      - 小雨：>= 0.01 mm/h
      - 中雨：>= 2.5  mm/h
      - 大雨：>= 10.0 mm/h
      - 暴雨：>= 20.0 mm/h

    Args:
        hourly_predictions: 每小时的预测列表（变换域）
        hourly_targets:     每小时的真实值列表（变换域）
        transform:          数据变换方式，用于逆变换

    Returns:
        {
          'light_rain':    {'hour_1': ts, ..., 'mean': mean_ts},   # >= 0.01 mm/h
          'moderate_rain': {'hour_1': ts, ..., 'mean': mean_ts},   # >= 2.5  mm/h
          'heavy_rain':    {'hour_1': ts, ..., 'mean': mean_ts},   # >= 10.0 mm/h
          'storm_rain':    {'hour_1': ts, ..., 'mean': mean_ts},   # >= 20.0 mm/h
        }
    """
    print("\n计算逐小时 TS 评分（物理量空间，单位 mm/h）...")

    def inverse_transform(x: torch.Tensor) -> torch.Tensor:
        if transform == 'log1p':
            return torch.clamp(torch.expm1(x), min=0.0)
        return x

    # 降水事件判定阈值（mm/h）
    thresholds = {
        'light_rain':    0.01,   # 小雨：有降水
        'moderate_rain': 2.5,    # 中雨
        'heavy_rain':    10.0,   # 大雨
        'storm_rain':    20.0,   # 暴雨
    }

    n_output = len(hourly_predictions)
    ts_scores: Dict[str, Dict[str, float]] = {cat: {} for cat in thresholds}

    for hour in range(n_output):
        pred   = inverse_transform(hourly_predictions[hour])
        target = inverse_transform(hourly_targets[hour])

        hour_key = f'hour_{hour + 1}'

        for cat, thr in thresholds.items():
            pred_event   = pred   >= thr
            target_event = target >= thr

            hits         = (pred_event  &  target_event).sum().item()
            misses       = (~pred_event &  target_event).sum().item()
            false_alarms = (pred_event  & ~target_event).sum().item()

            denominator = hits + misses + false_alarms
            ts = hits / denominator if denominator > 0 else float('nan')

            ts_scores[cat][hour_key] = ts

    # 计算各强度等级平均 TS 并写入返回结果
    print(f"\n  {'等级':<15s} {'阈值':>10s}   {'平均 TS':>10s}")
    print(f"  {'-'*40}")
    for cat, thr in thresholds.items():
        valid_vals = [v for v in ts_scores[cat].values() if not np.isnan(v)]
        mean_ts = float(np.mean(valid_vals)) if valid_vals else float('nan')
        ts_scores[cat]['mean'] = mean_ts
        label = f">= {thr:.2f} mm/h"
        print(f"  {cat:<15s} {label:>12s}   {mean_ts:>10.4f}")

    return ts_scores


def visualize_ts_scores(
    ts_dict: Dict[str, Dict],
    save_path: str,
    n_output: int = 12
):
    """
    绘制各模型逐小时 TS 评分折线图（多模型对比，每个强度等级一个子图）

    Args:
        ts_dict:   {model_name: ts_scores}，ts_scores 由 compute_ts_scores 返回
        save_path: 图片保存路径
        n_output:  预报时长（小时数）
    """
    print("\n生成 TS 评分折线图...")

    if not ts_dict:
        print("⚠ 没有可用的 TS 数据，跳过生成")
        return

    hours = list(range(1, n_output + 1))

    categories = ['light_rain', 'moderate_rain', 'heavy_rain', 'storm_rain']
    cat_titles = [
        'Light Rain TS  (≥ 0.01 mm/h)',
        'Moderate Rain TS  (≥ 2.5 mm/h)',
        'Heavy Rain TS  (≥ 10.0 mm/h)',
        'Storm Rain TS  (≥ 20.0 mm/h)',
    ]

    # 不同模型的线型 / 颜色 / 标记
    styles = [
        {'color': '#1f77b4', 'linestyle': '-',  'marker': 'o'},
        {'color': '#ff7f0e', 'linestyle': '--', 'marker': 's'},
        {'color': '#2ca02c', 'linestyle': '-.', 'marker': '^'},
        {'color': '#d62728', 'linestyle': ':',  'marker': 'D'},
        {'color': '#9467bd', 'linestyle': '-',  'marker': 'v'},
    ]

    fig, axes = plt.subplots(1, 4, figsize=(24, 5), sharey=False)
    fig.suptitle(
        'Hourly TS Score (Threat Score) - Multi-Model Comparison\n'
        'TS = hits / (hits + misses + false_alarms)',
        fontsize=15, fontweight='bold'
    )

    for col, (cat, title) in enumerate(zip(categories, cat_titles)):
        ax = axes[col]

        for model_idx, (model_name, ts_scores) in enumerate(ts_dict.items()):
            if ts_scores is None:
                continue

            values = [ts_scores[cat].get(f'hour_{h}', float('nan')) for h in hours]
            mean_ts = ts_scores[cat].get('mean', float('nan'))
            style  = styles[model_idx % len(styles)]

            # 图例中显示模型名 + 平均 TS
            mean_str = f'{mean_ts:.3f}' if not np.isnan(mean_ts) else 'N/A'
            label = f'{model_name}  (avg={mean_str})'

            ax.plot(
                hours, values,
                label=label,
                linewidth=2.5,
                markersize=7,
                **style
            )

        ax.set_title(title, fontsize=12, fontweight='bold')
        ax.set_xlabel('Forecast Hour', fontsize=11, fontweight='bold')
        ax.set_ylabel('TS Score', fontsize=11, fontweight='bold')
        ax.set_ylim(0, 1)
        ax.set_xticks(hours)
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.legend(loc='best', fontsize=9, framealpha=0.9)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✓ 保存 TS 评分图表: {save_path}")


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
    fig.suptitle('Hourly Prediction Accuracy - Multi-Model Comparison\n(Metric trends for 1-12 hour predictions)',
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

        ax.set_xlabel('Forecast Hour (Future Hour N)', fontsize=12, fontweight='bold')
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
    stat_titles = ['Average Performance', 'Best Performance', 'Worst Performance', 'Standard Deviation']
    stat_descriptions = [
        'Average performance of models across 12-hour predictions',
        'Best performance of models across 12-hour predictions',
        'Worst performance of models across 12-hour predictions',
        'Standard deviation of models across 12-hour predictions (volatility)'
    ]

    for stat_type, stat_title, stat_desc in zip(stat_types, stat_titles, stat_descriptions):
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle(f'Hourly Prediction - {stat_title} - Multi-Model Comparison\n{stat_desc}',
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

            ax.set_xlabel('Model', fontsize=12, fontweight='bold')
            ax.set_ylabel(f'{title} ({stat_title})', fontsize=12, fontweight='bold')
            ax.set_title(f'{title} - {stat_title}', fontsize=13, fontweight='bold')
            ax.set_xticks(x_pos)
            ax.set_xticklabels(model_names, rotation=45, ha='right')
            ax.grid(True, alpha=0.3, linestyle='--', axis='y')

        plt.tight_layout()
        save_path = save_dir / f'hourly_metrics_{stat_type}.png'
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"✓ Saved {stat_title} chart: {save_path}")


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
    categories = ['no_rain', 'light_rain', 'moderate_rain', 'heavy_rain', 'storm_rain']
    category_labels = [
        'No Rain (<0.01mm/h)',
        'Light Rain (0.01~2.5mm/h)',
        'Moderate Rain (2.5~10mm/h)',
        'Heavy Rain (10~20mm/h)',
        'Storm Rain (>=20mm/h)',
    ]
    colors = ['#808080', '#90EE90', '#FFD700', '#FF6347', '#9B59B6']

    # 默认展示Correlation指标（相关系数，反映预测一致性）
    metric_name = 'corr'

    model_names = list(intensity_dict.keys())
    n_models = len(model_names)

    # 动态调整图片大小：每个模型6英寸宽
    fig_width = max(6 * n_models, 12)
    fig_height = 5

    # 创建子图：1行N列，共享Y轴便于对比
    fig, axes = plt.subplots(1, n_models, figsize=(fig_width, fig_height), sharey=True)
    fig.suptitle(f'Hourly Prediction Accuracy by Precipitation Intensity (Metric: {metric_name.upper()})',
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
        ax.set_xlabel('Forecast Hour', fontsize=11, fontweight='bold')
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
              title='Precipitation Intensity',
              title_fontsize=11)

    # 调整布局，为右侧图例留出空间
    plt.tight_layout(rect=[0, 0, 0.92, 0.96])
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✓ 保存降水强度分类图表: {save_path}")


def visualize_scatter_plot(
    test_loader,
    models_dict: Dict[str, any],
    device: torch.device,
    save_dir: str,
    sample_timestamp: str = '2020070723',
    n_output: int = 12,
    transform: str = 'log1p'
):
    """
    为每个模型单独生成真实值vs预测值的散点图（物理量空间，单位 mm/h）
    使用滑动窗口逻辑：固定目标时刻t，对比t-1、t-6、t-12时刻对t的预测

    Args:
        test_loader: 测试数据加载器
        models_dict: {model_name: model} 模型字典
        device: 计算设备
        save_dir: 保存目录（每个模型一个文件）
        sample_timestamp: 样本时间戳 (格式: YYYYMMDDHH)
        n_output: 输出时间步数
        transform: 数据变换方式，用于逆变换还原为 mm/h
    """
    print(f"\n生成散点图 (使用滑动窗口逻辑，物理量空间 mm/h)...")

    def inverse_transform_np(x: np.ndarray) -> np.ndarray:
        """逆变换，还原为 mm/h 物理量"""
        if transform == 'log1p':
            return np.clip(np.expm1(x), 0.0, None)
        return x

    # 降水强度阈值（物理量，单位 mm/h）
    threshold_light = 2.5       # mm/h
    threshold_moderate = 10.0   # mm/h

    print(f"  从测试集收集样本...")

    # 确定需要的样本索引
    # 选择第12个样本作为锚点（索引11），确保有足够的历史样本
    anchor_sample_idx = 11
    needed_indices = {
        anchor_sample_idx,      # 锚点样本（提前1h预测）
        anchor_sample_idx - 5,  # 提前6h预测
        anchor_sample_idx - 11  # 提前12h预测
    }

    # 只收集需要的样本（避免内存溢出）
    collected_samples = {}
    sample_count = 0

    with torch.no_grad():
        for batch_idx, (inputs, targets) in enumerate(test_loader):
            batch_size = inputs.shape[0]

            for i in range(batch_size):
                global_idx = batch_idx * test_loader.batch_size + i

                if global_idx in needed_indices:
                    collected_samples[global_idx] = {
                        'input': inputs[i:i+1].cpu(),
                        'target': targets[i:i+1].cpu()
                    }

                sample_count = global_idx + 1

                # 如果已经收集完所有需要的样本，提前退出
                if len(collected_samples) == len(needed_indices):
                    break

            if len(collected_samples) == len(needed_indices):
                break

    if anchor_sample_idx not in collected_samples:
        print(f"⚠ 测试集样本数不足（需要至少{anchor_sample_idx + 1}个样本），跳过散点图生成")
        return

    print(f"  总样本数: {sample_count}")
    print(f"  已收集需要的{len(collected_samples)}个样本")

    # 获取锚点样本的真实值（该样本的输入最后时刻后的第一个预测时刻）
    # 这代表时刻 T，逆变换还原为 mm/h
    true_anchor = inverse_transform_np(
        collected_samples[anchor_sample_idx]['target'][0, 0, 0].numpy().flatten()
    )  # (H*W,)，单位 mm/h

    print(f"  锚点样本索引: {anchor_sample_idx}")
    print(f"  目标时刻: T (样本{anchor_sample_idx}的第1个预测时刻)")

    # 获取所有模型的预测
    # 时间轴说明：
    # - 样本i的输入最后时刻 = Ti
    # - 样本i的预测序列 = [Ti+1, Ti+2, ..., Ti+12]
    #
    # 锚点时刻 T = T_anchor_sample + 1 (样本anchor的第1个预测时刻)
    # 要收集对该锚点T的三个不同时长的预测：
    # 1. 样本[anchor]的预测[0] → T_anchor+1 = T (提前1小时预测)
    # 2. 样本[anchor-5]的预测[5] → T_anchor-5+6 = T_anchor+1 = T (提前6小时预测)
    # 3. 样本[anchor-11]的预测[11] → T_anchor-11+12 = T_anchor+1 = T (提前12小时预测)

    sample_offsets = [0, -5, -11]  # 相对于锚点的样本偏移
    pred_positions = [0, 5, 11]    # 预测序列中的位置（t+1, t+6, t+12）
    pred_labels = ['1h lead', '6h lead', '12h lead']
    pred_colors = ['#1f77b4', '#ff7f0e', '#2ca02c']  # 蓝、橙、绿（按时间近到远）

    predictions_dict = {}

    for model_name, model in models_dict.items():
        if model is None:
            continue

        model.eval()
        predictions_dict[model_name] = {
            'preds': [],
            'valid': []
        }

        with torch.no_grad():
            for offset, pred_pos in zip(sample_offsets, pred_positions):
                sample_idx = anchor_sample_idx + offset

                # 检查样本是否已收集
                if sample_idx not in collected_samples:
                    predictions_dict[model_name]['preds'].append(None)
                    predictions_dict[model_name]['valid'].append(False)
                    continue

                # 获取该样本的输入
                input_sample = collected_samples[sample_idx]['input'].to(device)

                # 模型预测
                output = model(input_sample)

                # 提取对应位置的预测（对应到目标时刻T），逆变换还原为 mm/h
                pred_at_t = inverse_transform_np(
                    output[0, pred_pos, 0].cpu().numpy().flatten()
                )  # (H*W,)，单位 mm/h

                predictions_dict[model_name]['preds'].append(pred_at_t)
                predictions_dict[model_name]['valid'].append(True)

    if not predictions_dict:
        print("⚠ 没有可用的模型预测，跳过散点图生成")
        return



    # 4个子图类别: 所有降水、小雨、中雨、大雨
    categories = [
        ('all', 'All Precipitation', lambda x: np.ones_like(x, dtype=bool)),
        ('light', 'Light Rain (<2.5mm/h)', lambda x: (x >= 0.01) & (x < threshold_light)),
        ('moderate', 'Moderate Rain (2.5-10mm/h)', lambda x: (x >= threshold_light) & (x < threshold_moderate)),
        ('heavy', 'Heavy Rain (>10mm/h)', lambda x: (x >= threshold_moderate))
    ]

    # 为每个模型单独生成一张图
    for model_name, pred_data in predictions_dict.items():
        fig, axes = plt.subplots(2, 2, figsize=(14, 14))
        fig.suptitle(f'{model_name.upper()} - True vs Predicted Scatter Plot\n'
                    f'Fixed target time T (sample {anchor_sample_idx} t+1), comparing different forecast lead times',
                     fontsize=16, fontweight='bold')

        axes = axes.flatten()

        for cat_idx, (cat_name, cat_label, mask_fn) in enumerate(categories):
            ax = axes[cat_idx]

            # 应用类别掩码到真实值
            mask = mask_fn(true_anchor)
            true_filtered = true_anchor[mask]

            # 在每个子图上绘制3个预测时长的散点
            for idx, (pred_vals, valid, label, color) in enumerate(
                zip(pred_data['preds'], pred_data['valid'], pred_labels, pred_colors)
            ):
                if not valid or pred_vals is None:
                    continue

                # 应用掩码到预测值
                pred_filtered = pred_vals[mask]

                # 绘制散点（使用透明度避免重叠）
                if len(true_filtered) > 0 and len(pred_filtered) > 0:
                    ax.scatter(true_filtered, pred_filtered,
                             alpha=0.35, s=18, color=color, label=label)

            # 绘制 y=x 辅助线
            if len(true_filtered) > 0:
                min_val = true_filtered.min()
                max_val = true_filtered.max()
                ax.plot([min_val, max_val], [min_val, max_val],
                       'r--', linewidth=2, label='y=x', alpha=0.7)

            # 设置标签和标题
            ax.set_xlabel('True Value (mm/h)', fontsize=11, fontweight='bold')
            ax.set_ylabel('Predicted Value (mm/h)', fontsize=11, fontweight='bold')
            ax.set_title(cat_label, fontsize=12, fontweight='bold')

            ax.grid(True, alpha=0.3, linestyle='--')
            ax.legend(loc='upper left', fontsize=9)

            # 设置相同的坐标轴范围以便对比
            ax.set_aspect('equal', adjustable='box')

        plt.tight_layout()
        save_path = Path(save_dir) / f'scatter_{model_name}_{sample_timestamp}.png'
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"✓ 保存散点图: {save_path}")


def save_sample_predictions(
    model,
    test_loader,
    device: torch.device,
    save_dir: Path,
    model_name: str,
    n_samples: int = 5,
    n_output: int = 12,
    transform: str = 'log1p'
):
    """
    保存样例预测的可视化（图像以物理量 mm/h 显示）

    Args:
        model: 训练好的模型
        test_loader: 测试数据加载器
        device: 计算设备
        save_dir: 保存目录（直接保存到此目录）
        model_name: 模型名称
        n_samples: 保存的样例数量
        n_output: 输出时间步数
        transform: 数据变换方式，用于逆变换还原为 mm/h
    """
    print(f"\n保存 {n_samples} 个预测样例...")

    def inverse_transform_np(x: np.ndarray) -> np.ndarray:
        if transform == 'log1p':
            return np.clip(np.expm1(x), 0.0, None)
        return x

    model.eval()
    # 直接使用提供的目录，按模型名创建子目录
    sample_dir = save_dir / model_name
    sample_dir.mkdir(exist_ok=True, parents=True)

    saved_count = 0
    with torch.no_grad():
        for batch_idx, (inputs, targets) in enumerate(test_loader):
            if saved_count >= n_samples:
                break

            inputs = inputs.to(device)
            targets = targets.to(device)
            outputs = model(inputs)

            # 只保存batch中的第一个样本，逆变换还原为 mm/h
            input_seq = inverse_transform_np(inputs[0].cpu().numpy())    # (n_input, C, H, W)
            target_seq = inverse_transform_np(targets[0].cpu().numpy())  # (n_output, C, H, W)
            output_seq = inverse_transform_np(outputs[0].cpu().numpy())  # (n_output, C, H, W)

            # 创建大图：显示输入序列最后3帧 + 所有输出帧（真实和预测）
            n_input_show = min(3, input_seq.shape[0])
            n_cols = n_input_show + n_output

            fig, axes = plt.subplots(2, n_cols, figsize=(n_cols * 3, 6))
            fig.suptitle(f'Prediction Sample #{saved_count + 1} (mm/h)', fontsize=14, fontweight='bold')

            # 显示输入序列的最后几帧
            for i in range(n_input_show):
                idx = input_seq.shape[0] - n_input_show + i
                frame = input_seq[idx, 0]  # 只显示第一个通道

                axes[0, i].imshow(frame, cmap='viridis', vmin=0, vmax=frame.max())
                axes[0, i].set_title(f'Input t-{n_input_show - i}', fontsize=10)
                axes[0, i].axis('off')
                axes[1, i].axis('off')

            # 显示预测和真实值
            for t in range(n_output):
                col = n_input_show + t

                # 真实值
                target_frame = target_seq[t, 0]
                axes[0, col].imshow(target_frame, cmap='viridis', vmin=0, vmax=target_frame.max())
                axes[0, col].set_title(f'True t+{t+1}', fontsize=10)
                axes[0, col].axis('off')

                # 预测值
                output_frame = output_seq[t, 0]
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
    save_path: str,
    ts_dict: Dict[str, Dict] = None
):
    """
    保存评估结果到JSON文件

    Args:
        results_dict:   {model_name: metrics_data}
        intensity_dict: {model_name: intensity_metrics}
        save_path:      保存路径
        ts_dict:        {model_name: ts_scores}，可选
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

            if ts_dict and model_name in ts_dict:
                output['models'][model_name]['ts_scores'] = ts_dict[model_name]

    with open(save_path, 'w', encoding='utf-8') as f:
        json.dump(output, f, indent=4, ensure_ascii=False)

    print(f"\n✓ 评估结果已保存: {save_path}")

