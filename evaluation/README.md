# 逐小时预测准确性评估系统

## 功能简介

本系统用于评估降水预测模型在测试集上的**逐小时预测准确性**，提供详细的性能分析和可视化。

## 主要特性

### 1. 多模型对比评估
- ✅ 支持同时评估多个模型（ConvLSTM, Conv3D, Transformer, UNet-LSTM）
- ✅ 自动从 `experiments/` 目录加载最佳检查点
- ✅ 健壮性设计：自动跳过缺失的模型检查点

### 2. 逐小时指标分析
对预测的12个小时，**分别计算**以下指标：
- **MSE** (Mean Squared Error)
- **RMSE** (Root Mean Squared Error)
- **MAE** (Mean Absolute Error)
- **Correlation** (相关系数)

### 3. 四种统计分析视图
- 📊 **平均状况** - 展示12小时的平均性能
- 🏆 **最佳状况** - 展示性能最好的小时
- ⚠️ **最差状况** - 展示性能最差的小时
- 📈 **标准差** - 展示性能的波动情况

### 4. 降水强度分类评估
按降水强度分为4类，分别评估：
- 🌫️ **无雨** (<0.01 mm/h)
- 🌦️ **小雨** (0.01-2.5 mm/h)
- 🌧️ **中雨** (2.5-10 mm/h)
- ⛈️ **大雨** (>10 mm/h)

### 5. 样例预测可视化
- 自动保存5个预测样例
- 并排展示输入、真实值和预测值
- 便于直观理解模型性能

---

## 使用方法

### 基础使用

```bash
# 评估单个模型
python evaluate_hourly.py --model convlstm

# 评估所有模型（推荐）
python evaluate_hourly.py --model all

# 评估指定的多个模型
python evaluate_hourly.py --model convlstm,transformer,unet_lstm
```

### 高级选项

```bash
# 指定批大小
python evaluate_hourly.py --model all --batch_size 16

# 指定计算设备
python evaluate_hourly.py --model all --device cuda
python evaluate_hourly.py --model all --device cpu

# 指定散点图使用的样本时间戳（新增）
python evaluate_hourly.py --model all --sample_timestamp 2020080512
```

### 参数说明

- `--model`: 要评估的模型
  - `all` - 评估所有模型
  - 单个模型名，如 `convlstm`
  - 多个模型，用逗号分隔，如 `convlstm,transformer`
- `--batch_size`: 批大小（默认: 8）
- `--device`: 计算设备（默认: auto，自动选择）
  - `auto` - 自动选择（优先GPU）
  - `cuda` - 使用GPU
  - `cpu` - 使用CPU
- `--sample_timestamp`: 散点图使用的样本时间戳（默认: 2020070723）
  - 格式: YYYYMMDDHH
  - 例如: 2020070723 表示 2020年7月7日23时

---

## 输出结果

### 目录结构（已优化分类）

```
evaluation/
└── results/
    ├── comparison_charts/                      # 📊 多模型对比图表
    │   └── hourly_metrics_comparison.png
    │
    ├── statistics_charts/                      # 📈 统计分析图表
    │   ├── hourly_metrics_average.png          # 平均状况图
    │   ├── hourly_metrics_best.png             # 最佳状况图
    │   ├── hourly_metrics_worst.png            # 最差状况图
    │   └── hourly_metrics_std.png              # 标准差图
    │
    ├── intensity_charts/                       # 🌧️ 降水强度分类图表
    │   └── intensity_based_metrics.png
    │
    ├── scatter_plots/                          # 📉 散点图（新增）
    │   └── scatter_plot_{timestamp}.png        # 真实值vs预测值散点图
    │
    ├── sample_predictions/                     # 🖼️ 样例预测可视化
    │   ├── convlstm/
    │   │   ├── sample_1.png
    │   │   ├── sample_2.png
    │   │   └── ...
    │   ├── transformer/
    │   │   └── ...
    │   └── ...
    │
    ├── evaluation_summary.json                 # 📄 汇总结果（JSON）
    ├── convlstm_metrics.json                   # 📄 各模型详细指标
    ├── transformer_metrics.json
    └── ...
```

### 生成的图表

#### 1. 多模型对比图 (`comparison_charts/hourly_metrics_comparison.png`)
- 4个子图展示 MSE、RMSE、MAE、Correlation
- 不同模型使用不同的线型和颜色
- X轴：预测小时（1-12）
- Y轴：对应指标值

#### 2. 统计分析图（4张，保存在 `statistics_charts/`）
- `hourly_metrics_average.png` - 平均性能
- `hourly_metrics_best.png` - 最佳性能
- `hourly_metrics_worst.png` - 最差性能
- `hourly_metrics_std.png` - 标准差（波动性）

#### 3. 降水强度分类图 (`intensity_charts/intensity_based_metrics.png`)
- 展示不同强度降水的预测准确性
- 4条曲线分别代表无雨、小雨、中雨、大雨

#### 4. 散点图（新增！`scatter_plots/scatter_{model}_{timestamp}.png`）
- **功能**: 对比真实值与预测值的关系，分析预测偏差
- **设计**: 每个模型单独生成一张2×2散点图
- **滑动窗口逻辑**: 
  - 固定选择测试集中的**目标时刻T**作为真实值锚点
  - 从测试集中收集对该时刻的不同时长预测：
    - 🔵 蓝色：提前1小时预测（样本i的t+1位置）
    - 🟠 橙色：提前6小时预测（样本i-5的t+6位置）
    - 🟢 绿色：提前12小时预测（样本i-11的t+12位置）
  - 所有预测针对同一个真实值T
- **布局**: 4个子图
  - 左上：所有降水
  - 右上：小雨 (<2.5mm/h)
  - 左下：中雨 (2.5-10mm/h)
  - 右下：大雨 (>10mm/h)
- **辅助线**: 红色虚线 y=x 表示完美预测
- **分析**:
  - **X轴：固定的真实值**（目标时刻T的实际降水量）
  - **Y轴：不同预测时长的预测值**
  - 🔵 蓝色点应该最接近y=x线（短期预测最准）
  - 🟢 绿色点通常离线较远（长期预测误差大）
  - 点在线上方 → 预测偏高
  - 点在线下方 → 预测偏低
- **参数**: `--sample_timestamp` 影响选择的锚点位置
- **输出**: 每个模型一个独立的散点图文件

#### 5. 样例预测图 (`sample_predictions/{model_name}/*.png`)
- 每个样例展示：
  - 输入序列的最后3帧
  - 12小时的真实值
  - 12小时的预测值

### JSON 结果格式

```json
{
    "models": {
        "convlstm": {
            "hourly_metrics": {
                "hour_1": {
                    "mse": 0.0234,
                    "rmse": 0.1530,
                    "mae": 0.1123,
                    "corr": 0.8567
                },
                "hour_2": { ... },
                ...
            },
            "statistics": {
                "average": { "mse": ..., "rmse": ..., "mae": ..., "corr": ... },
                "best": { ... },
                "worst": { ... },
                "std": { ... }
            },
            "intensity_metrics": {
                "no_rain": { ... },
                "light_rain": { ... },
                "moderate_rain": { ... },
                "heavy_rain": { ... }
            },
            "total_samples": 123
        },
        "transformer": { ... },
        ...
    }
}
```

---

## 技术说明

### 健壮性设计
- ✅ 自动检测模型检查点是否存在
- ✅ 加载失败时自动跳过该模型
- ✅ 至少一个模型成功时生成对比图
- ✅ 异常处理和错误提示

### 性能优化
- 使用批处理加速推理
- 使用 `torch.no_grad()` 减少内存占用
- 支持 GPU 加速

### 可视化设计
- 高分辨率输出（300 DPI）
- 支持中文显示
- 专业的配色方案
- 清晰的图例和标签

---

## 典型分析结果

### 预期趋势
1. **误差随时间增加**：MSE、RMSE、MAE 通常会随着预测时间增长而增大
2. **相关性随时间降低**：Correlation 通常会随着预测时间增长而降低
3. **大雨预测更困难**：大雨的误差通常比小雨和中雨大

### 模型对比发现
- **ConvLSTM**: 通常在短期预测（1-3小时）表现优异
- **Transformer**: 可能在长期预测（9-12小时）保持更好的相关性
- **UNet-LSTM**: 在空间细节捕捉上可能有优势

---

## 常见问题

### Q1: 某个模型没有生成结果？
**A**: 检查 `experiments/{model_name}/checkpoints/best.pth` 是否存在。如果模型未训练完成或训练失败，检查点可能不存在。

### Q2: 如何只评估特定模型？
**A**: 使用 `--model` 参数指定，例如：
```bash
python evaluate_hourly.py --model convlstm,transformer
```

### Q3: 内存不足怎么办？
**A**: 减小批大小：
```bash
python evaluate_hourly.py --model all --batch_size 4
```

### Q4: 如何查看详细的逐小时数据？
**A**: 查看 JSON 文件：`evaluation/results/{model_name}/hourly_metrics.json`

---

## 依赖要求

所有依赖已包含在项目的 `requirements.txt` 中：
- PyTorch
- NumPy
- Matplotlib
- tqdm
- Pillow (PIL)

---

## 后续扩展

可以考虑添加的功能：
- [ ] 空间分布分析（不同区域的准确性）
- [ ] 季节性分析（不同月份的性能）
- [ ] 极端事件检测（暴雨预警准确率）
- [ ] 交互式可视化（使用 Plotly）

---

## 降水强度分类标准

基于**中国气象局标准** (GB/T 28592-2012)：

| 类别 | 小时降水量 | log1p变换阈值 | 说明 |
|------|-----------|--------------|------|
| 无雨 | < 0.01 mm | < 0.01 | 基本无降水 |
| 小雨 | 0-2.5 mm | 0.01-1.253 | 轻度降水 |
| 中雨 | 2.5-10 mm | 1.253-2.398 | 中等降水 |
| 大雨 | > 10 mm | > 2.398 | 强降水及以上 |

**说明**: 
- 原始数据单位为米(m)，经过 `log1p(data_m * 1000)` 变换
- 阈值计算：`log1p(2.5)` ≈ 1.253，`log1p(10)` ≈ 2.398

---

## 作者与维护

此评估系统是降水预测项目的独立模块，可以在任何时候运行评估，无需重新训练模型。

最后更新：2026-02-11

