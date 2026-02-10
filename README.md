# 降水预测深度学习项目

基于深度学习的时空降水预测系统，支持多种神经网络架构，专为气象预报和水文建模设计。

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.8%2B-blue" alt="Python Version">
  <img src="https://img.shields.io/badge/PyTorch-2.0%2B-orange" alt="PyTorch Version">
  <img src="https://img.shields.io/badge/license-MIT-green" alt="License">
  <img src="https://img.shields.io/badge/status-Stable-brightgreen" alt="Status">
</p>

## 🌟 项目特点

- **5种先进模型**: 集成 ConvLSTM、3D CNN、U-Net+LSTM、Transformer、**DeepRain** 五种主流架构
- **论文复现**: DeepRain 基于 Kim et al. 2017 论文完整实现 Encoder-ConvLSTM-Decoder 架构
- **智能缓存**: 首次运行自动预处理并缓存数据，显著提升训练效率
- **时间特征工程**: 内置月份、日期、小时的周期编码，增强模型时序建模能力
- **统一配置**: 所有模型使用集中配置管理 (`config.py`)，一键切换实验参数
- **完整评估**: MSE、RMSE、MAE、相关系数等多维度性能评估
- **可视化监控**: 自动生成训练曲线和预测结果对比图

## 📁 项目结构

```
Precipitation/
├── GEE_ERA5_DeepLearning/          # 原始 TIF 数据文件
├── processed_data/                  # 预处理缓存目录（自动生成）
│   └── cache/                       # 缓存数据
├── src/                             # 源代码
│   ├── data_process/                # 数据处理模块
│   │   └── dataset.py               # 数据集加载器（支持缓存和时间特征）
│   ├── model/                       # 模型定义
│   │   ├── convlstm.py              # ConvLSTM 模型
│   │   ├── conv3d.py                # 3D CNN 模型
│   │   ├── unet_lstm.py             # U-Net + LSTM 模型
│   │   ├── transformer.py           # Transformer 模型
│   │   └── deep_rain.py             # DeepRain 模型（论文复现）
│   ├── trainer/                     # 训练器
│   │   └── trainer.py               # 通用训练器类（优化版）
│   └── utils/                       # 工具函数
│       ├── metrics.py               # 评估指标
│       └── visualization.py         # 可视化工具
├── experiments/                     # 实验文件夹
│   ├── convlstm/                    # ConvLSTM 实验
│   │   └── train_convlstm.py        # ConvLSTM 训练脚本
│   ├── conv3d/                      # 3D CNN 实验
│   │   └── train_conv3d.py          # 3D CNN 训练脚本
│   ├── unet_lstm/                   # U-Net + LSTM 实验
│   │   └── train_unet_lstm.py       # U-Net + LSTM 训练脚本
│   ├── transformer/                 # Transformer 实验
│   │   └── train_transformer.py     # Transformer 训练脚本
│   └── deep_rain/                   # DeepRain 实验
│       ├── train_deeprain.py        # DeepRain 训练脚本
│       ├── README.md                # DeepRain 模型说明
│       └── MODEL_STRUCTURE.md       # 架构详细文档
├── config.py                        # 集中配置文件
├── 文件检验/                        # 数据检验工具
│   └── 时间完整性检验.py            # 检验 TIF 文件完整性
├── .gitignore                       # Git 忽略文件配置
└── requirements.txt                 # Python 依赖

```

## 主要特性

### ✨ 核心功能
- **5种深度学习模型**: ConvLSTM、3D CNN、U-Net + LSTM、Transformer、**DeepRain (论文复现)**
- **智能缓存机制**: 首次运行自动预处理并缓存数据，大幅提升后续训练速度
- **时间特征支持**: 可选择添加月份、日期、小时的周期编码特征
- **集中配置管理**: 统一的 `config.py` 配置文件，便于调整各种参数
- **灵活数据划分**: 按自然月份划分训练/验证/测试集
- **完善的评估体系**: MSE、RMSE、MAE、相关系数等多维评估指标
- **可视化监控**: 自动生成训练曲线和预测结果可视化

### ⚡ 性能优化
- **梯度累积**: 在显存受限情况下模拟更大的 batch size
- **早停机制**: 验证损失不改善时自动停止训练
- **学习率调度**: 自适应调整学习率
- **显存优化**: 移除了过度激进的显存清理调用

## 数据说明

- **数据来源**: Google Earth Engine (GEE) - ERA5-Land Hourly
- **波段**: total_precipitation (总降水量，单位: m)
- **空间范围**: 东经 107-117°，北纬 25-35°
- **时间范围**: 2020-07-01 00:00 至 2021-06-30 23:00 (共 8760 个时间点)
- **空间分辨率**: 80×80 像素
- **时间步长**: 1 小时
- **投影方式**: EPSG:3857

## 模型说明

### 1. ConvLSTM
- **架构**: CNN 编码器 → ConvLSTM 层 → CNN 解码器
- **优势**: 结合空间卷积和时序记忆，适合时空数据
- **参数量**: 约 50-100 MB
- **适用场景**: 需要长时序依赖建模的降水预测

### 2. 3D CNN
- **架构**: 3D 卷积编码器 → 时间自适应池化 → 3D 卷积解码器
- **优势**: 训练快速，显存占用小
- **参数量**: 约 30-50 MB
- **适用场景**: 快速原型验证，短时预测

### 3. U-Net + LSTM
- **架构**: U-Net 空间编码 → LSTM 时序建模 → 空间解码
- **优势**: U-Net 擅长空间重建，LSTM 处理时序
- **参数量**: 约 100-150 MB
- **适用场景**: 需要精细空间特征的降水预测

### 4. Transformer
- **架构**: 空间编码 → Transformer 时序建模 → 空间解码
- **优势**: 自注意力机制捕捉长距离依赖，全局上下文建模
- **参数量**: 约 80-120 MB
- **适用场景**: 需要建模复杂时空依赖关系的高精度预测

### 5. DeepRain ⭐ (论文复现)
- **架构**: Encoder-ConvLSTM-Decoder + 自回归预测
- **论文来源**: Kim et al. 2017 "DeepRain: ConvLSTM Network for Precipitation Prediction"
- **优势**: 结合空间编码器、ConvLSTM 时序建模和自回归预测机制
- **参数量**: 约 2.2M (~8 MB)
- **特点**: 
  - 3层 CNN 编码器提取空间特征
  - 多层 ConvLSTM [64, 128, 64] 建模时序依赖
  - 转置卷积解码器重建降水场
  - 自回归预测：将预测结果作为下一步输入
- **适用场景**: 需要长期时序预测和多通道输入（降水+时间特征）的场景

## 模型对比

| 模型 | 参数量 | Batch Size | Learning Rate | 特点 | 推荐场景 |
|------|--------|-----------|---------------|------|----------|
| 3D CNN | ~0.6M | 8 | 1e-3 | 训练快速 | 快速原型 |
| ConvLSTM | ~1.2M | 8 | 1e-3 | 时空建模 | 短期预测 |
| **DeepRain** | **~2.2M** | **4** | **1e-3** | **论文架构** | **长期预测** |
| Transformer | ~2.8M | 4 | 1e-4 | 自注意力 | 复杂依赖 |
| U-Net+LSTM | ~3.5M | 2 | 5e-4 | 精细空间 | 高精度预测 |

## 配置说明

项目采用集中配置管理，在 `config.py` 中可以调整所有关键参数：

### 数据配置
```python
DATA_CONFIG = {
    'n_input': 24,           # 输入时长（小时）
    'n_output': 12,          # 预测时长（小时）
    'train_months': 8,       # 训练集月数
    'val_months': 2,         # 验证集月数
    'test_months': 2,        # 测试集月数
    'transform': 'log1p',    # 数据变换方式
    'use_time_features': True # 是否使用时间特征（新增）
}
```

### 时间特征说明
当 `use_time_features=True` 时：
- 输入通道数从 1 增加到 7（原始降水 + 6 个时间特征）
- 时间特征包括：月份、日期、小时的正弦/余弦编码
- 帮助模型学习季节性和昼夜变化模式

**注意事项**：
- 启用时间特征会增加显存消耗，可能需要减小 batch_size
- 修改此配置后需要删除 `processed_data/cache/` 目录重新生成缓存
- 训练和推理时必须使用相同的配置

### 安装依赖

```powershell
pip install -r requirements.txt
```

### 检查 CUDA

```powershell
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}'); print(f'CUDA version: {torch.version.cuda}')"
```

## 使用方法

### 1. 数据完整性检验

```powershell
cd 文件检验
python 时间完整性检验.py
```

### 2. 训练模型

#### ConvLSTM
```powershell
cd experiments\convlstm
python train_convlstm.py
```

#### 3D CNN
```powershell
cd experiments\conv3d
python train_conv3d.py
```

#### U-Net + LSTM
```powershell
cd experiments\unet_lstm
python train_unet_lstm.py
```

#### Transformer
```powershell
cd experiments\transformer
python train_transformer.py
```

#### DeepRain (论文复现)
```powershell
cd experiments\deep_rain
python train_deeprain.py
```

### 3. 训练参数说明

在各训练脚本中可修改以下参数：

- `N_INPUT`: 输入时长（小时），默认 24
- `N_OUTPUT`: 预测时长（小时），默认 12
- `BATCH_SIZE`: 批次大小，默认 4-8
- `EPOCHS`: 训练轮数，默认 50
- `LEARNING_RATE`: 学习率，默认 1e-3

### 4. 实验结果

训练完成后，每个模型会在对应的 `experiments/<model_name>/` 目录下生成：

- `checkpoints/best.pth`: 最佳模型权重
- `training_history.png`: 训练曲线
- `visualizations/`: 预测可视化结果
- `test_results.json`: 测试集评估结果
- `history.json`: 完整训练历史

## 硬件要求

- **GPU**: NVIDIA 3060 Laptop (6GB 显存) 或更好
- **内存**: 16GB
- **存储**: 至少 5GB 可用空间

## 显存优化建议

如果显存不足，可以尝试：

1. 减小 batch_size (4 → 2)
2. 减小输入时长 N_INPUT (24 → 12)
3. 使用梯度累积
4. 使用混合精度训练 (torch.cuda.amp)

## 评估指标

- **MSE**: 均方误差
- **RMSE**: 均方根误差
- **MAE**: 平均绝对误差
- **Correlation**: 皮尔逊相关系数

## 可视化

训练过程中会自动生成：
- 每 5 个 epoch 保存验证集预测样本可视化
- 训练完成后绘制完整训练曲线

## 注意事项

1. **Windows 系统**: DataLoader 的 `num_workers` 建议设为 0
2. **数据归一化**: 默认使用 log1p 变换处理降水量的偏态分布
3. **早停机制**: 验证损失 10 个 epoch 不改善时自动停止训练
4. **学习率调度**: 使用 ReduceLROnPlateau，验证损失停滞时自动降低学习率

## 常见问题

### Q: 显存不足 (CUDA out of memory)
A: 减小 BATCH_SIZE 或 N_INPUT，或使用 3D CNN 模型

### Q: 训练速度慢
A: 检查是否使用 GPU，设置 num_workers=0 (Windows)

### Q: 数据缓存功能说明
A: 首次运行训练脚本时，会自动预处理所有 TIF 文件并缓存到 `processed_data/cache/` 目录。
后续训练将直接使用缓存，大幅提升数据加载速度（以空间换时间）。
缓存文件约占用 200-300 MB 磁盘空间。如需重建缓存，可删除 `processed_data/cache/` 目录。

### Q: 验证损失不下降
A: 尝试降低学习率，增加正则化，或使用数据增强

## 后续改进方向

1. **数据增强**: 随机翻转、旋转、噪声注入
2. **注意力机制**: 添加时空注意力模块
3. **多尺度预测**: 同时预测不同时间尺度
4. **集成学习**: 结合多个模型的预测结果
5. **物理约束**: 引入降水物理方程作为损失项
6. **更多论文复现**: 持续集成最新的时空预测模型

## 参考文献

- Kim et al. (2017). "DeepRain: ConvLSTM Network for Precipitation Prediction using Multichannel Radar Data"
- Shi et al. (2015). "Convolutional LSTM Network: A Machine Learning Approach for Precipitation Nowcasting"

## 更新日志

- **2026-02-11**: 添加 DeepRain 模型（基于 Kim et al. 2017 论文完整复现）
- **2026-02-10**: 优化配置系统，所有模型使用统一配置管理
- **2026-02-09**: 项目创建，集成4种基础模型

## 许可证

MIT License

## 联系方式

如有问题或建议，欢迎提交 Issue 或 Pull Request。
