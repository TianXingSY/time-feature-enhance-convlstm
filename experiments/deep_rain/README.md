# DeepRain 实验

基于 Kim et al. 2017 论文 "DeepRain: ConvLSTM Network for Precipitation Prediction using Multichannel Radar Data" 的完整复现。

## 📚 论文核心贡献

1. **Encoder-ConvLSTM-Decoder 架构**
   - Encoder: CNN 提取空间特征
   - ConvLSTM: 建模时空依赖关系
   - Decoder: 重建降水场

2. **多通道输入**
   - 降水数据
   - 时间特征（月份、日期、小时的周期编码）

3. **自回归预测**
   - 使用预测结果作为下一步输入
   - 实现长期时序预测

## 🏗️ 模型架构

```
Input Sequence (24h) 
    ↓
Encoder (CNN)
    ↓
ConvLSTM (时序建模)
    ↓
Decoder (CNN)
    ↓
Output Sequence (12h)
```

## 🚀 快速开始

```bash
# 训练模型
python experiments/deep_rain/train_deeprain.py
```

## ⚙️ 配置说明

模型配置在 `train_deeprain.py` 中：

```python
deep_rain_config = {
    'base_channels': 32,              # 基础通道数
    'convlstm_hidden_dims': [64, 128, 64],  # ConvLSTM 隐藏层维度
    'kernel_size': 3                  # 卷积核大小
}
```

## 📊 预期性能

基于论文报告和项目数据特点：

- **参数量**: ~2-5M 参数
- **显存占用**: ~2-4GB (batch_size=4)
- **训练时间**: ~2-4 小时 (50 epochs, RTX 3080)
- **预期 RMSE**: 0.05-0.15 (log1p 归一化后)

## 📁 输出文件

训练完成后将在 `experiments/deep_rain/` 目录下生成：

```
deep_rain/
├── checkpoints/
│   ├── best.pth          # 最佳模型权重
│   └── epoch_*.pth       # 定期保存的检查点
├── visualizations/
│   └── *.png             # 预测结果可视化
├── history.json          # 训练历史记录
├── test_results.json     # 测试集评估结果
└── training_history.png  # 训练曲线图
```

## 🔍 与原始论文的区别

1. **数据源**: 论文使用雷达数据，本项目使用 ERA5-Land 再分析数据
2. **空间分辨率**: 论文 256×256，本项目 80×80
3. **时间范围**: 论文关注短临预报(0-6小时)，本项目 24→12 小时
4. **输入特征**: 本项目增加了时间周期特征

## 📈 改进建议

1. **损失函数**: 尝试加权 MSE 或 focal loss
2. **注意力机制**: 添加时空注意力模块
3. **多尺度**: 引入金字塔结构
4. **数据增强**: 时空平移、旋转等增强策略
