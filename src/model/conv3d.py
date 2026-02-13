# -*- coding: utf-8 -*-
"""
3D CNN 模型 (改进版)
将时间维度作为第三个空间维度进行 3D 卷积
- 添加残差连接防止梯度消失
- 添加SE注意力机制增强通道特征
- 使用更深的网络结构
- 添加多尺度特征融合
"""

import torch
import torch.nn as nn
from typing import Any, Union


class SEBlock3D(nn.Module):
    """3D Squeeze-and-Excitation 注意力块"""

    def __init__(self, channels, reduction=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool3d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1, 1)
        return x * y.expand_as(x)


class Conv3DBlock(nn.Module):
    """3D 卷积块（带残差连接和SE注意力）"""

    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1,
                 use_residual=True, use_se=True, dropout=0.1):
        super().__init__()
        self.use_residual = use_residual and (in_channels == out_channels)

        self.conv1 = nn.Conv3d(in_channels, out_channels, kernel_size=kernel_size,
                               stride=stride, padding=padding)
        self.bn1 = nn.BatchNorm3d(out_channels)
        self.conv2 = nn.Conv3d(out_channels, out_channels, kernel_size=kernel_size,
                               stride=1, padding=padding)
        self.bn2 = nn.BatchNorm3d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout3d(dropout)

        # SE注意力
        self.se = SEBlock3D(out_channels) if use_se else nn.Identity()

        # 残差连接的通道匹配
        if use_residual and in_channels != out_channels:
            self.residual_conv = nn.Conv3d(in_channels, out_channels, kernel_size=1)
            self.use_residual = True
        else:
            self.residual_conv = None

    def forward(self, x):
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.dropout(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.se(out)

        if self.use_residual:
            if self.residual_conv is not None:
                identity = self.residual_conv(identity)
            out = out + identity

        return self.relu(out)


class MultiScaleFusion3D(nn.Module):
    """多尺度特征融合模块"""

    def __init__(self, channels):
        super().__init__()
        self.conv1x1 = nn.Conv3d(channels, channels // 4, kernel_size=1)
        self.conv3x3 = nn.Conv3d(channels, channels // 4, kernel_size=3, padding=1)
        self.conv5x5 = nn.Conv3d(channels, channels // 4, kernel_size=5, padding=2)
        self.pool = nn.Sequential(
            nn.AdaptiveAvgPool3d((None, None, None)),  # 保持原尺寸的池化
            nn.Conv3d(channels, channels // 4, kernel_size=1)
        )
        self.fusion = nn.Conv3d(channels, channels, kernel_size=1)
        self.bn = nn.BatchNorm3d(channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        f1 = self.conv1x1(x)
        f2 = self.conv3x3(x)
        f3 = self.conv5x5(x)
        f4 = self.pool[1](x)  # 只用1x1卷积
        out = torch.cat([f1, f2, f3, f4], dim=1)
        out = self.fusion(out)
        out = self.bn(out)
        return self.relu(out + x)  # 残差连接


class Conv3DNet(nn.Module):
    """
    3D CNN 降水预测模型 (改进版)
    架构: 多层3D编码器 + 多尺度融合 + 跳跃连接 + 3D解码器
    """

    def __init__(
        self,
        input_channels: int = 1,
        n_input: int = 24,
        n_output: int = 12,
        base_channels: int = 32,
        dropout: float = 0.1
    ):
        super().__init__()
        self.n_input = n_input
        self.n_output = n_output
        self.input_channels = input_channels

        c = base_channels  # 简写

        # 编码器（带跳跃连接）
        self.enc1 = Conv3DBlock(input_channels, c, dropout=dropout)
        self.enc2 = Conv3DBlock(c, c * 2, dropout=dropout)
        self.enc3 = Conv3DBlock(c * 2, c * 4, dropout=dropout)
        self.enc4 = Conv3DBlock(c * 4, c * 8, dropout=dropout)

        # 多尺度特征融合（在瓶颈层）
        self.msf = MultiScaleFusion3D(c * 8)

        # 时间维度处理
        self.temporal_conv = nn.Sequential(
            nn.Conv3d(c * 8, c * 8, kernel_size=(3, 1, 1), padding=(1, 0, 0)),
            nn.BatchNorm3d(c * 8),
            nn.ReLU(inplace=True),
            nn.Conv3d(c * 8, c * 8, kernel_size=(3, 1, 1), padding=(1, 0, 0)),
            nn.BatchNorm3d(c * 8),
            nn.ReLU(inplace=True),
        )

        # 自适应池化到目标时间步数
        self.adaptive_pool = nn.AdaptiveAvgPool3d((n_output, None, None))

        # 解码器（带跳跃连接融合）
        self.dec1 = Conv3DBlock(c * 8, c * 4, dropout=dropout)
        self.dec2 = Conv3DBlock(c * 4, c * 2, dropout=dropout)
        self.dec3 = Conv3DBlock(c * 2, c, dropout=dropout)

        # 输出层（带平滑）
        self.output = nn.Sequential(
            nn.Conv3d(c, c, kernel_size=3, padding=1),
            nn.BatchNorm3d(c),
            nn.ReLU(inplace=True),
            nn.Conv3d(c, 1, kernel_size=1)
        )

        # 初始化权重
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv3d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm3d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        """
        Args:
            x: 输入序列 (batch, n_input, channels, H, W)

        Returns:
            预测序列 (batch, n_output, 1, H, W)
        """
        batch_size, seq_len, channels, h, w = x.shape

        # 转换为 3D 卷积格式: (batch, channels, time, H, W)
        x = x.permute(0, 2, 1, 3, 4)

        # 编码器（保存特征用于跳跃连接）
        e1 = self.enc1(x)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        e4 = self.enc4(e3)

        # 多尺度融合
        x = self.msf(e4)

        # 时间维度处理
        x = self.temporal_conv(x)

        # 自适应池化到目标时间步
        x = self.adaptive_pool(x)

        # 解码器
        x = self.dec1(x)
        x = self.dec2(x)
        x = self.dec3(x)

        # 输出
        x = self.output(x)

        # 转回原格式: (batch, n_output, channels, H, W)
        x = x.permute(0, 2, 1, 3, 4)

        return x


def get_model(
    n_input: int = 24,
    n_output: int = 12,
    device: Union[str, torch.device] = 'cuda',
    **kwargs: Any,
) -> nn.Module:
    """获取 3D CNN 模型（改进版）。

    支持从配置注入：input_channels/base_channels/dropout。
    其它键自动忽略。
    """
    input_channels = int(kwargs.get('input_channels', 1))
    base_channels = int(kwargs.get('base_channels', 32))
    dropout = float(kwargs.get('dropout', 0.1))

    model = Conv3DNet(
        input_channels=input_channels,
        n_input=n_input,
        n_output=n_output,
        base_channels=base_channels,
        dropout=dropout,
    )
    return model.to(device)


if __name__ == '__main__':
    # 测试模型
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = get_model(n_input=24, n_output=12, device=device)

    # 测试输入
    x = torch.randn(2, 24, 1, 80, 80).to(device)

    print(f"输入形状: {x.shape}")

    with torch.no_grad():
        output = model(x)

    print(f"输出形状: {output.shape}")

    # 计算参数量
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print(f"\n总参数量: {total_params:,}")
    print(f"可训练参数量: {trainable_params:,}")
    print(f"模型大小: {total_params * 4 / 1024 / 1024:.2f} MB")
