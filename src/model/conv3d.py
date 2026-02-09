# -*- coding: utf-8 -*-
"""
3D CNN 模型
将时间维度作为第三个空间维度进行 3D 卷积
"""

import torch
import torch.nn as nn
from typing import Any, Union


class Conv3DBlock(nn.Module):
    """3D 卷积块"""

    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super().__init__()
        self.conv = nn.Conv3d(
            in_channels, out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding
        )
        self.bn = nn.BatchNorm3d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.bn(self.conv(x)))


class Conv3DNet(nn.Module):
    """
    3D CNN 降水预测模型
    架构: 3D Encoder -> 3D Decoder
    """

    def __init__(
        self,
        input_channels: int = 1,
        n_input: int = 24,
        n_output: int = 12,
        base_channels: int = 32
    ):
        super().__init__()
        self.n_input = n_input
        self.n_output = n_output
        self.input_channels = input_channels

        # 编码器使用输入通道数（允许包含时间特征）
        self.encoder = nn.Sequential(
            Conv3DBlock(input_channels, base_channels, kernel_size=3, padding=1),
            Conv3DBlock(base_channels, base_channels * 2, kernel_size=3, padding=1),
            Conv3DBlock(base_channels * 2, base_channels * 4, kernel_size=3, padding=1),
        )

        # 时间压缩层（从 n_input 压缩到 n_output）
        self.temporal_compress = nn.Sequential(
            nn.Conv3d(
                base_channels * 4, base_channels * 4,
                kernel_size=(3, 1, 1),
                padding=(1, 0, 0)
            ),
            nn.BatchNorm3d(base_channels * 4),
            nn.ReLU(inplace=True)
        )

        # 自适应池化到目标时间步数
        self.adaptive_pool = nn.AdaptiveAvgPool3d((n_output, None, None))

        # 解码器只输出降水 1 通道
        self.decoder = nn.Sequential(
            Conv3DBlock(base_channels * 4, base_channels * 2, kernel_size=3, padding=1),
            Conv3DBlock(base_channels * 2, base_channels, kernel_size=3, padding=1),
            nn.Conv3d(base_channels, 1, kernel_size=1)
        )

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

        # 编码
        x = self.encoder(x)

        # 时间压缩
        x = self.temporal_compress(x)

        # 自适应池化到目标时间步
        x = self.adaptive_pool(x)

        # 解码
        x = self.decoder(x)

        # 转回原格式: (batch, n_output, channels, H, W)
        x = x.permute(0, 2, 1, 3, 4)

        return x


def get_model(
    n_input: int = 24,
    n_output: int = 12,
    device: Union[str, torch.device] = 'cuda',
    **kwargs: Any,
) -> nn.Module:
    """获取 3D CNN 模型。

    支持从配置注入：input_channels/base_channels。
    其它键（如 depth/kernel_size/dropout）当前网络结构未实现，自动忽略。
    """
    input_channels = int(kwargs.get('input_channels', 1))
    base_channels = int(kwargs.get('base_channels', 32))

    model = Conv3DNet(
        input_channels=input_channels,
        n_input=n_input,
        n_output=n_output,
        base_channels=base_channels,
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
