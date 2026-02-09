# -*- coding: utf-8 -*-
"""
U-Net + LSTM 模型
U-Net 负责空间特征提取，LSTM 负责时序建模
"""

import torch
import torch.nn as nn
from typing import Any, Union


class DoubleConv(nn.Module):
    """U-Net 的双卷积块"""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.double_conv(x)


class Down(nn.Module):
    """下采样块"""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.maxpool_conv = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_channels, out_channels)
        )

    def forward(self, x):
        return self.maxpool_conv(x)


class Up(nn.Module):
    """上采样块"""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_channels, in_channels // 2, 2, stride=2)
        self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, x1, x2):
        x1 = self.up(x1)
        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)


class UNet(nn.Module):
    """U-Net 编码器-解码器（轻量版）"""

    def __init__(self, in_channels=1, out_channels=32):  # 减小特征维度
        super().__init__()
        self.inc = DoubleConv(in_channels, 16)  # 32 -> 16
        self.down1 = Down(16, 32)  # 64 -> 32
        self.down2 = Down(32, 64)  # 128 -> 64
        self.up1 = Up(64, 32)  # 128 -> 64
        self.up2 = Up(32, 16)  # 64 -> 32
        self.outc = nn.Conv2d(16, out_channels, 1)  # 32 -> 16

    def forward(self, x):
        x1 = self.inc(x)     # 32, H, W
        x2 = self.down1(x1)  # 64, H/2, W/2
        x3 = self.down2(x2)  # 128, H/4, W/4
        x = self.up1(x3, x2) # 64, H/2, W/2
        x = self.up2(x, x1)  # 32, H, W
        x = self.outc(x)     # out_channels, H, W
        return x


class UNetLSTM(nn.Module):
    """
    U-Net + LSTM 降水预测模型
    架构: U-Net (空间编码) -> LSTM (时序) -> U-Net (空间解码)
    """

    def __init__(
        self,
        input_channels: int = 1,
        feature_dim: int = 32,  # 64 -> 32
        lstm_hidden: int = 64,  # 128 -> 64
        n_output: int = 12
    ):
        super().__init__()
        self.n_output = n_output
        self.feature_dim = feature_dim
        self.lstm_hidden = lstm_hidden
        self.input_channels = input_channels

        # 空间编码器 (U-Net)
        self.spatial_encoder = UNet(input_channels, feature_dim)

        # 时序建模 (LSTM)
        # 将 (H, W) 展平后输入 LSTM
        self.lstm = nn.LSTM(
            input_size=feature_dim,
            hidden_size=lstm_hidden,
            num_layers=2,
            batch_first=True,
            dropout=0.3  # 增加 dropout 0.2 -> 0.3
        )

        # 特征映射回空间维度
        self.feature_proj = nn.Linear(lstm_hidden, feature_dim)
        self.dropout = nn.Dropout(0.3)  # 添加 dropout 层

        # 空间解码器（只输出降水 1 通道）
        self.spatial_decoder = nn.Sequential(
            nn.Conv2d(feature_dim, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Dropout2d(0.2),  # 添加空间 dropout
            nn.Conv2d(32, 16, 3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.Dropout2d(0.2),  # 添加空间 dropout
            nn.Conv2d(16, 1, 1)
        )

    def forward(self, x):
        """
        Args:
            x: 输入序列 (batch, n_input, channels, H, W)

        Returns:
            预测序列 (batch, n_output, 1, H, W)
        """
        batch_size, seq_len, channels, h, w = x.shape
        device = x.device

        # 1. 空间编码: 对每个时间步提取空间特征
        spatial_features = []
        for t in range(seq_len):
            feat = self.spatial_encoder(x[:, t])  # (batch, feature_dim, H, W)
            spatial_features.append(feat)

        spatial_features = torch.stack(spatial_features, dim=1)  # (batch, seq_len, feature_dim, H, W)

        # 2. 时序建模: 在每个空间位置上应用 LSTM
        # 重塑为 (batch * H * W, seq_len, feature_dim)
        spatial_features = spatial_features.permute(0, 3, 4, 1, 2)  # (batch, H, W, seq_len, feature_dim)
        spatial_features = spatial_features.reshape(-1, seq_len, self.feature_dim)  # (batch*H*W, seq_len, feature_dim)

        # LSTM 处理
        lstm_out, (h_n, c_n) = self.lstm(spatial_features)

        # 3. 预测未来序列
        outputs = []
        h_t, c_t = h_n, c_n

        # 使用最后一个时间步作为初始输入
        last_feat = spatial_features[:, -1:, :]  # (batch*H*W, 1, feature_dim)

        for _ in range(self.n_output):
            # LSTM 预测下一步
            out, (h_t, c_t) = self.lstm(last_feat, (h_t, c_t))

            # 映射回特征空间
            pred_feat = self.feature_proj(out.squeeze(1))  # (batch*H*W, feature_dim)
            pred_feat = self.dropout(pred_feat)  # 应用 dropout

            # 重塑回空间维度
            pred_feat = pred_feat.reshape(batch_size, h, w, self.feature_dim)
            pred_feat = pred_feat.permute(0, 3, 1, 2)  # (batch, feature_dim, H, W)

            # 空间解码
            pred = self.spatial_decoder(pred_feat)  # (batch, 1, H, W)
            outputs.append(pred)

            # 更新输入（使用预测的特征）
            last_feat = pred_feat.permute(0, 2, 3, 1).reshape(-1, 1, self.feature_dim)

        outputs = torch.stack(outputs, dim=1)  # (batch, n_output, 1, H, W)
        return outputs


def get_model(
    n_output: int = 12,
    device: Union[str, torch.device] = 'cuda',
    **kwargs: Any,
) -> nn.Module:
    """获取 U-Net + LSTM 模型（轻量版）。

    支持从配置注入：input_channels/feature_dim/lstm_hidden。
    其它键（如 lstm_layers/dropout）当前类里部分是固定值（num_layers=2），会被忽略以保持兼容。
    """
    input_channels = int(kwargs.get('input_channels', 1))
    feature_dim = int(kwargs.get('feature_dim', 32))
    lstm_hidden = int(kwargs.get('lstm_hidden', 64))

    model = UNetLSTM(
        input_channels=input_channels,
        feature_dim=feature_dim,
        lstm_hidden=lstm_hidden,
        n_output=n_output,
    )
    return model.to(device)


if __name__ == '__main__':
    # 测试模型
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = get_model(n_output=12, device=device)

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
