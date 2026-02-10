# -*- coding: utf-8 -*-
"""
U-Net + LSTM 模型
U-Net 负责空间特征提取，LSTM 负责时序建模
"""

import torch
import torch.nn as nn
from typing import Any, Union


class DoubleConv(nn.Module):
    """U-Net 的双卷积块（增强版，加入Dropout）"""

    def __init__(self, in_channels, out_channels, dropout_rate=0.1):
        super().__init__()
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Dropout2d(dropout_rate),  # 加入空间dropout
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.double_conv(x)


class Down(nn.Module):
    """下采样块"""

    def __init__(self, in_channels, out_channels, dropout_rate=0.1):
        super().__init__()
        self.maxpool_conv = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_channels, out_channels, dropout_rate)
        )

    def forward(self, x):
        return self.maxpool_conv(x)


class Up(nn.Module):
    """上采样块（显式处理 skip/up 通道数，避免拼接后通道不匹配）"""

    def __init__(self, up_in_channels: int, skip_channels: int, out_channels: int, dropout_rate=0.1):
        super().__init__()
        self.up = nn.ConvTranspose2d(up_in_channels, up_in_channels // 2, 2, stride=2)
        self.conv = DoubleConv((up_in_channels // 2) + skip_channels, out_channels, dropout_rate)

    def forward(self, x1, x2):
        x1 = self.up(x1)
        # 保险：若输入尺寸非2^n，做一次对齐（本项目80x80通常不需要）
        if x1.shape[-2:] != x2.shape[-2:]:
            x1 = torch.nn.functional.interpolate(x1, size=x2.shape[-2:], mode='bilinear', align_corners=False)
        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)


class UNet(nn.Module):
    """U-Net 编码器-解码器（增强版 - 4层深度，更大容量）"""

    def __init__(self, in_channels=1, out_channels=128, dropout_rate=0.1):
        super().__init__()
        # 编码器
        self.inc = DoubleConv(in_channels, 64, dropout_rate)
        self.down1 = Down(64, 128, dropout_rate)
        self.down2 = Down(128, 256, dropout_rate)
        self.down3 = Down(256, 512, dropout_rate)
        self.down4 = Down(512, 512, dropout_rate)

        # 解码器（注意：Up 的入参是 (up_in, skip, out)）
        self.up1 = Up(512, 512, 512, dropout_rate)
        self.up2 = Up(512, 256, 256, dropout_rate)
        self.up3 = Up(256, 128, 128, dropout_rate)
        self.up4 = Up(128, 64, 64, dropout_rate)
        self.outc = nn.Conv2d(64, out_channels, 1)

    def forward(self, x):
        x1 = self.inc(x)       # 64, H, W
        x2 = self.down1(x1)    # 128, H/2, W/2
        x3 = self.down2(x2)    # 256, H/4, W/4
        x4 = self.down3(x3)    # 512, H/8, W/8
        x5 = self.down4(x4)    # 512, H/16, W/16

        x = self.up1(x5, x4)   # 512, H/8, W/8
        x = self.up2(x, x3)    # 256, H/4, W/4
        x = self.up3(x, x2)    # 128, H/2, W/2
        x = self.up4(x, x1)    # 64, H, W
        x = self.outc(x)       # out_channels, H, W
        return x


class UNetLSTM(nn.Module):
    """
    U-Net + LSTM 降水预测模型
    架构: U-Net (空间编码) -> LSTM (时序) -> CNN (空间解码)

    重要：原实现对每个像素位置做 LSTM（batch*H*W, seq_len, feature_dim），会导致瞬时显存爆炸。
    这里改为对每帧做全局聚合得到向量序列，再用 LSTM 建模，最后把向量映射回空间特征图。

    这样做会牺牲“像素级独立时序”的表达能力，但能把峰值显存从 O(B*H*W) 降到 O(B)。
    """

    def __init__(
        self,
        input_channels: int = 1,
        feature_dim: int = 128,
        lstm_hidden: int = 256,
        n_output: int = 12,
        lstm_layers: int = 2,
        lstm_dropout: float = 0.2,
        fc_dropout: float = 0.2,
        unet_dropout: float = 0.1,
        decoder_channels: tuple[int, int] = (64, 32),
        decoder_dropout2d: float = 0.1,
        # 新增：进入 LSTM 前的降维（越小越省显存/算力）
        bottleneck_dim: int = 64,
        # 新增：空间聚合方式（当前实现为全局平均池化）
        pooling: str = 'gap',
    ):
        super().__init__()
        self.n_output = int(n_output)
        self.feature_dim = int(feature_dim)
        self.lstm_hidden = int(lstm_hidden)
        self.input_channels = int(input_channels)

        lstm_layers = max(1, int(lstm_layers))
        lstm_dropout = float(lstm_dropout)
        fc_dropout = float(fc_dropout)
        unet_dropout = float(unet_dropout)
        decoder_dropout2d = float(decoder_dropout2d)

        # 空间编码器 (U-Net)
        self.spatial_encoder = UNet(self.input_channels, self.feature_dim, dropout_rate=unet_dropout)

        # 将空间特征图 -> 向量（全局池化）
        pooling = str(pooling).lower()
        if pooling not in {'gap'}:
            raise ValueError(f"Unsupported pooling: {pooling}. Supported: 'gap'")
        self.pooling = pooling

        # bottleneck：feature_dim -> bottleneck_dim（降低 LSTM 的 input_size）
        bottleneck_dim = int(bottleneck_dim)
        if bottleneck_dim <= 0:
            bottleneck_dim = self.feature_dim
        self.bottleneck_dim = bottleneck_dim
        self.to_bottleneck = nn.Linear(self.feature_dim, self.bottleneck_dim)

        # 时序建模 (LSTM)
        self.lstm = nn.LSTM(
            input_size=self.bottleneck_dim,
            hidden_size=self.lstm_hidden,
            num_layers=lstm_layers,
            batch_first=True,
            dropout=(lstm_dropout if lstm_layers > 1 else 0.0),
        )

        # LSTM 输出 -> feature_dim
        self.feature_proj = nn.Linear(self.lstm_hidden, self.feature_dim)
        self.dropout = nn.Dropout(fc_dropout)

        # 向量 -> 空间特征图（broadcast 到 H,W）
        # 注意：这里是“全局条件”式解码，不再是像素级独立时序。
        self.vector_to_map = nn.Sequential(
            nn.Linear(self.feature_dim, self.feature_dim),
            nn.ReLU(inplace=True),
        )

        # 空间解码器（输出降水 1 通道）
        c1, c2 = int(decoder_channels[0]), int(decoder_channels[1])
        self.spatial_decoder = nn.Sequential(
            nn.Conv2d(self.feature_dim, c1, 3, padding=1),
            nn.BatchNorm2d(c1),
            nn.ReLU(inplace=True),
            nn.Dropout2d(decoder_dropout2d),
            nn.Conv2d(c1, c2, 3, padding=1),
            nn.BatchNorm2d(c2),
            nn.ReLU(inplace=True),
            nn.Dropout2d(decoder_dropout2d),
            nn.Conv2d(c2, 1, 1),
        )

    def _pool_feature_map(self, feat_map: torch.Tensor) -> torch.Tensor:
        """(B, C, H, W) -> (B, C)"""
        if self.pooling == 'gap':
            return feat_map.mean(dim=(-2, -1))
        raise RuntimeError(f"Unexpected pooling: {self.pooling}")

    def forward(self, x):
        """
        Args:
            x: 输入序列 (batch, n_input, channels, H, W)

        Returns:
            预测序列 (batch, n_output, 1, H, W)
        """
        batch_size, seq_len, channels, h, w = x.shape

        # 1) 每个时间步：U-Net 编码得到特征图，再做全局池化成向量
        vec_seq = []
        for t in range(seq_len):
            feat_map = self.spatial_encoder(x[:, t])  # (B, feature_dim, H, W)
            vec = self._pool_feature_map(feat_map)   # (B, feature_dim)
            vec_seq.append(vec)

        vec_seq = torch.stack(vec_seq, dim=1)  # (B, seq_len, feature_dim)

        # 进入 LSTM 前 bottleneck 降维
        vec_seq = self.to_bottleneck(vec_seq)  # (B, seq_len, bottleneck_dim)

        # 2) LSTM 编码历史序列
        _, (h_n, c_n) = self.lstm(vec_seq)

        # 3) 自回归预测未来 n_output 步（在“向量空间”里滚动）
        outputs = []
        h_t, c_t = h_n, c_n

        last_vec = vec_seq[:, -1:, :]  # (B, 1, bottleneck_dim)
        for _ in range(self.n_output):
            out, (h_t, c_t) = self.lstm(last_vec, (h_t, c_t))  # out: (B, 1, hidden)
            pred_vec = self.feature_proj(out.squeeze(1))       # (B, feature_dim)
            pred_vec = self.dropout(pred_vec)

            # 向量 -> 特征图：broadcast 到空间
            pred_vec = self.vector_to_map(pred_vec)            # (B, feature_dim)
            pred_feat_map = pred_vec[:, :, None, None].expand(batch_size, self.feature_dim, h, w)

            pred = self.spatial_decoder(pred_feat_map)          # (B, 1, H, W)
            outputs.append(pred)

            # 下一步输入
            last_vec = self.to_bottleneck(pred_vec).unsqueeze(1)  # (B, 1, bottleneck_dim)

        return torch.stack(outputs, dim=1)


def get_model(
    n_output: int = 12,
    device: Union[str, torch.device] = 'cuda',
    **kwargs: Any,
) -> nn.Module:
    """获取 U-Net + LSTM 模型。"""
    input_channels = int(kwargs.get('input_channels', 1))
    feature_dim = int(kwargs.get('feature_dim', 128))
    lstm_hidden = int(kwargs.get('lstm_hidden', 256))

    raw_decoder_channels = kwargs.get('decoder_channels', (64, 32))
    try:
        dc0, dc1 = raw_decoder_channels  # type: ignore[misc]
    except Exception:
        dc0, dc1 = 64, 32
    decoder_channels = (int(dc0), int(dc1))

    model = UNetLSTM(
        input_channels=input_channels,
        feature_dim=feature_dim,
        lstm_hidden=lstm_hidden,
        n_output=int(n_output),
        lstm_layers=int(kwargs.get('lstm_layers', 2)),
        lstm_dropout=float(kwargs.get('lstm_dropout', 0.2)),
        fc_dropout=float(kwargs.get('fc_dropout', 0.2)),
        unet_dropout=float(kwargs.get('unet_dropout', 0.1)),
        decoder_channels=decoder_channels,
        decoder_dropout2d=float(kwargs.get('decoder_dropout2d', 0.1)),
        bottleneck_dim=int(kwargs.get('bottleneck_dim', 64)),
        pooling=str(kwargs.get('pooling', 'gap')),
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
