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

        # 添加空间注意力（用于捕获重要空间区域）
        self.spatial_attention = nn.Sequential(
            nn.Conv2d(out_channels, out_channels // 4, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels // 4, 1, kernel_size=1),
            nn.Sigmoid()
        )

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

        # 空间注意力
        attn = self.spatial_attention(x)
        x = x * attn

        return x


class SpatialPyramidPooling(nn.Module):
    """空间金字塔池化 - 多尺度空间特征提取"""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.pool_sizes = [1, 2, 4, 8]
        self.conv = nn.Conv2d(in_channels * len(self.pool_sizes), out_channels, kernel_size=1)
        self.bn = nn.BatchNorm1d(out_channels)

    def forward(self, x):
        # x: (B, C, H, W)
        features = []
        for size in self.pool_sizes:
            pooled = nn.functional.adaptive_avg_pool2d(x, size)  # (B, C, size, size)
            pooled = pooled.view(x.size(0), -1, size * size).mean(dim=-1)  # (B, C)
            features.append(pooled)

        # 拼接多尺度特征
        out = torch.cat(features, dim=1)  # (B, C * 4)
        out = self.conv.weight.view(self.conv.out_channels, -1) @ out.unsqueeze(-1)
        out = out.squeeze(-1)  # (B, out_channels)
        out = self.bn(out)
        return out


class UNetLSTM(nn.Module):
    """
    U-Net + LSTM 降水预测模型 (改进版)
    架构: U-Net (空间编码) -> LSTM (时序) -> CNN (空间解码)

    改进:
    1. 保留空间特征用于解码（不完全依赖全局向量）
    2. 添加时间位置编码
    3. 使用双向LSTM增强上下文理解
    4. FiLM条件解码器结合全局和局部特征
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
        bottleneck_dim: int = 64,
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

        # 空间聚合
        pooling = str(pooling).lower()
        if pooling not in {'gap'}:
            raise ValueError(f"Unsupported pooling: {pooling}. Supported: 'gap'")
        self.pooling = pooling

        # bottleneck
        bottleneck_dim = int(bottleneck_dim)
        if bottleneck_dim <= 0:
            bottleneck_dim = self.feature_dim
        self.bottleneck_dim = bottleneck_dim

        # 时间位置编码
        self.time_embedding = nn.Embedding(100, bottleneck_dim)  # 最多100个时间步

        self.to_bottleneck = nn.Sequential(
            nn.Linear(self.feature_dim, self.bottleneck_dim),
            nn.LayerNorm(self.bottleneck_dim),
            nn.ReLU(inplace=True)
        )

        # 使用双向LSTM增强上下文
        self.lstm = nn.LSTM(
            input_size=self.bottleneck_dim,
            hidden_size=self.lstm_hidden,
            num_layers=lstm_layers,
            batch_first=True,
            dropout=(lstm_dropout if lstm_layers > 1 else 0.0),
            bidirectional=True,
        )

        # 预测LSTM（单向，用于自回归预测）
        self.pred_lstm = nn.LSTM(
            input_size=self.lstm_hidden * 2,
            hidden_size=self.lstm_hidden,
            num_layers=1,
            batch_first=True,
        )

        # LSTM 输出 -> feature_dim
        self.feature_proj = nn.Sequential(
            nn.Linear(self.lstm_hidden, self.feature_dim),
            nn.LayerNorm(self.feature_dim),
            nn.ReLU(inplace=True)
        )
        self.dropout = nn.Dropout(fc_dropout)

        # 空间模板投影
        self.spatial_template_proj = nn.Conv2d(self.feature_dim, self.feature_dim, kernel_size=1)

        # FiLM条件调制
        self.film_gamma = nn.Linear(self.feature_dim, self.feature_dim)
        self.film_beta = nn.Linear(self.feature_dim, self.feature_dim)

        # 空间解码器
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
        device = x.device

        # 1) 每个时间步：U-Net 编码得到特征图
        feat_maps = []
        vec_seq = []
        for t in range(seq_len):
            feat_map = self.spatial_encoder(x[:, t])
            feat_maps.append(feat_map)
            vec = self._pool_feature_map(feat_map)
            vec_seq.append(vec)

        vec_seq = torch.stack(vec_seq, dim=1)

        # 保存最后几帧的空间特征作为模板
        last_feat_maps = torch.stack(feat_maps[-3:], dim=1).mean(dim=1)
        spatial_template = self.spatial_template_proj(last_feat_maps)

        # 添加时间位置编码
        time_ids = torch.arange(seq_len, device=device).unsqueeze(0).expand(batch_size, -1)
        time_emb = self.time_embedding(time_ids)

        # 进入LSTM前bottleneck降维
        vec_seq = self.to_bottleneck(vec_seq)
        vec_seq = vec_seq + time_emb

        # 2) 双向LSTM编码历史序列
        lstm_out, _ = self.lstm(vec_seq)

        # 取最后一个状态作为初始上下文
        context = lstm_out[:, -1:, :]

        # 3) 自回归预测未来n_output步
        outputs = []
        pred_input = context
        h_t, c_t = None, None

        for t in range(self.n_output):
            if h_t is None:
                out, (h_t, c_t) = self.pred_lstm(pred_input)
            else:
                out, (h_t, c_t) = self.pred_lstm(pred_input, (h_t, c_t))

            pred_vec = self.feature_proj(out.squeeze(1))
            pred_vec = self.dropout(pred_vec)

            # FiLM条件调制
            gamma = self.film_gamma(pred_vec).unsqueeze(-1).unsqueeze(-1)
            beta = self.film_beta(pred_vec).unsqueeze(-1).unsqueeze(-1)

            conditioned_feat = spatial_template * (1 + gamma) + beta

            pred = self.spatial_decoder(conditioned_feat)
            outputs.append(pred)

            # 下一步输入
            pred_input = torch.cat([
                out,
                torch.zeros(batch_size, 1, self.lstm_hidden, device=device)
            ], dim=-1)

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
