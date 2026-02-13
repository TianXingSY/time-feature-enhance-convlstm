# -*- coding: utf-8 -*-
"""
Transformer 模型
使用自注意力机制处理时空序列数据
"""

import torch
import torch.nn as nn
import math
from typing import Any, Union


class PositionalEncoding(nn.Module):
    """位置编码（支持 batch_first=True 的输入）"""

    def __init__(self, d_model: int, max_len: int = 5000):
        super().__init__()

        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, 1, d_model)
        pe[:, 0, 0::2] = torch.sin(position * div_term)
        pe[:, 0, 1::2] = torch.cos(position * div_term)
        # 形状: (1, max_len, d_model)
        self.register_buffer('pe', pe.transpose(0, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (batch, seq_len, d_model)"""
        return x + self.pe[:, :x.size(1)]


class SpatialFeatureExtractor(nn.Module):
    """空间特征提取器 (轻量级CNN)"""
    
    def __init__(self, in_channels: int = 1, out_channels: int = 64, spatial_size: int = 8):
        super().__init__()
        self.spatial_size = spatial_size
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((spatial_size, spatial_size))  # 可配置的降维尺寸
        )
        
    def forward(self, x):
        # x: (batch, channels, H, W)
        return self.conv(x)  # (batch, out_channels, spatial_size, spatial_size)


class TemporalTransformer(nn.Module):
    """时序Transformer编码器（batch_first=True）"""

    def __init__(
        self,
        d_model: int = 512,
        nhead: int = 8,
        num_layers: int = 6,
        dim_feedforward: int = 2048,
        dropout: float = 0.1
    ):
        super().__init__()

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            activation='gelu'
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers)
        self.pos_encoding = PositionalEncoding(d_model)

    def forward(self, src: torch.Tensor) -> torch.Tensor:
        """src: (batch, seq_len, d_model)"""
        src = self.pos_encoding(src)
        return self.transformer_encoder(src)


class SpatialDecoder(nn.Module):
    """空间解码器"""
    
    def __init__(self, in_channels: int = 64, out_channels: int = 1, spatial_size: int = 8):
        super().__init__()
        self.spatial_size = spatial_size
        # out_channels 按需输出（本项目应为 1：降水）
        # 根据 spatial_size 动态计算上采样倍数
        # spatial_size -> 80: 需要的总上采样倍数
        total_upsample = 80 // spatial_size

        if total_upsample == 10:  # 8x8 -> 80x80
            self.deconv = nn.Sequential(
                nn.ConvTranspose2d(in_channels, 32, kernel_size=3, stride=2, padding=1, output_padding=1),
                nn.BatchNorm2d(32),
                nn.ReLU(inplace=True),
                nn.ConvTranspose2d(32, 16, kernel_size=3, stride=2, padding=1, output_padding=1),
                nn.BatchNorm2d(16),
                nn.ReLU(inplace=True),
                nn.Conv2d(16, out_channels, kernel_size=3, padding=1),
                nn.Upsample(size=(80, 80), mode='bilinear', align_corners=False)
            )
        elif total_upsample == 5:  # 16x16 -> 80x80
            self.deconv = nn.Sequential(
                nn.ConvTranspose2d(in_channels, 32, kernel_size=3, stride=2, padding=1, output_padding=1),
                nn.BatchNorm2d(32),
                nn.ReLU(inplace=True),
                nn.ConvTranspose2d(32, 16, kernel_size=3, stride=2, padding=1, output_padding=1),
                nn.BatchNorm2d(16),
                nn.ReLU(inplace=True),
                nn.Conv2d(16, out_channels, kernel_size=3, padding=1),
                nn.Upsample(size=(80, 80), mode='bilinear', align_corners=False)
            )
        elif total_upsample == 4:  # 20x20 -> 80x80
            self.deconv = nn.Sequential(
                nn.ConvTranspose2d(in_channels, 32, kernel_size=4, stride=2, padding=1),
                nn.BatchNorm2d(32),
                nn.ReLU(inplace=True),
                nn.ConvTranspose2d(32, 16, kernel_size=4, stride=2, padding=1),
                nn.BatchNorm2d(16),
                nn.ReLU(inplace=True),
                nn.Conv2d(16, out_channels, kernel_size=3, padding=1),
                nn.Upsample(size=(80, 80), mode='bilinear', align_corners=False)
            )
        else:
            # 通用方案：使用插值上采样
            self.deconv = nn.Sequential(
                nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
                nn.BatchNorm2d(32),
                nn.ReLU(inplace=True),
                nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
                nn.Conv2d(32, 16, kernel_size=3, padding=1),
                nn.BatchNorm2d(16),
                nn.ReLU(inplace=True),
                nn.Upsample(size=(80, 80), mode='bilinear', align_corners=False),
                nn.Conv2d(16, out_channels, kernel_size=3, padding=1),
            )

    def forward(self, x):
        # x: (batch, channels, spatial_size, spatial_size)
        return self.deconv(x)  # (batch, out_channels, 80, 80)


class PrecipitationTransformer(nn.Module):
    """
    Transformer 降水预测模型
    架构: 空间编码 → 时序建模(Transformer) → 空间解码
    """
    
    def __init__(
        self,
        input_channels: int = 1,
        n_input: int = 24,
        n_output: int = 12,
        spatial_features: int = 64,
        spatial_size: int = 8,  # 新增：空间特征尺寸 (8, 16, 20等)
        d_model: int = 512,
        nhead: int = 8,
        num_layers: int = 6,
        dim_feedforward: int = 2048,
        dropout: float = 0.1
    ):
        super().__init__()
        self.n_input = n_input
        self.n_output = n_output
        self.d_model = d_model
        self.spatial_features = spatial_features
        self.spatial_size = spatial_size

        # 空间特征提取器
        self.spatial_encoder = SpatialFeatureExtractor(input_channels, spatial_features, spatial_size)

        # 特征投影到Transformer维度
        self.feature_proj = nn.Linear(spatial_features * spatial_size * spatial_size, d_model)

        # 时序Transformer
        self.temporal_encoder = TemporalTransformer(
            d_model=d_model,
            nhead=nhead,
            num_layers=num_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout
        )
        
        # 输出投影
        self.output_proj = nn.Linear(d_model, spatial_features * spatial_size * spatial_size)

        # 空间解码器：始终只预测降水 1 通道
        self.spatial_decoder = SpatialDecoder(spatial_features, 1, spatial_size)

        # 初始化权重
        self._init_weights()
        
    def _init_weights(self):
        """初始化权重"""
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
                
    def forward(self, x):
        """
        Args:
            x: 输入序列 (batch, n_input, C_in, H, W)

        Returns:
            预测序列 (batch, n_output, 1, H, W)
        """
        batch_size, seq_len, channels, h, w = x.shape

        # 1) 空间编码得到 token 序列: (batch, seq_len, d_model)
        tokens = []
        for t in range(seq_len):
            feat = self.spatial_encoder(x[:, t])
            feat = feat.view(batch_size, -1)
            token = self.feature_proj(feat)
            tokens.append(token)
        context = torch.stack(tokens, dim=1)

        # 2) 自回归预测 token：每步把预测 token 拼回上下文
        outputs = []
        cur_context = context
        for _ in range(self.n_output):
            enc = self.temporal_encoder(cur_context)  # (batch, seq_len, d_model)
            next_token = enc[:, -1, :]  # (batch, d_model)

            spatial_feat = self.output_proj(next_token)
            spatial_feat = spatial_feat.view(batch_size, self.spatial_features, self.spatial_size, self.spatial_size)
            frame = self.spatial_decoder(spatial_feat)
            outputs.append(frame)

            # 更新上下文：滑动窗口保持长度为 seq_len
            cur_context = torch.cat([cur_context, next_token.unsqueeze(1)], dim=1)[:, -seq_len:, :]

        return torch.stack(outputs, dim=1)


def get_model(
    n_input: int = 24,
    n_output: int = 12,
    device: Union[str, torch.device] = 'cuda',
    **kwargs: Any,
) -> nn.Module:
    """获取 Transformer 模型。

    支持从配置注入：d_model/nhead/num_layers/dim_feedforward/dropout/spatial_features/spatial_size/input_channels。
    多余参数会被忽略（避免配置项变动导致崩溃）。
    """
    allowed_keys = {
        'input_channels',
        'spatial_features',
        'spatial_size',  # 新增：空间特征尺寸
        'd_model',
        'nhead',
        'num_layers',
        'dim_feedforward',
        'dropout',
    }
    model_kwargs = {k: v for k, v in kwargs.items() if k in allowed_keys}

    model = PrecipitationTransformer(
        n_input=n_input,
        n_output=n_output,
        **model_kwargs,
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