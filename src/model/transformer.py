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
    """空间特征提取器 (增强版CNN - 添加残差连接和更深的结构)"""

    def __init__(self, in_channels: int = 1, out_channels: int = 64, spatial_size: int = 8):
        super().__init__()
        self.spatial_size = spatial_size

        # 第一阶段
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.GELU(),
        )
        self.pool1 = nn.MaxPool2d(2)

        # 第二阶段
        self.conv2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.GELU(),
        )
        self.residual2 = nn.Conv2d(32, 64, kernel_size=1)
        self.pool2 = nn.MaxPool2d(2)

        # 第三阶段
        self.conv3 = nn.Sequential(
            nn.Conv2d(64, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
        )
        self.residual3 = nn.Conv2d(64, out_channels, kernel_size=1) if 64 != out_channels else nn.Identity()

        # 空间注意力
        self.spatial_attention = nn.Sequential(
            nn.Conv2d(out_channels, 1, kernel_size=1),
            nn.Sigmoid()
        )

        # 最终池化
        self.final_pool = nn.AdaptiveAvgPool2d((spatial_size, spatial_size))

    def forward(self, x):
        # x: (batch, channels, H, W)
        # 第一阶段
        x = self.conv1(x)
        x = self.pool1(x)

        # 第二阶段（带残差）
        identity = self.residual2(x)
        x = self.conv2(x) + identity
        x = self.pool2(x)

        # 第三阶段（带残差）
        identity = self.residual3(x)
        x = self.conv3(x) + identity

        # 空间注意力
        attn = self.spatial_attention(x)
        x = x * attn

        # 最终池化
        return self.final_pool(x)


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
    """空间解码器（改进版 - 添加残差连接和多尺度特征）"""

    def __init__(self, in_channels: int = 64, out_channels: int = 1, spatial_size: int = 8):
        super().__init__()
        self.spatial_size = spatial_size

        # 通用渐进式上采样方案
        self.deconv = nn.Sequential(
            # 第一次上采样 2x
            nn.Conv2d(in_channels, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),

            # 第二次上采样 2x
            nn.Conv2d(64, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),

            # 细化
            nn.Conv2d(32, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.GELU(),

            # 最终上采样到目标尺寸
            nn.Upsample(size=(80, 80), mode='bilinear', align_corners=False),
            nn.Conv2d(16, out_channels, kernel_size=3, padding=1),
        )

        # 全局上下文分支（辅助预测）
        self.global_context = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(in_channels, 64),
            nn.GELU(),
            nn.Linear(64, 80 * 80),
        )

        # 融合权重
        self.fusion_weight = nn.Parameter(torch.tensor(0.1))

    def forward(self, x):
        # x: (batch, channels, spatial_size, spatial_size)
        batch_size = x.size(0)

        # 主分支
        main_out = self.deconv(x)  # (batch, out_channels, 80, 80)

        # 全局上下文分支
        global_out = self.global_context(x)  # (batch, 80*80)
        global_out = global_out.view(batch_size, 1, 80, 80)

        # 融合
        out = main_out + self.fusion_weight * global_out

        return out


class PrecipitationTransformer(nn.Module):
    """
    Transformer 降水预测模型 (改进版)
    架构: 增强空间编码 → 时序建模(Transformer) → 增强空间解码
    改进:
    - 更深的空间特征提取
    - 添加learnable query用于预测
    - 使用encoder-decoder结构
    """
    
    def __init__(
        self,
        input_channels: int = 1,
        n_input: int = 24,
        n_output: int = 12,
        spatial_features: int = 64,
        spatial_size: int = 8,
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
        self.feature_proj = nn.Sequential(
            nn.Linear(spatial_features * spatial_size * spatial_size, d_model),
            nn.LayerNorm(d_model),
            nn.Dropout(dropout)
        )

        # 时序Transformer编码器
        self.temporal_encoder = TemporalTransformer(
            d_model=d_model,
            nhead=nhead,
            num_layers=num_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout
        )
        
        # Learnable queries for prediction (替代纯自回归)
        self.pred_queries = nn.Parameter(torch.randn(1, n_output, d_model) * 0.02)

        # 交叉注意力解码器
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            activation='gelu'
        )
        self.transformer_decoder = nn.TransformerDecoder(decoder_layer, num_layers=max(2, num_layers // 2))

        # 输出投影
        self.output_proj = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, spatial_features * spatial_size * spatial_size)
        )

        # 空间解码器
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

        # 1) 空间编码得到 token 序列
        tokens = []
        for t in range(seq_len):
            feat = self.spatial_encoder(x[:, t])
            feat = feat.view(batch_size, -1)
            token = self.feature_proj(feat)
            tokens.append(token)
        memory = torch.stack(tokens, dim=1)  # (batch, seq_len, d_model)

        # 2) Transformer编码器处理历史序列
        memory = self.temporal_encoder(memory)  # (batch, seq_len, d_model)

        # 3) 使用learnable queries + decoder预测未来
        queries = self.pred_queries.expand(batch_size, -1, -1)  # (batch, n_output, d_model)

        # 创建causal mask用于decoder (防止看到未来)
        tgt_mask = nn.Transformer.generate_square_subsequent_mask(self.n_output).to(x.device)

        # 解码
        dec_out = self.transformer_decoder(queries, memory, tgt_mask=tgt_mask)  # (batch, n_output, d_model)

        # 4) 投影回空间特征并解码
        outputs = []
        for t in range(self.n_output):
            spatial_feat = self.output_proj(dec_out[:, t])
            spatial_feat = spatial_feat.view(batch_size, self.spatial_features, self.spatial_size, self.spatial_size)
            frame = self.spatial_decoder(spatial_feat)
            outputs.append(frame)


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