# -*- coding: utf-8 -*-
"""
DeepRain 模型实现
基于 Kim et al. 2017 "DeepRain: ConvLSTM Network for Precipitation Prediction using Multichannel Radar Data"

主要特点:
1. 多通道输入（降水 + 时间特征）
2. Encoder-ConvLSTM-Decoder 架构
3. 残差连接和批量归一化
4. 自回归预测机制
"""

import torch
import torch.nn as nn
from typing import List, Tuple, Optional


class ConvLSTMCell(nn.Module):
    """ConvLSTM 单元 - 论文标准实现"""

    def __init__(self, input_dim: int, hidden_dim: int, kernel_size: int = 3):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.kernel_size = kernel_size
        self.padding = kernel_size // 2

        # 四个门的卷积: input, forget, output, cell
        self.conv = nn.Conv2d(
            in_channels=input_dim + hidden_dim,
            out_channels=4 * hidden_dim,
            kernel_size=kernel_size,
            padding=self.padding,
            bias=True
        )

    def forward(self, x: torch.Tensor, h_prev: torch.Tensor, c_prev: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: 输入特征 (batch, input_dim, H, W)
            h_prev: 前一时刻隐藏状态 (batch, hidden_dim, H, W)
            c_prev: 前一时刻细胞状态 (batch, hidden_dim, H, W)

        Returns:
            h_next: 当前时刻隐藏状态
            c_next: 当前时刻细胞状态
        """
        # 拼接输入和隐藏状态
        combined = torch.cat([x, h_prev], dim=1)

        # 计算四个门
        gates = self.conv(combined)
        i, f, o, g = torch.chunk(gates, 4, dim=1)

        # 门激活
        i = torch.sigmoid(i)  # 输入门
        f = torch.sigmoid(f)  # 遗忘门
        o = torch.sigmoid(o)  # 输出门
        g = torch.tanh(g)     # 候选记忆

        # 状态更新
        c_next = f * c_prev + i * g
        h_next = o * torch.tanh(c_next)

        return h_next, c_next


class ConvLSTM(nn.Module):
    """多层 ConvLSTM 网络"""

    def __init__(self, input_dim: int, hidden_dims: List[int], kernel_size: int = 3):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dims = hidden_dims
        self.num_layers = len(hidden_dims)

        # 创建 ConvLSTM 层
        layers = []
        current_input_dim = input_dim
        for hidden_dim in hidden_dims:
            layers.append(ConvLSTMCell(current_input_dim, hidden_dim, kernel_size))
            current_input_dim = hidden_dim

        self.layers = nn.ModuleList(layers)

    def forward(self, x_seq: torch.Tensor, hidden_states: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None):
        """
        Args:
            x_seq: 输入序列 (batch, seq_len, input_dim, H, W)
            hidden_states: 初始隐藏状态列表 [(h, c), ...]

        Returns:
            output_seq: 输出序列 (batch, seq_len, hidden_dims[-1], H, W)
            hidden_states: 最终隐藏状态
        """
        batch_size, seq_len, _, H, W = x_seq.shape
        device = x_seq.device

        # 初始化隐藏状态
        if hidden_states is None:
            hidden_states = []
            for hidden_dim in self.hidden_dims:
                h = torch.zeros(batch_size, hidden_dim, H, W, device=device)
                c = torch.zeros(batch_size, hidden_dim, H, W, device=device)
                hidden_states.append((h, c))

        # 序列处理
        output_seq = []
        for t in range(seq_len):
            x_t = x_seq[:, t]  # (batch, input_dim, H, W)

            # 逐层处理
            for layer_idx, layer in enumerate(self.layers):
                h_prev, c_prev = hidden_states[layer_idx]
                h_next, c_next = layer(x_t, h_prev, c_prev)
                hidden_states[layer_idx] = (h_next, c_next)
                x_t = h_next  # 下一层的输入

            output_seq.append(h_next)

        output_seq = torch.stack(output_seq, dim=1)  # (batch, seq_len, hidden_dim, H, W)
        return output_seq, hidden_states


class DeepRainEncoder(nn.Module):
    """DeepRain 编码器 - 提取空间特征"""

    def __init__(self, input_channels: int = 7, base_channels: int = 32):
        super().__init__()
        self.input_channels = input_channels
        self.base_channels = base_channels

        # 编码器网络 (类似论文 Figure 2)
        self.encoder = nn.Sequential(
            # 第一层
            nn.Conv2d(input_channels, base_channels, 3, padding=1),
            nn.BatchNorm2d(base_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 80x80 -> 40x40

            # 第二层
            nn.Conv2d(base_channels, base_channels * 2, 3, padding=1),
            nn.BatchNorm2d(base_channels * 2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 40x40 -> 20x20

            # 第三层
            nn.Conv2d(base_channels * 2, base_channels * 4, 3, padding=1),
            nn.BatchNorm2d(base_channels * 4),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 20x20 -> 10x10
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: 输入 (batch, channels, H, W)
        Returns:
            encoded: 编码特征 (batch, base_channels*4, H/8, W/8)
        """
        return self.encoder(x)


class DeepRainDecoder(nn.Module):
    """DeepRain 解码器 - 重建降水场"""

    def __init__(self, latent_channels: int = 128, output_channels: int = 1, base_channels: int = 32):
        super().__init__()
        self.latent_channels = latent_channels
        self.output_channels = output_channels
        self.base_channels = base_channels

        # 解码器网络
        self.decoder = nn.Sequential(
            # 上采样层 1
            nn.ConvTranspose2d(latent_channels, base_channels * 4, 4, stride=2, padding=1),  # 10x10 -> 20x20
            nn.BatchNorm2d(base_channels * 4),
            nn.ReLU(inplace=True),

            # 上采样层 2
            nn.ConvTranspose2d(base_channels * 4, base_channels * 2, 4, stride=2, padding=1),  # 20x20 -> 40x40
            nn.BatchNorm2d(base_channels * 2),
            nn.ReLU(inplace=True),

            # 上采样层 3
            nn.ConvTranspose2d(base_channels * 2, base_channels, 4, stride=2, padding=1),  # 40x40 -> 80x80
            nn.BatchNorm2d(base_channels),
            nn.ReLU(inplace=True),

            # 输出层
            nn.Conv2d(base_channels, output_channels, 3, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: 潜在表示 (batch, latent_channels, H, W)
        Returns:
            output: 降水预测 (batch, 1, H, W)
        """
        return self.decoder(x)


class DeepRainModel(nn.Module):
    """
    DeepRain 完整模型

    架构:
    Input Sequence -> Encoder -> ConvLSTM -> Decoder -> Output Sequence
    """

    def __init__(
        self,
        input_channels: int = 7,      # 降水 + 6 时间特征
        n_input: int = 24,           # 输入序列长度
        n_output: int = 12,          # 输出序列长度
        base_channels: int = 32,     # 基础通道数
        convlstm_hidden_dims: List[int] = [64, 128, 64],  # ConvLSTM 隐藏维度
        kernel_size: int = 3         # 卷积核大小
    ):
        super().__init__()
        self.n_input = n_input
        self.n_output = n_output
        self.input_channels = input_channels

        # 编码器 - 提取空间特征
        self.encoder = DeepRainEncoder(input_channels, base_channels)

        # ConvLSTM - 时序建模
        encoder_output_channels = base_channels * 4  # 编码器输出通道数
        self.convlstm = ConvLSTM(encoder_output_channels, convlstm_hidden_dims, kernel_size)

        # 解码器 - 重建降水场
        decoder_input_channels = convlstm_hidden_dims[-1]
        self.decoder = DeepRainDecoder(decoder_input_channels, 1, base_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: 输入序列 (batch, n_input, channels, H, W)
        Returns:
            output: 预测序列 (batch, n_output, 1, H, W)
        """
        batch_size, seq_len, channels, H, W = x.shape
        device = x.device

        # 1. 编码所有输入帧
        encoded_frames = []
        for t in range(seq_len):
            frame = x[:, t]  # (batch, channels, H, W)
            encoded = self.encoder(frame)  # (batch, base_channels*4, H/8, W/8)
            encoded_frames.append(encoded)

        encoded_seq = torch.stack(encoded_frames, dim=1)  # (batch, seq_len, base_channels*4, H/8, W/8)

        # 2. ConvLSTM 时序建模
        convlstm_out, hidden_states = self.convlstm(encoded_seq)

        # 3. 自回归预测
        outputs = []

        # 使用 ConvLSTM 的最终隐藏状态进行预测
        for step in range(self.n_output):
            # 使用最后一帧的 ConvLSTM 输出进行预测
            last_hidden = convlstm_out[:, -1]  # (batch, hidden_dims[-1], H/8, W/8)

            # 解码生成预测
            pred = self.decoder(last_hidden)  # (batch, 1, H, W)
            outputs.append(pred)

            # 将预测结果编码后作为下一步输入 ConvLSTM
            pred_input = pred.repeat(1, self.input_channels, 1, 1)  # (batch, input_channels, H, W)
            pred_encoded = self.encoder(pred_input)  # (batch, base_channels*4, H/8, W/8)
            pred_encoded = pred_encoded.unsqueeze(1)  # (batch, 1, base_channels*4, H/8, W/8)

            # 通过 ConvLSTM 更新状态，获取新的输出
            new_out, hidden_states = self.convlstm(pred_encoded, hidden_states)

            # 更新 convlstm_out（移除最旧的，加入最新的）
            convlstm_out = torch.cat([convlstm_out[:, 1:], new_out], dim=1)

        return torch.stack(outputs, dim=1)


def get_model(
    n_input: int = 24,
    n_output: int = 12,
    device: torch.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu'),
    **kwargs
) -> nn.Module:
    """获取 DeepRain 模型"""
    input_channels = kwargs.get('input_channels', 7)
    base_channels = kwargs.get('base_channels', 32)
    convlstm_hidden_dims = kwargs.get('convlstm_hidden_dims', [64, 128, 64])
    kernel_size = kwargs.get('kernel_size', 3)

    model = DeepRainModel(
        input_channels=input_channels,
        n_input=n_input,
        n_output=n_output,
        base_channels=base_channels,
        convlstm_hidden_dims=convlstm_hidden_dims,
        kernel_size=kernel_size
    )

    return model.to(device)


if __name__ == '__main__':
    # 测试模型
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = get_model(n_input=24, n_output=12, device=device)

    # 测试输入
    x = torch.randn(2, 24, 7, 80, 80).to(device)
    print(f"输入形状: {x.shape}")

    with torch.no_grad():
        output = model(x)

    print(f"输出形状: {output.shape}")

    # 参数量统计
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print(f"\n总参数量: {total_params:,}")
    print(f"可训练参数量: {trainable_params:,}")
    print(f"模型大小: {total_params * 4 / 1024 / 1024:.2f} MB")


