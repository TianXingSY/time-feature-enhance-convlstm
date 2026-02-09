# -*- coding: utf-8 -*-
"""
ConvLSTM 模型
结合 CNN 空间特征提取和 LSTM 时序建模
"""

import torch
import torch.nn as nn
from typing import Any, Union


class ConvLSTMCell(nn.Module):
    """ConvLSTM 单元"""

    def __init__(self, input_dim: int, hidden_dim: int, kernel_size: int = 3):
        super().__init__()
        self.hidden_dim = hidden_dim
        padding = kernel_size // 2

        self.conv = nn.Conv2d(
            in_channels=input_dim + hidden_dim,
            out_channels=4 * hidden_dim,
            kernel_size=kernel_size,
            padding=padding,
            bias=True
        )

    def forward(self, x, h, c):
        """
        Args:
            x: 输入 (batch, input_dim, H, W)
            h: 隐藏状态 (batch, hidden_dim, H, W)
            c: 细胞状态 (batch, hidden_dim, H, W)

        Returns:
            h_next, c_next
        """
        combined = torch.cat([x, h], dim=1)
        gates = self.conv(combined)

        # 分割为四个门
        i, f, o, g = torch.split(gates, self.hidden_dim, dim=1)

        i = torch.sigmoid(i)  # 输入门
        f = torch.sigmoid(f)  # 遗忘门
        o = torch.sigmoid(o)  # 输出门
        g = torch.tanh(g)     # 候选记忆

        c_next = f * c + i * g
        h_next = o * torch.tanh(c_next)

        return h_next, c_next


class ConvLSTM(nn.Module):
    """
    ConvLSTM 降水预测模型
    架构: Encoder (CNN) -> ConvLSTM -> Decoder (CNN)
    """

    def __init__(
        self,
        input_channels: int = 1,
        hidden_dims: list | None = None,
        kernel_size: int = 3,
        n_output: int = 12
    ):
        super().__init__()
        self.n_output = n_output
        self.hidden_dims = hidden_dims or [64, 128, 64]
        self.input_channels = input_channels

        # 编码器 (提取空间特征) - 观测序列使用（可包含时间特征等多通道）
        self.encoder = nn.Sequential(
            nn.Conv2d(input_channels, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        )

        # 预测阶段只使用降水 1 通道进行闭环
        self.precip_encoder = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        )

        # ConvLSTM 层
        self.convlstm_layers = nn.ModuleList()
        input_dim = 64
        for hidden_dim in self.hidden_dims:
            self.convlstm_layers.append(
                ConvLSTMCell(input_dim, hidden_dim, kernel_size)
            )
            input_dim = hidden_dim

        # 解码器 (重建空间分布)
        self.decoder = nn.Sequential(
            nn.Conv2d(self.hidden_dims[-1], 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 16, 3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 1, 1)  # 只预测降水 1 通道
        )

    def forward(self, x):
        """
        Args:
            x: 输入序列 (batch, n_input, channels, H, W)

        Returns:
            预测序列 (batch, n_output, channels, H, W)
        """
        batch_size, seq_len, channels, h, w = x.shape
        device = x.device

        # 编码输入序列
        encoded = []
        for t in range(seq_len):
            enc = self.encoder(x[:, t])
            encoded.append(enc)

        # 初始化 ConvLSTM 状态
        states = []
        for hidden_dim in self.hidden_dims:
            h_t = torch.zeros(batch_size, hidden_dim, h, w, device=device)
            c_t = torch.zeros(batch_size, hidden_dim, h, w, device=device)
            states.append((h_t, c_t))

        # 先用观测序列更新状态
        for t in range(seq_len):
            x_t = encoded[t]
            for i, convlstm in enumerate(self.convlstm_layers):
                h_t, c_t = states[i]
                h_t, c_t = convlstm(x_t, h_t, c_t)
                states[i] = (h_t, c_t)
                x_t = h_t

        # 自回归预测：用上一帧预测(降水)经 precip_encoder 得到特征，再喂入第一层
        outputs = []
        prev_frame = x[:, -1, :1]  # 只取降水通道 (batch, 1, H, W)
        for _ in range(self.n_output):
            x_t = self.precip_encoder(prev_frame)  # (batch, 64, H, W)

            for i, convlstm in enumerate(self.convlstm_layers):
                h_t, c_t = states[i]
                h_t, c_t = convlstm(x_t, h_t, c_t)
                states[i] = (h_t, c_t)
                x_t = h_t

            out = self.decoder(x_t)  # (batch, 1, H, W)
            outputs.append(out)
            prev_frame = out.detach()  # 防止显存爆炸；训练时多步仍可回传到当前步

        outputs = torch.stack(outputs, dim=1)
        return outputs


def get_model(
    n_output: int = 12,
    device: Union[str, torch.device] = 'cuda',
    **kwargs: Any,
) -> nn.Module:
    """获取 ConvLSTM 模型。

    支持从配置注入：input_channels/hidden_dims/kernel_size。
    其中 config 里常用的是 hidden_dim/num_layers/kernel_size；会在这里转换。
    """
    input_channels = kwargs.get('input_channels', 1)

    # 兼容 config: hidden_dim/num_layers -> hidden_dims
    if 'hidden_dims' in kwargs:
        hidden_dims = kwargs['hidden_dims']
    else:
        hidden_dim = int(kwargs.get('hidden_dim', 64))
        num_layers = int(kwargs.get('num_layers', 3))
        # 用同一 hidden_dim 堆叠多层，最后一层保持同维度
        hidden_dims = [hidden_dim] * num_layers

    kernel_size = int(kwargs.get('kernel_size', 3))

    model = ConvLSTM(
        input_channels=input_channels,
        hidden_dims=hidden_dims,
        kernel_size=kernel_size,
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
