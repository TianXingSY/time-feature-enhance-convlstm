# -*- coding: utf-8 -*-
"""最小 shape 单测：不做训练，只验证数据与模型前向能跑通。

运行方式（PowerShell）：
    python -m tests.test_shapes

说明：
- 该脚本会优先在 CPU 上运行，避免没有 CUDA 的环境报错。
- 数据集测试需要本地存在示例数据（默认使用 config.py 的 data_folder/cache_dir）。
"""

from __future__ import annotations

import torch

from config import get_data_config, get_path_config
from src.data_process.dataset import get_cached_dataloaders


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def smoke_test_models(input_channels: int) -> None:
    device = _device()
    batch = 2
    n_input = 24
    n_output = 12
    h = w = 80

    x = torch.randn(batch, n_input, input_channels, h, w, device=device)

    from src.model.convlstm import get_model as get_convlstm
    from src.model.conv3d import get_model as get_conv3d
    from src.model.unet_lstm import get_model as get_unet
    from src.model.transformer import get_model as get_transformer

    models = {
        "convlstm": get_convlstm(n_output=n_output, device=device, input_channels=input_channels),
        "conv3d": get_conv3d(n_input=n_input, n_output=n_output, device=device, input_channels=input_channels),
        "unet_lstm": get_unet(n_output=n_output, device=device, input_channels=input_channels),
        "transformer": get_transformer(n_input=n_input, n_output=n_output, device=device, input_channels=input_channels),
    }

    for name, model in models.items():
        model.eval()
        with torch.no_grad():
            y = model(x)
        assert y.shape == (batch, n_output, 1, h, w), f"{name} output shape mismatch: {y.shape}"


def smoke_test_dataloader() -> int:
    data_cfg = get_data_config()
    path_cfg = get_path_config()

    train_loader, _, _, input_channels = get_cached_dataloaders(
        data_folder=str(path_cfg["data_folder"]),
        cache_dir=str(path_cfg["cache_dir"]),
        n_input=data_cfg["n_input"],
        n_output=data_cfg["n_output"],
        batch_size=2,
        train_months=data_cfg["train_months"],
        val_months=data_cfg["val_months"],
        test_months=data_cfg["test_months"],
        transform=data_cfg["transform"],
        num_workers=0,
        use_time_features=data_cfg.get("use_time_features", True),
        force_rebuild=False,
    )

    xb, yb = next(iter(train_loader))
    assert xb.ndim == 5 and yb.ndim == 5
    assert xb.shape[2] == input_channels
    assert yb.shape[2] == 1
    return input_channels


def main() -> None:
    input_channels = smoke_test_dataloader()
    smoke_test_models(input_channels)
    print("OK: dataloader + all model forward shapes")


if __name__ == "__main__":
    main()

