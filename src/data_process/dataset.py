# -*- coding: utf-8 -*-
"""
降水数据集加载器
支持滑动窗口生成训练样本，输入 n 小时预测未来 12 小时
支持预处理缓存功能，以空间换时间
支持添加日期和小时时间特征
"""

import torch
from torch.utils.data import Dataset
import numpy as np
from pathlib import Path
import rasterio
from typing import Tuple, List
import warnings
import pickle
import hashlib
from tqdm import tqdm
from datetime import datetime
import re
warnings.filterwarnings('ignore', category=rasterio.errors.NotGeoreferencedWarning)


def extract_datetime_from_filename(filename: str) -> datetime:
    """
    从文件名中提取日期时间
    例如: precip_2020070100_80x80_3857.tif -> 2020-07-01 00:00
    """
    match = re.search(r'precip_(\d{10})', filename)
    if match:
        datetime_str = match.group(1)
        year = int(datetime_str[0:4])
        month = int(datetime_str[4:6])
        day = int(datetime_str[6:8])
        hour = int(datetime_str[8:10])
        return datetime(year, month, day, hour)
    else:
        raise ValueError(f"无法从文件名解析日期时间: {filename}")


def get_time_features(dt: datetime) -> np.ndarray:
    """
    提取时间特征（归一化到 [0, 1]）
    返回: [month_sin, month_cos, day_sin, day_cos, hour_sin, hour_cos]
    """
    # 月份 (1-12) -> 周期编码
    month_sin = np.sin(2 * np.pi * dt.month / 12)
    month_cos = np.cos(2 * np.pi * dt.month / 12)

    # 日期 (1-31) -> 周期编码
    day_sin = np.sin(2 * np.pi * dt.day / 31)
    day_cos = np.cos(2 * np.pi * dt.day / 31)

    # 小时 (0-23) -> 周期编码
    hour_sin = np.sin(2 * np.pi * dt.hour / 24)
    hour_cos = np.cos(2 * np.pi * dt.hour / 24)

    return np.array([month_sin, month_cos, day_sin, day_cos, hour_sin, hour_cos], dtype=np.float32)


def split_data_by_natural_months(
    all_files: List[Path],
    train_months: int,
    val_months: int,
    test_months: int,
) -> Tuple[int, int, int]:
    """\
    按自然月划分数据集，返回切分边界（end 索引）。

    重要约束：后续 Dataset 使用的是 `all_files[start:end]` 这种“连续切片”。
    因此这里必须保证每个 split 对应的文件索引是连续的区间，否则会把不属于该 split 的月份夹带进来。

    返回：
        train_end, val_end, test_end
        - train: [0, train_end)
        - val:   [train_end, val_end)
        - test:  [val_end, test_end)

    若发现月份在索引上不连续，会降级为“按月份筛选后再取最小连续覆盖区间”，并给出警告。
    """
    from collections import defaultdict

    # 按年-月分组文件索引
    month_to_indices = defaultdict(list)
    for idx, file_path in enumerate(all_files):
        try:
            dt = extract_datetime_from_filename(file_path.name)
            month_key = dt.strftime('%Y-%m')
            month_to_indices[month_key].append(idx)
        except Exception as e:
            print(f"警告: 无法解析文件 {file_path.name}: {e}")

    sorted_months = sorted(month_to_indices.keys())
    if not sorted_months:
        raise ValueError("未能从文件名解析出任何月份信息，请检查文件命名是否符合 precip_YYYYMMDDHH_*.tif")

    total_months = len(sorted_months)
    required_months = train_months + val_months + test_months

    print(f"\n数据集月份分析:")
    print(f"可用月份: {total_months} 个 ({sorted_months[0]} ~ {sorted_months[-1]})")
    print(f"需要月份: {required_months} 个 (训练={train_months}, 验证={val_months}, 测试={test_months})")

    if total_months < required_months:
        print("\n警告: 月份数量不足，将按比例调整切分...")
        scale = total_months / required_months
        # 保证每段至少 1（尽量），并把剩余给 test
        train_months = max(1, int(round(train_months * scale)))
        val_months = max(1, int(round(val_months * scale)))
        if train_months + val_months >= total_months:
            # 至少给 test 留 1
            val_months = max(1, total_months - train_months - 1)
        test_months = total_months - train_months - val_months
        print(f"调整后: 训练={train_months}, 验证={val_months}, 测试={test_months}")

    train_month_keys = sorted_months[:train_months]
    val_month_keys = sorted_months[train_months:train_months + val_months]
    test_month_keys = sorted_months[train_months + val_months:train_months + val_months + test_months]

    def _indices_for(month_keys: List[str]) -> List[int]:
        indices: List[int] = []
        for m in month_keys:
            indices.extend(month_to_indices.get(m, []))
        return sorted(indices)

    train_indices = _indices_for(train_month_keys)
    val_indices = _indices_for(val_month_keys)
    test_indices = _indices_for(test_month_keys)

    # 基本统计
    def _month_range(keys: List[str]) -> str:
        if not keys:
            return "(空)"
        return f"{keys[0]} ~ {keys[-1]}"

    print("\n数据集划分(按自然月):")
    print(f"训练集月份: {len(train_month_keys)} ({_month_range(train_month_keys)})")
    print(f"验证集月份: {len(val_month_keys)} ({_month_range(val_month_keys)})")
    print(f"测试集月份: {len(test_month_keys)} ({_month_range(test_month_keys)})")

    # 严格要求每个 split 的索引是连续区间，否则无法用 [start:end] 表达
    def _as_contiguous_slice(indices: List[int], name: str) -> Tuple[int, int]:
        if not indices:
            return 0, 0
        start = indices[0]
        end = indices[-1] + 1
        expected_len = end - start
        if expected_len != len(indices):
            print(
                f"警告: {name} 的月份对应文件索引不连续(可能存在缺失时刻/解析失败/文件乱序)。"
                f"将用最小覆盖区间 [{start}, {end}) 作为切片，可能会夹带其它月份文件。"
            )
        return start, end

    train_start, train_end = _as_contiguous_slice(train_indices, "训练集")
    val_start, val_end = _as_contiguous_slice(val_indices, "验证集")
    test_start, test_end = _as_contiguous_slice(test_indices, "测试集")

    # 强制拼成连续的三段，以避免重叠；若检测到不满足顺序则进行修正
    # 目标：train=[0,train_end), val=[train_end,val_end), test=[val_end,test_end)
    if train_start != 0:
        print(f"警告: 训练集起始索引不是 0({train_start})，将回退为 0。")
    train_end = max(train_end, 0)

    # 校验 val/test 的起点，防止重叠/乱序
    if val_start < train_end:
        # 让验证集从 train_end 开始（仅适用于连续文件场景）
        val_start = train_end
    if val_end < val_start:
        val_end = val_start

    if test_start < val_end:
        test_start = val_end
    if test_end < test_start:
        test_end = test_start

    # 最终边界（Dataset 用的是连续切片）
    train_end_final = train_end
    val_end_final = max(val_end, train_end_final)
    test_end_final = max(test_end, val_end_final)

    print("\n连续切片边界:")
    print(f"train: [0, {train_end_final})")
    print(f"val:   [{train_end_final}, {val_end_final})")
    print(f"test:  [{val_end_final}, {test_end_final})")
    print(f"总计文件数: {len(all_files)}\n")

    return train_end_final, val_end_final, test_end_final


def _fingerprint_file_list(files: List[Path]) -> str:
    """对文件清单生成稳定指纹，用于缓存一致性校验。"""
    # 只用文件名(含相对顺序)做到跨机器稳定；若需要更严格可改为 name+size+mtime
    joined = "\n".join([p.name for p in files])
    return hashlib.md5(joined.encode("utf-8")).hexdigest()[:12]


class PrecipitationDataset(Dataset):
    """
    降水时序预测数据集

    Args:
        folder: tif 文件夹路径
        start_idx: 起始文件索引（0-based）
        end_idx: 结束文件索引（不包含）
        n_input: 输入时长（小时数）
        n_output: 输出时长（小时数）
        transform: 数据变换方式 ('log1p', 'minmax', 'standard', None)
        use_time_features: 是否添加时间特征（月、日、小时）
    """

    def __init__(
        self,
        folder: str,
        start_idx: int = 0,
        end_idx: int = None,
        n_input: int = 24,
        n_output: int = 12,
        transform: str | None = 'log1p',
        use_time_features: bool = True
    ):
        self.folder = Path(folder)
        self.n_input = n_input
        self.n_output = n_output
        self.transform = transform
        self.use_time_features = use_time_features

        # 获取所有 tif 文件并按文件名排序（确保时间顺序）
        all_files = sorted(list(self.folder.glob("precip_*.tif")))

        if len(all_files) == 0:
            raise ValueError(f"在 {folder} 中未找到 tif 文件")

        if end_idx is None:
            end_idx = len(all_files)

        self.files = all_files[start_idx:end_idx]
        print(f"加载文件范围: {start_idx} 到 {end_idx}, 共 {len(self.files)} 个文件")

        # 可用样本数量
        self.n_samples = len(self.files) - n_input - n_output + 1

        if self.n_samples <= 0:
            raise ValueError(
                f"文件数量不足以生成样本。需要至少 {n_input + n_output} 个文件，"
                f"但只有 {len(self.files)} 个文件"
            )

        print(f"可生成样本数: {self.n_samples}")
        if self.use_time_features:
            print(f"启用时间特征: 月、日、小时（6维周期编码）")

        # 计算数据统计信息（用于归一化）
        self._compute_stats()

    def _compute_stats(self):
        """计算数据集统计信息（采样部分数据）"""
        print("正在计算数据统计信息...")
        sample_size = min(100, len(self.files))
        sample_indices = np.linspace(0, len(self.files) - 1, sample_size, dtype=int)

        values = []
        for idx in sample_indices:
            with rasterio.open(self.files[idx]) as src:
                data = src.read(1)
                values.append(data.flatten())

        values = np.concatenate(values)
        values = values[~np.isnan(values)]  # 移除 NaN

        self.data_min = np.min(values)
        self.data_max = np.max(values)
        self.data_mean = np.mean(values)
        self.data_std = np.std(values)

        print(f"数据统计 - Min: {self.data_min:.6f}, Max: {self.data_max:.6f}, "
              f"Mean: {self.data_mean:.6f}, Std: {self.data_std:.6f}")

    def _normalize(self, data: np.ndarray) -> np.ndarray:
        """数据归一化"""
        t = self.transform
        if t == 'log1p':
            return np.asarray(np.log1p(data * 1000), dtype=np.float32)
        if t == 'minmax':
            return np.asarray((data - self.data_min) / (self.data_max - self.data_min + 1e-8), dtype=np.float32)
        if t == 'standard':
            return np.asarray((data - self.data_mean) / (self.data_std + 1e-8), dtype=np.float32)
        return np.asarray(data, dtype=np.float32)

    def __len__(self) -> int:
        return self.n_samples

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        返回:
            如果 use_time_features=False:
                input_seq: (n_input, 1, H, W)
                output_seq: (n_output, 1, H, W)
            如果 use_time_features=True:
                input_seq: (n_input, 7, H, W)  # 1 降水 + 6 时间特征
                output_seq: (n_output, 1, H, W)
        """
        start = idx

        # 读取输入序列
        input_seq = []
        for i in range(self.n_input):
            with rasterio.open(self.files[start + i]) as src:
                data = src.read(1).astype(np.float32)
                # 处理 NaN 和无效值
                data = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)
                input_seq.append(data)

        # 读取输出序列
        output_seq = []
        for i in range(self.n_output):
            with rasterio.open(self.files[start + self.n_input + i]) as src:
                data = src.read(1).astype(np.float32)
                data = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)
                output_seq.append(data)

        # 转换为 numpy 数组并归一化
        input_seq = np.stack(input_seq)  # (n_input, H, W)
        output_seq = np.stack(output_seq)  # (n_output, H, W)

        input_seq = self._normalize(input_seq)
        output_seq = self._normalize(output_seq)

        # 添加通道维度
        input_tensor = torch.from_numpy(input_seq).unsqueeze(1)  # (n_input, 1, H, W)
        output_tensor = torch.from_numpy(output_seq).unsqueeze(1)  # (n_output, 1, H, W)

        # 如果启用时间特征，添加到输入中
        if self.use_time_features:
            h, w = input_seq.shape[1], input_seq.shape[2]
            time_features_list = []

            for i in range(self.n_input):
                # 从文件名提取时间
                dt = extract_datetime_from_filename(self.files[start + i].name)
                # 获取时间特征 (6,)
                time_feat = get_time_features(dt)
                # 扩展到空间维度 (6, H, W)
                time_feat_spatial = np.tile(time_feat[:, None, None], (1, h, w))
                time_features_list.append(time_feat_spatial)

            # (n_input, 6, H, W)
            time_features_tensor = torch.from_numpy(np.stack(time_features_list))
            # 拼接降水数据和时间特征 (n_input, 7, H, W)
            input_tensor = torch.cat([input_tensor, time_features_tensor], dim=1)

        return input_tensor, output_tensor

    def get_file_info(self, idx: int) -> Tuple[List[str], List[str]]:
        """获取样本对应的文件名信息（用于调试）"""
        start = idx
        input_files = [self.files[start + i].name for i in range(self.n_input)]
        output_files = [self.files[start + self.n_input + i].name for i in range(self.n_output)]
        return input_files, output_files


def get_dataloaders(
    data_folder: str,
    n_input: int = 24,
    n_output: int = 12,
    batch_size: int = 8,
    train_months: int = 12,
    val_months: int = 2,
    test_months: int = 2,
    transform: str | None = 'log1p',
    num_workers: int = 4,
    use_time_features: bool = True
) -> Tuple[torch.utils.data.DataLoader, torch.utils.data.DataLoader, torch.utils.data.DataLoader, int]:
    """
    创建训练、验证、测试数据加载器（基于月份划分）

    Args:
        data_folder: tif 文件夹路径
        n_input: 输入时长（小时）
        n_output: 输出时长（小时）
        batch_size: 批次大小
        train_months: 训练集月数
        val_months: 验证集月数
        test_months: 测试集月数
        transform: 数据变换方式
        num_workers: 数据加载线程数
        use_time_features: 是否添加时间特征

    Returns:
        train_loader, val_loader, test_loader, input_channels
    """
    # 获取总文件数
    all_files = sorted(list(Path(data_folder).glob("precip_*.tif")))
    n_total = len(all_files)

    if n_total == 0:
        raise ValueError(f"在 {data_folder} 中未找到 TIF 文件")

    # 按自然月划分数据集
    train_end, val_end, test_end = split_data_by_natural_months(
        all_files, train_months, val_months, test_months
    )

    # 创建数据集
    train_dataset = PrecipitationDataset(
        data_folder, 0, train_end, n_input, n_output, transform, use_time_features
    )
    val_dataset = PrecipitationDataset(
        data_folder, train_end, val_end, n_input, n_output, transform, use_time_features
    )
    test_dataset = PrecipitationDataset(
        data_folder, val_end, n_total, n_input, n_output, transform, use_time_features
    )

    # 创建数据加载器
    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )

    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )

    test_loader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )

    # 计算输入通道数
    input_channels = 7 if use_time_features else 1

    return train_loader, val_loader, test_loader, input_channels


class CachedPrecipitationDataset(Dataset):
    """
    带缓存的降水时序预测数据集

    数据预处理后缓存到磁盘（.npy 文件），后续训练直接加载，
    大幅提升数据加载速度（以空间换时间）

    Args:
        cache_dir: 缓存文件目录
        split: 数据集分割 ('train', 'val', 'test')
    """

    def __init__(self, cache_dir: str, split: str = 'train'):
        self.cache_dir = Path(cache_dir)
        self.split = split

        # 加载元数据
        meta_path = self.cache_dir / 'metadata.pkl'
        if not meta_path.exists():
            raise FileNotFoundError(
                f"缓存元数据不存在: {meta_path}\n"
                f"请先运行预处理: get_cached_dataloaders(...) 或 preprocess_and_cache(...)"
            )

        with open(meta_path, 'rb') as f:
            self.metadata = pickle.load(f)

        # 加载该分割的索引
        self.indices = self.metadata[f'{split}_indices']
        self.n_samples = len(self.indices)

        # 检查是否使用时间特征
        self.use_time_features = self.metadata.get('use_time_features', False)

        # 加载预处理后的数据（内存映射方式，节省内存）
        self.data = np.load(
            self.cache_dir / 'all_data.npy',
            mmap_mode='r'
        )

        # 如果启用时间特征，加载时间特征缓存
        if self.use_time_features:
            time_features_path = self.cache_dir / 'time_features.npy'
            if time_features_path.exists():
                self.time_features = np.load(time_features_path, mmap_mode='r')
                print(f"[{split}] 加载时间特征缓存，共 {len(self.time_features)} 个时间点")
            else:
                print(f"警告: 时间特征缓存不存在，将禁用时间特征")
                self.use_time_features = False

        print(f"[{split}] 加载缓存数据集，共 {self.n_samples} 个样本")
        if self.use_time_features:
            print(f"[{split}] 启用时间特征（输入通道数: 7）")

    def __len__(self) -> int:
        return self.n_samples

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        返回:
            如果 use_time_features=False:
                input_seq: (n_input, 1, H, W)
                output_seq: (n_output, 1, H, W)
            如果 use_time_features=True:
                input_seq: (n_input, 7, H, W)  # 1 降水 + 6 时间特征
                output_seq: (n_output, 1, H, W)
        """
        start = self.indices[idx]
        n_input = self.metadata['n_input']
        n_output = self.metadata['n_output']

        # 从缓存中读取
        input_seq = self.data[start:start + n_input].copy()  # (n_input, H, W)
        output_seq = self.data[start + n_input:start + n_input + n_output].copy()  # (n_output, H, W)

        # 添加通道维度并转为 tensor
        input_tensor = torch.from_numpy(input_seq).unsqueeze(1).float()  # (n_input, 1, H, W)
        output_tensor = torch.from_numpy(output_seq).unsqueeze(1).float()  # (n_output, 1, H, W)

        # 如果启用时间特征，拼接到输入中
        if self.use_time_features:
            h, w = input_seq.shape[1], input_seq.shape[2]

            # 提取对应时间的特征 (n_input, 6)
            time_feat = self.time_features[start:start + n_input].copy()

            # 扩展到空间维度 (n_input, 6, H, W)
            time_feat_spatial = np.tile(
                time_feat[:, :, None, None],  # (n_input, 6, 1, 1)
                (1, 1, h, w)  # -> (n_input, 6, H, W)
            )

            time_tensor = torch.from_numpy(time_feat_spatial).float()

            # 拼接降水数据和时间特征 (n_input, 7, H, W)
            input_tensor = torch.cat([input_tensor, time_tensor], dim=1)

        return input_tensor, output_tensor


def preprocess_and_cache(
    data_folder: str,
    cache_dir: str,
    n_input: int = 24,
    n_output: int = 12,
    train_months: int = 12,
    val_months: int = 2,
    test_months: int = 2,
    transform: str = 'log1p',
    use_time_features: bool = True,
    force_rebuild: bool = False
) -> bool:
    """
    预处理原始 TIF 数据并缓存到磁盘

    Args:
        data_folder: 原始 TIF 文件夹路径
        cache_dir: 缓存输出目录
        n_input: 输入时长
        n_output: 输出时长
        train_months: 训练集月数
        val_months: 验证集月数
        test_months: 测试集月数
        transform: 数据变换方式
        use_time_features: 是否缓存时间特征
        force_rebuild: 是否强制重建缓存

    Returns:
        是否执行了预处理
    """
    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)

    CACHE_SCHEMA_VERSION = 2

    # 获取所有 TIF 文件（用于文件清单指纹）
    data_folder_p = Path(data_folder)
    all_files = sorted(list(data_folder_p.glob("precip_*.tif")))
    if not all_files:
        raise ValueError(f"在 {data_folder} 中未找到 TIF 文件")

    file_fingerprint = _fingerprint_file_list(all_files)

    # 生成配置哈希（纳入文件清单与 schema 版本，避免数据变了但缓存不更新）
    config = {
        'cache_schema_version': CACHE_SCHEMA_VERSION,
        'file_fingerprint': file_fingerprint,
        'n_input': n_input,
        'n_output': n_output,
        'train_months': train_months,
        'val_months': val_months,
        'test_months': test_months,
        'transform': transform,
        'use_time_features': use_time_features,
    }
    config_hash = hashlib.md5(str(config).encode()).hexdigest()[:10]

    meta_path = cache_path / 'metadata.pkl'

    # 检查是否需要重建缓存
    if meta_path.exists() and not force_rebuild:
        with open(meta_path, 'rb') as f:
            old_metadata = pickle.load(f)
        if (
            old_metadata.get('config_hash') == config_hash
            and old_metadata.get('cache_schema_version') == CACHE_SCHEMA_VERSION
        ):
            print(f"缓存已存在且配置匹配，跳过预处理: {cache_path}")
            return False

    print(f"\n{'='*60}")
    print("开始预处理数据并缓存到磁盘...")
    print(f"缓存目录: {cache_path}")
    print(f"{'='*60}\n")

    # 获取所有 TIF 文件
    data_folder = Path(data_folder)
    all_files = sorted(list(data_folder.glob("precip_*.tif")))
    n_total = len(all_files)

    if n_total == 0:
        raise ValueError(f"在 {data_folder} 中未找到 TIF 文件")

    print(f"找到 {n_total} 个 TIF 文件")

    # 获取数据维度
    with rasterio.open(all_files[0]) as src:
        height, width = src.read(1).shape
    print(f"数据维度: {height} x {width}")

    # 计算归一化统计量（采样）
    print("\n计算归一化统计量...")
    sample_size = min(100, n_total)
    sample_indices = np.linspace(0, n_total - 1, sample_size, dtype=int)

    values = []
    for idx in tqdm(sample_indices, desc="采样统计"):
        with rasterio.open(all_files[idx]) as src:
            data = src.read(1)
            values.append(data.flatten())

    values = np.concatenate(values)
    values = values[~np.isnan(values)]

    data_min = np.min(values)
    data_max = np.max(values)
    data_mean = np.mean(values)
    data_std = np.std(values)

    print(f"数据统计 - Min: {data_min:.6f}, Max: {data_max:.6f}, "
          f"Mean: {data_mean:.6f}, Std: {data_std:.6f}")

    # 定义归一化函数
    def normalize(data: np.ndarray) -> np.ndarray:
        t = transform
        if t == 'log1p':
            return np.asarray(np.log1p(data * 1000), dtype=np.float32)
        if t == 'minmax':
            return np.asarray((data - data_min) / (data_max - data_min + 1e-8), dtype=np.float32)
        if t == 'standard':
            return np.asarray((data - data_mean) / (data_std + 1e-8), dtype=np.float32)
        return np.asarray(data, dtype=np.float32)

    # 读取并预处理所有数据
    print(f"\n读取并预处理 {n_total} 个文件...")
    all_data = np.zeros((n_total, height, width), dtype=np.float32)

    for i, file_path in enumerate(tqdm(all_files, desc="预处理")):
        with rasterio.open(file_path) as src:
            data = src.read(1).astype(np.float32)
            data = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)
            all_data[i] = normalize(data)

    # 保存预处理后的数据
    print("\n保存缓存数据...")
    np.save(cache_path / 'all_data.npy', all_data)

    # 如果启用时间特征，预处理并缓存时间特征
    if use_time_features:
        print("\n预处理时间特征...")
        all_time_features = np.zeros((n_total, 6), dtype=np.float32)  # 6维时间特征

        for i, file_path in enumerate(tqdm(all_files, desc="提取时间特征")):
            dt = extract_datetime_from_filename(file_path.name)
            time_feat = get_time_features(dt)
            all_time_features[i] = time_feat

        np.save(cache_path / 'time_features.npy', all_time_features)
        print(f"时间特征缓存大小: {(cache_path / 'time_features.npy').stat().st_size / (1024 * 1024):.2f} MB")

    # 按自然月划分数据集（得到连续切片边界）
    train_end, val_end, test_end = split_data_by_natural_months(
        all_files, train_months, val_months, test_months
    )

    window_size = n_input + n_output

    # 关键：为避免跨集合窗口泄漏，indices 只在各自切片范围内生成
    train_indices = list(range(0, max(0, train_end - window_size + 1)))
    val_indices = list(range(train_end, max(train_end, val_end - window_size + 1)))
    test_indices = list(range(val_end, max(val_end, n_total - window_size + 1)))

    metadata = {
        'cache_schema_version': CACHE_SCHEMA_VERSION,
        'config_hash': config_hash,
        'file_fingerprint': file_fingerprint,
        'n_input': n_input,
        'n_output': n_output,
        'transform': transform,
        'use_time_features': use_time_features,
        'train_months': train_months,
        'val_months': val_months,
        'test_months': test_months,
        'n_total': n_total,
        'height': height,
        'width': width,
        'data_min': data_min,
        'data_max': data_max,
        'data_mean': data_mean,
        'data_std': data_std,
        'train_end': train_end,
        'val_end': val_end,
        'test_end': test_end,
        'train_indices': train_indices,
        'val_indices': val_indices,
        'test_indices': test_indices,
    }

    with open(meta_path, 'wb') as f:
        pickle.dump(metadata, f)

    # 计算缓存大小
    cache_size_mb = (cache_path / 'all_data.npy').stat().st_size / (1024 * 1024)

    print(f"\n{'='*60}")
    print("预处理完成!")
    print(f"缓存大小: {cache_size_mb:.2f} MB")
    print(f"训练样本数: {len(train_indices)}")
    print(f"验证样本数: {len(val_indices)}")
    print(f"测试样本数: {len(test_indices)}")
    print(f"{'='*60}\n")

    return True


def get_cached_dataloaders(
    data_folder: str,
    cache_dir: str,
    n_input: int = 24,
    n_output: int = 12,
    batch_size: int = 8,
    train_months: int = 12,
    val_months: int = 2,
    test_months: int = 2,
    transform: str = 'log1p',
    num_workers: int = 4,
    use_time_features: bool = True,
    force_rebuild: bool = False
) -> Tuple[torch.utils.data.DataLoader, torch.utils.data.DataLoader, torch.utils.data.DataLoader, int]:
    """
    创建使用缓存的训练、验证、测试数据加载器（基于月份划分）

    首次运行时会预处理数据并缓存，后续运行直接加载缓存

    Args:
        data_folder: 原始 TIF 文件夹路径
        cache_dir: 缓存目录
        n_input: 输入时长
        n_output: 输出时长
        batch_size: 批次大小
        train_months: 训练集月数
        val_months: 验证集月数
        test_months: 测试集月数
        transform: 数据变换方式
        num_workers: 数据加载线程数
        use_time_features: 是否使用时间特征
        force_rebuild: 是否强制重建缓存

    Returns:
        train_loader, val_loader, test_loader, input_channels
    """
    # 预处理并缓存（如果需要）
    preprocess_and_cache(
        data_folder=data_folder,
        cache_dir=cache_dir,
        n_input=n_input,
        n_output=n_output,
        train_months=train_months,
        val_months=val_months,
        test_months=test_months,
        transform=transform,
        use_time_features=use_time_features,
        force_rebuild=force_rebuild
    )

    # 创建缓存数据集
    train_dataset = CachedPrecipitationDataset(cache_dir, split='train')
    val_dataset = CachedPrecipitationDataset(cache_dir, split='val')
    test_dataset = CachedPrecipitationDataset(cache_dir, split='test')

    # 创建数据加载器
    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )

    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )

    test_loader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )

    # 计算输入通道数
    input_channels = 7 if use_time_features else 1

    return train_loader, val_loader, test_loader, input_channels


if __name__ == '__main__':
    # 测试数据加载器
    data_folder = "../../GEE_ERA5_DeepLearning"

    train_loader, val_loader, test_loader, input_channels = get_dataloaders(
        data_folder,
        n_input=24,
        n_output=12,
        batch_size=4,
        num_workers=0  # Windows 下建议设为 0
    )

    print(f"\n输入通道数: {input_channels}")
    print(f"训练集批次数: {len(train_loader)}")
    print(f"验证集批次数: {len(val_loader)}")
    print(f"测试集批次数: {len(test_loader)}")

    # 测试加载一个批次
    for inputs, targets in train_loader:
        print(f"\n输入形状: {inputs.shape}")  # (batch, n_input, 1, H, W)
        print(f"输出形状: {targets.shape}")  # (batch, n_output, 1, H, W)
        print(f"输入范围: [{inputs.min():.4f}, {inputs.max():.4f}]")
        print(f"输出范围: [{targets.min():.4f}, {targets.max():.4f}]")
        break
