# -*- coding: utf-8 -*-
"""
TIF文件查看工具
根据输入的时间参数读取对应的tif文件，并显示前10个像素值以及统计信息
"""

import argparse
import sys
from pathlib import Path
import rasterio
import numpy as np
from datetime import datetime
import re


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


def construct_filename(time_str: str) -> str:
    """
    根据时间字符串构造文件名
    输入: 2020120615
    输出: precip_2020120615_80x80_3857.tif
    """
    if len(time_str) != 10 or not time_str.isdigit():
        raise ValueError("时间参数格式错误，应为10位数字，如2020120615")
    
    return f"precip_{time_str}_80x80_3857.tif"


def read_tif_file(file_path: Path) -> np.ndarray:
    """
    读取TIF文件
    """
    if not file_path.exists():
        raise FileNotFoundError(f"文件不存在: {file_path}")
    
    try:
        with rasterio.open(file_path) as src:
            # 读取第一个波段
            data = src.read(1)
            return data
    except Exception as e:
        raise RuntimeError(f"读取文件失败: {e}")


def print_statistics(data: np.ndarray):
    """
    打印数据统计信息
    """
    # 处理NaN值
    clean_data = data[~np.isnan(data)]
    
    if len(clean_data) == 0:
        print("警告: 数据全部为NaN")
        return
    
    # 前10个像素值
    flat_data = data.flatten()
    first_10_pixels = flat_data[:10]
    
    print("=" * 50)
    print("TIF文件数据分析结果")
    print("=" * 50)
    
    print(f"\n前10个像素值:")
    for i, value in enumerate(first_10_pixels):
        print(f"  像素[{i}]: {value:.6f} 米")
    
    print(f"\n统计信息:")
    print(f"  最小值: {np.min(clean_data):.6f} 米")
    print(f"  最大值: {np.max(clean_data):.6f} 米")
    print(f"  平均值: {np.mean(clean_data):.6f} 米")
    print(f"  标准差: {np.std(clean_data):.6f} 米")
    
    print(f"\n数据形状: {data.shape}")
    print(f"有效像素数: {len(clean_data)} / {data.size}")
    
    # 检查是否有NaN值
    nan_count = np.sum(np.isnan(data))
    if nan_count > 0:
        print(f"NaN像素数: {nan_count}")
    
    print("=" * 50)


def main():
    parser = argparse.ArgumentParser(
        description="读取指定时间的TIF降水数据文件并显示统计信息",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python seetif.py 2020120615
  python seetif.py 2021011512
        """
    )
    
    parser.add_argument(
        "--time",
        default="2021053021",
        help="时间参数，格式为 YYYYMMDDHH，例如 2020120615 表示 2020年12月6日15时"
    )
    
    parser.add_argument(
        "--data-folder", 
        default="../GEE_ERA5_DeepLearning",
        help="TIF文件所在文件夹路径 (默认: ../GEE_ERA5_DeepLearning)"
    )
    
    args = parser.parse_args()
    
    try:
        # 构造文件名
        filename = construct_filename(args.time)
        print(f"查找文件: {filename}")
        
        # 构造完整路径
        data_folder = Path(args.data_folder)
        if not data_folder.is_absolute():
            # 如果是相对路径，相对于脚本位置
            script_dir = Path(__file__).parent
            data_folder = script_dir / args.data_folder
        
        file_path = data_folder / filename
        print(f"完整路径: {file_path}")
        
        # 检查文件夹是否存在
        if not data_folder.exists():
            print(f"错误: 数据文件夹不存在: {data_folder}")
            print("请检查 --data-folder 参数或修改 config.py 中的路径配置")
            sys.exit(1)
        
        # 读取TIF文件
        print("正在读取文件...")
        data = read_tif_file(file_path)
        
        # 显示统计信息
        print_statistics(data)
        
        # 显示文件基本信息
        with rasterio.open(file_path) as src:
            print(f"\n文件元信息:")
            print(f"  CRS: {src.crs}")
            print(f"  变换矩阵: {src.transform}")
            print(f"  波段数: {src.count}")
            print(f"  数据类型: {src.dtypes[0]}")
            print(f"  无数据值: {src.nodata}")
        
    except ValueError as e:
        print(f"参数错误: {e}")
        parser.print_help()
        sys.exit(1)
    except FileNotFoundError as e:
        print(f"文件错误: {e}")
        # 列出附近时间的文件供参考
        try:
            all_files = sorted(list(data_folder.glob("precip_*.tif")))
            if all_files:
                print(f"\n提示: 在 {data_folder} 中找到以下文件:")
                # 显示前几个和后几个文件
                for f in all_files[:3]:
                    dt = extract_datetime_from_filename(f.name)
                    print(f"  {f.name} -> {dt.strftime('%Y-%m-%d %H:%M')}")
                if len(all_files) > 6:
                    print("  ...")
                for f in all_files[-3:]:
                    dt = extract_datetime_from_filename(f.name)
                    print(f"  {f.name} -> {dt.strftime('%Y-%m-%d %H:%M')}")
                print(f"\n总共找到 {len(all_files)} 个文件")
        except:
            pass
        sys.exit(1)
    except Exception as e:
        print(f"运行错误: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
