# -*- coding: utf-8 -*-
"""
检验 GEE_ERA5_DeepLearning 文件夹中 precip tif 文件的时间完整性。
默认检查从 2020070100 到 2021103123（按小时），输出缺失的时间点（格式 YYYYMMDDHH）。

用法示例：
    python 时间完整性检验.py
    python 时间完整性检验.py --folder "D:\\...\\GEE_ERA5_DeepLearning" --start 2020070100 --end 2021103123 --out missing.txt
"""

from pathlib import Path
from datetime import datetime, timedelta
import re
import argparse
import sys


def gen_expected(start_str: str, end_str: str):
    """生成从 start 到 end（包含）的每小时时间戳列表，格式 YYYYMMDDHH。"""
    start = datetime.strptime(start_str, '%Y%m%d%H')
    end = datetime.strptime(end_str, '%Y%m%d%H')
    cur = start
    res = []
    while cur <= end:
        res.append(cur.strftime('%Y%m%d%H'))
        cur += timedelta(hours=1)
    return res


def find_timestamps(folder: Path):
    """扫描目录，返回找到的 10 位时间戳集合和未匹配的文件列表（可能命名不规范）。"""
    pattern = re.compile(r"(\d{10})")
    found = set()
    extras = []
    for p in sorted(folder.iterdir()):
        if p.is_file() and p.suffix.lower() in ('.tif', '.tiff'):
            m = pattern.search(p.name)
            if m:
                found.add(m.group(1))
            else:
                extras.append(p.name)
    return found, extras


def main(folder: str | None = None, start: str = '2020070100', end: str = '2021103123', out_missing: str | None = None):
    # 默认 folder 为脚本上一级目录下的 GEE_ERA5_DeepLearning
    if folder is None:
        folder_path = Path(__file__).resolve().parents[1] / 'GEE_ERA5_DeepLearning'
    else:
        folder_path = Path(folder)

    if not folder_path.exists():
        print(f'目录不存在: {folder_path}')
        return 2

    expected = set(gen_expected(start, end))
    found, extras = find_timestamps(folder_path)

    missing = sorted(expected - found)
    present = sorted(expected & found)

    print(f'扫描目录: {folder_path}')
    print(f'预期时间点数量: {len(expected)} (从 {start} 到 {end})')
    print(f'匹配到的时间戳数量: {len(found)}')
    print(f'缺失的时间点数量: {len(missing)}')

    if missing:
        print('\n缺失的时间点（YYYYMMDDHH）:')
        for t in missing:
            print(t)
    else:
        print('\n所有时间点完整。')

    if extras:
        print('\n未匹配时间戳的文件（可能命名不规范）:')
        for e in extras:
            print(e)

    if out_missing:
        try:
            Path(out_missing).write_text('\n'.join(missing), encoding='utf-8')
            print(f'已写入缺失列表到: {out_missing}')
        except Exception as ex:
            print(f'写入文件失败: {ex}')

    return 0 if not missing else 1


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='检验 GEE tif 时间完整性')
    parser.add_argument('--folder', '-f', help='GEE 文件夹路径（默认为项目下的 GEE_ERA5_DeepLearning）')
    parser.add_argument('--start', default='2020070100', help='起始时间 YYYYMMDDHH')
    parser.add_argument('--end', default='2021103123', help='结束时间 YYYYMMDDHH')
    parser.add_argument('--out', help='把缺失列表写入文件')
    args = parser.parse_args()
    rc = main(args.folder, args.start, args.end, args.out)
    sys.exit(rc)
