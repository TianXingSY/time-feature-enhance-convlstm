import sys
import importlib.metadata

packages = ['torch', 'torchvision', 'numpy', 'rasterio', 'matplotlib', 'tqdm']

print("Python版本:", sys.version)
print("\n包版本信息:")
for package in packages:
    try:
        version = importlib.metadata.version(package)
        print(f"{package}: {version}")
    except importlib.metadata.PackageNotFoundError:
        print(f"{package}: 未安装")