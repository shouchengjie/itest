# check_env.py
import os
import sys


def main():
    print("=" * 60)
    print("垃圾分类检测系统 - 环境检查")
    print("=" * 60)
    print(f"\nPython 版本: {sys.version}")

    # 检查必要的包
    packages = {
        'torch': 'torch',
        'ultralytics': 'ultralytics',
        'cv2': 'opencv-python',
        'matplotlib': 'matplotlib',
        'PIL': 'Pillow',
        'numpy': 'numpy',
        'yaml': 'pyyaml',
        'pandas': 'pandas'
    }

    print("\n--- 依赖包检查 ---")
    missing_packages = []
    for import_name, package_name in packages.items():
        try:
            __import__(import_name)
            print(f"✓ {package_name:<20} 已安装")
        except ImportError:
            print(f"✗ {package_name:<20} 未安装")
            missing_packages.append(package_name)

    # 检查CUDA
    print("\n--- GPU 检查 ---")
    try:
        import torch
        print(f"CUDA 可用: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"CUDA 版本: {torch.version.cuda}")
            print(f"GPU 数量: {torch.cuda.device_count()}")
            for i in range(torch.cuda.device_count()):
                print(f"  GPU {i}: {torch.cuda.get_device_name(i)}")
        else:
            print("提示: 将使用 CPU 进行训练，速度可能较慢")
    except:
        print("无法检查 CUDA 状态")

    # 检查数据集
    print("\n--- 数据集检查 ---")
    dataset_root = "dataset/GARBAGE_CLASSIFICATION"

    if os.path.exists(dataset_root):
        print(f"✓ 数据集存在: {dataset_root}")
        data_yaml = os.path.join(dataset_root, "data.yaml")
        if os.path.exists(data_yaml):
            print(f"✓ data.yaml 存在")

            try:
                import yaml
                with open(data_yaml, 'r', encoding='utf-8') as f:
                    data = yaml.safe_load(f)
                if 'names' in data:
                    print(f"✓ 类别数量: {len(data['names'])}")
                    print(f"  类别: {data['names']}")
            except Exception as e:
                print(f"  读取 data.yaml 时出错: {e}")
        else:
            print(f"✗ data.yaml 不存在")

        # 检查各数据集的图像数量
        print("\n数据集详情:")
        total_images = 0
        for split in ['train', 'valid', 'test']:
            img_dir = os.path.join(dataset_root, split, 'images')
            if os.path.exists(img_dir):
                img_files = [f for f in os.listdir(img_dir) if f.endswith(('.jpg', '.jpeg', '.png', '.bmp'))]
                img_count = len(img_files)
                total_images += img_count
                print(f"  {split}: {img_count} 张图像")
            else:
                print(f"  {split}: 目录不存在")

        if total_images > 0:
            print(f"\n总计: {total_images} 张图像")
            print("✓ 数据集结构完整")
    else:
        print(f"✗ 数据集不存在: {dataset_root}")
        print("\n请确保数据集在正确位置:")
        print("  dataset/GARBAGE_CLASSIFICATION/")
        print("    ├── train/images/")
        print("    ├── train/labels/")
        print("    ├── valid/images/")
        print("    ├── valid/labels/")
        print("    ├── test/images/")
        print("    ├── test/labels/")
        print("    └── data.yaml")

    # 安装建议
    if missing_packages:
        print("\n--- 安装建议 ---")
        print("请运行以下命令安装缺失的包:")
        print(f"pip install {' '.join(missing_packages)}")
    else:
        print("\n✓ 环境配置完成！")
        print("\n快速开始:")
        print("  # 数据分析")
        print("  python main.py --mode analyze")
        print("  # 可视化数据")
        print("  python main.py --mode visualize --data_type train")
        print("  # 训练模型")
        print("  python main.py --mode train --epochs 100")
        print("  # 模型推理")
        print("  python main.py --mode inference --model runs/detect/train/weights/best.pt")
        print("  # 查看训练曲线")
        print("  python main.py --mode curves")


if __name__ == "__main__":
    main()