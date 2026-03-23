# check_model.py
from ultralytics import YOLO
import yaml
import os

print("=" * 60)
print("模型检查")
print("=" * 60)

# 检查模型文件是否存在
model_path = "model/best.pt"
if not os.path.exists(model_path):
    model_path = "runs/detect/train/weights/best.pt"
    if not os.path.exists(model_path):
        print(f"错误: 找不到模型文件")
        print("请检查以下路径:")
        print("  - model/best.pt")
        print("  - runs/detect/train/weights/best.pt")
        exit(1)

print(f"模型路径: {model_path}")

# 加载模型
model = YOLO(model_path)

print("\n" + "=" * 60)
print("模型类别映射:")
print("=" * 60)
for class_id, class_name in model.names.items():
    print(f"  {class_id}: {class_name}")

print(f"\n类别数量: {len(model.names)}")

# 检查数据集配置
data_yaml = "dataset/GARBAGE_CLASSIFICATION/data.yaml"
if os.path.exists(data_yaml):
    print("\n" + "=" * 60)
    print("数据集配置 (data.yaml):")
    print("=" * 60)
    with open(data_yaml, 'r') as f:
        data = yaml.safe_load(f)
    if 'names' in data:
        for idx, name in enumerate(data['names']):
            print(f"  {idx}: {name}")
    else:
        print("  未找到 names 字段")

print("\n" + "=" * 60)
print("检查完成")
print("=" * 60)