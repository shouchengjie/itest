# main.py
import os
import sys
import argparse
from pathlib import Path

# 获取项目根目录
PROJECT_ROOT = Path(__file__).parent.absolute()

# 添加 src 目录到 Python 路径
sys.path.insert(0, str(PROJECT_ROOT / "src"))

# 数据集路径
DATASET_ROOT = PROJECT_ROOT / "dataset" / "GARBAGE_CLASSIFICATION"


def main():
    parser = argparse.ArgumentParser(description='垃圾分类检测系统')
    parser.add_argument('--mode', type=str, default='analyze',
                        choices=['analyze', 'visualize', 'train', 'inference', 'curves'],
                        help='运行模式')
    parser.add_argument('--data_type', type=str, default='train',
                        choices=['train', 'valid', 'test', 'all'],
                        help='要可视化的数据集类型')
    parser.add_argument('--n_images', type=int, default=20, help='可视化的图像数量')
    parser.add_argument('--rows', type=int, default=5, help='可视化网格的行数')
    parser.add_argument('--epochs', type=int, default=100, help='训练轮数')
    parser.add_argument('--imgsz', type=int, default=640, help='图像尺寸')
    parser.add_argument('--batch', type=int, default=16, help='批次大小')
    parser.add_argument('--model', type=str, default='runs/detect/train/weights/best.pt',
                        help='模型路径')
    parser.add_argument('--test_dir', type=str, default=None, help='测试图像目录')
    parser.add_argument('--conf', type=float, default=0.5, help='置信度阈值')

    args = parser.parse_args()

    # 设置默认测试目录
    if args.test_dir is None:
        args.test_dir = str(DATASET_ROOT / "test" / "images")

    print(f"模式: {args.mode.upper()}")
    print(f"数据集: {DATASET_ROOT}")

    # 数据分析
    if args.mode == 'analyze':
        from data_analysis import analyze_dataset
        analyze_dataset(str(DATASET_ROOT), save_dir="runs/analysis")

    # 数据可视化
    elif args.mode == 'visualize':
        from data_visualization import visualize_dataset
        visualize_dataset(str(DATASET_ROOT), args.data_type, args.n_images, args.rows)

    # 训练模型
    elif args.mode == 'train':
        from train import train_model
        model, trainer = train_model(str(DATASET_ROOT), args.epochs, args.imgsz, args.batch)
        trainer.validate()
        trainer.save_model("runs/best_model.pt")
        print("训练完成！")

    # 模型推理
    elif args.mode == 'inference':
        from ultralytics import YOLO
        from inference import YOLOInference
        model = YOLO(args.model)
        inferencer = YOLOInference(model, device="cpu")
        inferencer.visualize_batch(args.test_dir, n_ims=9, rows=3, conf_threshold=args.conf,
                                   save_dir="runs/inference")

    # 训练曲线
    elif args.mode == 'curves':
        from learning_curves import LearningCurveVisualizer
        visualizer = LearningCurveVisualizer()
        visualizer.visualize_all_curves(save_dir="runs/curves")
        visualizer.plot_custom_metrics(save_dir="runs/curves")


if __name__ == "__main__":
    main()