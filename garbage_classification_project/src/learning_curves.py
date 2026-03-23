# src/learning_curves.py
import os
from glob import glob
import matplotlib.pyplot as plt
from PIL import Image
from datetime import datetime


class LearningCurveVisualizer:
    def __init__(self, runs_dir="runs/detect"):
        self.runs_dir = runs_dir

    def visualize_all_curves(self, save_dir=None):
        train_dirs = glob(f"{self.runs_dir}/train*/")
        if not train_dirs:
            print("未找到训练结果")
            return

        latest_dir = sorted(train_dirs)[-1]
        print(f"加载训练结果: {latest_dir}")

        image_files = glob(f"{latest_dir}/*.png")

        if save_dir:
            os.makedirs(save_dir, exist_ok=True)

        for img_path in image_files:
            img = Image.open(img_path)
            title = os.path.splitext(os.path.basename(img_path))[0]
            plt.figure(figsize=(15, 8))
            plt.imshow(img)
            plt.axis('off')
            plt.title(title.replace('_', ' ').title())
            plt.tight_layout()

            if save_dir:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                save_path = os.path.join(save_dir, f"{title}_{timestamp}.png")
                plt.savefig(save_path, dpi=150, bbox_inches='tight')
                print(f"✓ 已保存至: {save_path}")

            plt.show()
            plt.close()

    def plot_custom_metrics(self, save_dir=None):
        train_dirs = glob(f"{self.runs_dir}/train*/")
        if not train_dirs:
            print("未找到训练结果")
            return

        latest_dir = sorted(train_dirs)[-1]
        results_file = os.path.join(latest_dir, "results.csv")

        if not os.path.exists(results_file):
            print(f"未找到结果文件")
            return

        try:
            import pandas as pd
            df = pd.read_csv(results_file)

            fig, axes = plt.subplots(2, 2, figsize=(15, 10))
            fig.suptitle('Training Metrics', fontsize=16)

            if 'train/box_loss' in df.columns:
                axes[0, 0].plot(df['epoch'], df['train/box_loss'], label='Box Loss')
            if 'train/cls_loss' in df.columns:
                axes[0, 0].plot(df['epoch'], df['train/cls_loss'], label='Class Loss')
            axes[0, 0].set_title('Training Losses')
            axes[0, 0].legend()
            axes[0, 0].grid(True)

            if 'metrics/mAP50(B)' in df.columns:
                axes[0, 1].plot(df['epoch'], df['metrics/mAP50(B)'], label='mAP@0.5', color='green')
            if 'metrics/mAP50-95(B)' in df.columns:
                axes[0, 1].plot(df['epoch'], df['metrics/mAP50-95(B)'], label='mAP@0.5:0.95', color='blue')
            axes[0, 1].set_title('Mean Average Precision')
            axes[0, 1].legend()
            axes[0, 1].grid(True)

            if 'metrics/precision(B)' in df.columns:
                axes[1, 0].plot(df['epoch'], df['metrics/precision(B)'], label='Precision', color='orange')
            if 'metrics/recall(B)' in df.columns:
                axes[1, 0].plot(df['epoch'], df['metrics/recall(B)'], label='Recall', color='red')
            axes[1, 0].set_title('Precision and Recall')
            axes[1, 0].legend()
            axes[1, 0].grid(True)

            if 'val/box_loss' in df.columns:
                axes[1, 1].plot(df['epoch'], df['val/box_loss'], label='Box Loss')
            if 'val/cls_loss' in df.columns:
                axes[1, 1].plot(df['epoch'], df['val/cls_loss'], label='Class Loss')
            axes[1, 1].set_title('Validation Losses')
            axes[1, 1].legend()
            axes[1, 1].grid(True)

            plt.tight_layout()

            if save_dir:
                os.makedirs(save_dir, exist_ok=True)
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                save_path = os.path.join(save_dir, f"custom_metrics_{timestamp}.png")
                plt.savefig(save_path, dpi=300, bbox_inches='tight')
                print(f"✓ 自定义曲线已保存至: {save_path}")

            plt.show()

            if 'metrics/mAP50(B)' in df.columns:
                best_map50 = df['metrics/mAP50(B)'].max()
                print(f"最佳 mAP@0.5: {best_map50:.4f}")

        except ImportError:
            print("请安装 pandas: pip install pandas")