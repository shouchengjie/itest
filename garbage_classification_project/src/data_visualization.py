# src/data_visualization.py
import os
import cv2
import yaml
import random
import numpy as np
from PIL import Image
from glob import glob
import matplotlib.pyplot as plt
from datetime import datetime


class DataVisualizer:
    def __init__(self, dataset_root):
        self.root = dataset_root
        self.data_types = ["train", "valid", "test"]
        self.get_class_names()
        self.get_bboxes()

    def get_class_names(self):
        data_yaml_path = f"{self.root}/data.yaml"
        with open(data_yaml_path, 'r', encoding='utf-8') as file:
            data = yaml.safe_load(file)
        self.class_dict = {index: name for index, name in enumerate(data['names'])}
        print(f"加载了 {len(self.class_dict)} 个类别")

    def get_bboxes(self):
        self.vis_datas = {}
        self.im_paths = {}

        for data_type in self.data_types:
            all_bboxes = []
            image_dir = f"{self.root}/{data_type}/images"

            if not os.path.exists(image_dir):
                self.vis_datas[data_type] = []
                self.im_paths[data_type] = []
                continue

            im_paths = glob(f"{image_dir}/*.jpg") + glob(f"{image_dir}/*.png") + glob(f"{image_dir}/*.jpeg")

            for im_path in im_paths:
                bboxes = []
                im_ext = os.path.splitext(im_path)[-1]
                lbl_path = im_path.replace(im_ext, ".txt")
                lbl_path = lbl_path.replace(f"{data_type}/images", f"{data_type}/labels")

                if not os.path.isfile(lbl_path):
                    continue

                with open(lbl_path, 'r') as f:
                    for line in f:
                        parts = line.strip().split()
                        if len(parts) >= 5:
                            cls_name = self.class_dict[int(parts[0])]
                            bboxes.append([cls_name] + [float(x) for x in parts[1:5]])
                all_bboxes.append(bboxes)

            self.vis_datas[data_type] = all_bboxes
            self.im_paths[data_type] = im_paths
            print(f"{data_type}: {len(im_paths)} 张图像")

    def visualize_dataset(self, data_type="train", n_images=20, rows=5, save_path=None):
        total_images = len(self.im_paths[data_type])
        if total_images == 0:
            print(f"错误: {data_type} 数据集中没有图像")
            return None

        n_to_show = min(n_images, total_images)
        cols = (n_to_show + rows - 1) // rows

        fig = plt.figure(figsize=(20, 15))
        indices = random.sample(range(total_images), n_to_show)

        for idx, img_idx in enumerate(indices):
            if idx >= n_to_show:
                break
            ax = plt.subplot(rows, cols, idx + 1)
            im_path = self.im_paths[data_type][img_idx]
            bboxes = self.vis_datas[data_type][img_idx]

            or_im = np.array(Image.open(im_path).convert("RGB"))
            height, width, _ = or_im.shape

            for bbox in bboxes:
                class_name = bbox[0]
                x_center, y_center, w, h = bbox[1:5]
                x_min = int((x_center - w / 2) * width)
                y_min = int((y_center - h / 2) * height)
                x_max = int((x_center + w / 2) * width)
                y_max = int((y_center + h / 2) * height)
                color = (random.randint(0, 255), random.randint(0, 255), random.randint(0, 255))
                cv2.rectangle(or_im, (x_min, y_min), (x_max, y_max), color, 3)
                cv2.putText(or_im, class_name, (x_min, y_min - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

            ax.imshow(or_im)
            ax.set_title(f"{len(bboxes)} objects", fontsize=10)
            ax.axis("off")

        plt.tight_layout()

        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            fig.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"✓ 可视化已保存至: {save_path}")

        plt.show()
        return fig


def visualize_dataset(dataset_root, data_type="train", n_images=20, rows=5, save_dir="runs/visualizations"):
    visualizer = DataVisualizer(dataset_root)
    os.makedirs(save_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    save_path = os.path.join(save_dir, f"{data_type}_visualization_{timestamp}.png")
    visualizer.visualize_dataset(data_type, n_images, rows, save_path=save_path)
    return visualizer