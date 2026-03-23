# src/inference.py
import cv2
import numpy as np
import random
import matplotlib.pyplot as plt
from PIL import Image
import os
from datetime import datetime


class YOLOInference:
    def __init__(self, model, device="cpu"):
        self.device = device
        self.model = model
        self.font = cv2.FONT_HERSHEY_SIMPLEX
        self.font_scale = 0.8
        self.thickness = 2

    def predict_single(self, image_path, conf_threshold=0.5):
        results = self.model(image_path, device=self.device, conf=conf_threshold)
        return results[0]

    def predict_batch(self, image_dir, conf_threshold=0.5):
        results = self.model(image_dir, device=self.device, conf=conf_threshold, stream=True)
        return results

    def process_result(self, result, img_array):
        num_bboxes = 0
        if result.boxes is not None:
            num_bboxes = len(result.boxes)
            for box in result.boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                cls_id = int(box.cls[0].cpu().numpy())
                conf = float(box.conf[0].cpu().numpy())
                cls_name = result.names[cls_id]
                color = (random.randint(0, 255), random.randint(0, 255), random.randint(0, 255))
                cv2.rectangle(img_array, (int(x1), int(y1)), (int(x2), int(y2)), color, 3)
                label = f"{cls_name}: {conf:.2f}"
                cv2.putText(img_array, label, (int(x1), int(y1) - 5), self.font, self.font_scale, color, self.thickness)
        return img_array, num_bboxes

    def visualize_batch(self, image_dir, n_ims=9, rows=3, conf_threshold=0.5, save_dir=None):
        results = self.predict_batch(image_dir, conf_threshold)
        cols = (n_ims + rows - 1) // rows
        plt.figure(figsize=(20, 12))

        for idx, result in enumerate(results):
            if idx >= n_ims:
                break
            plt.subplot(rows, cols, idx + 1)
            img = np.array(Image.open(result.path).convert("RGB"))
            img, num_bboxes = self.process_result(result, img)
            plt.imshow(img)
            plt.axis('off')
            plt.title(f"{num_bboxes} objects", fontsize=10)

        plt.tight_layout()

        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            save_path = os.path.join(save_dir, f"batch_inference_{timestamp}.png")
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"✓ 推理结果已保存至: {save_path}")

        plt.show()