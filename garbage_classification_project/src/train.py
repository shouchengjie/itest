# src/train.py
import torch
from ultralytics import YOLO
import os


class YOLOTrainer:
    def __init__(self, model_path="yolo11n.pt", data_yaml=None, device=None):
        self.device = device or self._get_device()
        self.model = YOLO(model_path)
        self.data_yaml = data_yaml

    def _get_device(self):
        if torch.cuda.is_available():
            return [i for i in range(torch.cuda.device_count())]
        return "cpu"

    def train(self, epochs=100, imgsz=640, batch_size=16, project='runs/detect', name='train'):
        if self.data_yaml is None:
            raise ValueError("请提供 data.yaml 文件路径")

        if not os.path.exists(self.data_yaml):
            raise FileNotFoundError(f"data.yaml 文件不存在: {self.data_yaml}")

        print(f"使用设备: {self.device}")
        print(f"训练参数: epochs={epochs}, imgsz={imgsz}, batch_size={batch_size}")

        results = self.model.train(
            data=self.data_yaml,
            epochs=epochs,
            batch=batch_size,
            imgsz=imgsz,
            device=self.device,
            project=project,
            name=name,
            patience=50,
            save=True,
            save_period=10,
            val=True,
            plots=True,
            verbose=True
        )
        return self.model

    def validate(self):
        print("\n=== 开始验证模型 ===")
        results = self.model.val()
        if results and hasattr(results, 'box'):
            print(f"mAP@0.5: {results.box.map50:.4f}")
            print(f"mAP@0.5:0.95: {results.box.map:.4f}")
        return results

    def save_model(self, save_path="runs/best_model.pt"):
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        self.model.save(save_path)
        print(f"✓ 模型已保存至: {save_path}")


def train_model(dataset_root, epochs=100, imgsz=640, batch_size=16):
    data_yaml = os.path.join(dataset_root, "data.yaml")
    if not os.path.exists(data_yaml):
        raise FileNotFoundError(f"未找到 data.yaml 文件: {data_yaml}")

    trainer = YOLOTrainer(model_path="yolo11n.pt", data_yaml=data_yaml)
    model = trainer.train(epochs=epochs, imgsz=imgsz, batch_size=batch_size)
    return model, trainer