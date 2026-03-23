# YOLOv11 🚀 by Ultralytics, AGPL-3.0 license
"""
Run YOLOv11 detection inference on images, videos, directories, globs, etc.

Usage - sources:
    $ python detect.py --weights yolo11n.pt --source 0                               # webcam
                                                     img.jpg                         # image
                                                     vid.mp4                         # video
                                                     screen                          # screenshot
                                                     path/                           # directory
                                                     list.txt                        # list of images
                                                     list.streams                    # list of streams
                                                     'path/*.jpg'                    # glob
                                                     'https://youtu.be/LNwODJXcvt4'  # YouTube
                                                     'rtsp://example.com/media.mp4'  # RTSP, RTMP, HTTP stream

Usage - formats:
    $ python detect.py --weights yolo11n.pt                 # PyTorch
                                 yolo11n.torchscript        # TorchScript
                                 yolo11n.onnx               # ONNX Runtime or OpenCV DNN with --dnn
                                 yolo11n_openvino_model     # OpenVINO
                                 yolo11n.engine             # TensorRT
                                 yolo11n.mlmodel            # CoreML (macOS-only)
                                 yolo11n_saved_model        # TensorFlow SavedModel
                                 yolo11n.pb                 # TensorFlow GraphDef
                                 yolo11n.tflite             # TensorFlow Lite
                                 yolo11n_edgetpu.tflite     # TensorFlow Edge TPU
                                 yolo11n_paddle_model       # PaddlePaddle
"""

import argparse
import csv
import os
import platform
import sys
from pathlib import Path
from collections import Counter

from ultralytics import YOLO
import cv2
import torch

FILE = Path(__file__).resolve()
ROOT = FILE.parents[0]  # YOLOv11 root directory
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))  # add ROOT to PATH
ROOT = Path(os.path.relpath(ROOT, Path.cwd()))  # relative

# 6类垃圾类别（根据你的模型）
CLASSES = [
    'BIODEGRADABLE',  # 0: 可降解
    'CARDBOARD',  # 1: 纸板
    'GLASS',  # 2: 玻璃
    'METAL',  # 3: 金属
    'PAPER',  # 4: 纸张
    'PLASTIC'  # 5: 塑料
]

# 中文名称
CLASSES_CN = [
    '可降解',
    '纸板',
    '玻璃',
    '金属',
    '纸张',
    '塑料'
]


def run(
        weights=ROOT / "runs/train/exp/weights/best.pt",  # model path
        source=ROOT / "data/images",  # file/dir/URL/glob/screen/0(webcam)
        imgsz=(640, 640),  # inference size (height, width)
        conf_thres=0.25,  # confidence threshold
        iou_thres=0.45,  # NMS IOU threshold
        max_det=1000,  # maximum detections per image
        device="",  # cuda device, i.e. 0 or 0,1,2,3 or cpu
        view_img=False,  # show results
        save_txt=False,  # save results to *.txt
        save_csv=False,  # save results in CSV format
        save_conf=False,  # save confidences in --save-txt labels
        save_crop=False,  # save cropped prediction boxes
        nosave=False,  # do not save images/videos
        classes=None,  # filter by class: --class 0, or --class 0 2 3
        agnostic_nms=False,  # class-agnostic NMS
        augment=False,  # augmented inference
        visualize=False,  # visualize features
        update=False,  # update all models
        project=ROOT / "runs/detect",  # save results to project/name
        name="exp",  # save results to project/name
        exist_ok=False,  # existing project/name ok, do not increment
        line_thickness=3,  # bounding box thickness (pixels)
        hide_labels=False,  # hide labels
        hide_conf=False,  # hide confidences
        half=False,  # use FP16 half-precision inference
        dnn=False,  # use OpenCV DNN for ONNX inference
        vid_stride=1,  # video frame-rate stride
):
    """
    YOLOv11 detection inference

    Returns:
        save_dir: 保存目录
        cls_indices: 检测到的类别索引列表
        cls_counts: 各类别数量列表
    """
    source = str(source)
    save_img = not nosave and not source.endswith(".txt")  # save inference images
    cls_indices = []
    cls_counts = []

    is_file = Path(source).suffix[1:] in ('.jpg', '.jpeg', '.png', '.bmp', '.mp4', '.avi')
    is_url = source.lower().startswith(("rtsp://", "rtmp://", "http://", "https://"))
    webcam = source.isnumeric() or source.endswith(".streams") or (is_url and not is_file)
    screenshot = source.lower().startswith("screen")

    if is_url and is_file:
        source = check_file(source)  # download

    # Directories
    save_dir = increment_path(Path(project) / name, exist_ok=exist_ok)  # increment run
    (save_dir / "labels" if save_txt else save_dir).mkdir(parents=True, exist_ok=True)  # make dir

    # 加载YOLOv11模型
    print(f"📁 加载YOLOv11模型: {weights}")
    model = YOLO(weights)

    # 设置设备
    if device:
        model.to(device)

    # 获取图像列表
    if os.path.isdir(source):
        image_files = []
        for ext in ['*.jpg', '*.jpeg', '*.png', '*.bmp']:
            image_files.extend(Path(source).glob(ext))
        image_files = [str(f) for f in image_files]
    elif os.path.isfile(source):
        image_files = [source]
    else:
        image_files = []

    if not image_files:
        print("❌ 未找到图像文件")
        return save_dir, cls_indices, cls_counts

    print(f"🔍 找到 {len(image_files)} 张图像")

    # 运行推理
    for img_path in image_files:
        print(f"   处理: {os.path.basename(img_path)}")

        # 推理
        results = model(img_path, conf=conf_thres, iou=iou_thres, max_det=max_det, device=device)

        # 解析结果
        if results[0].boxes is not None:
            for box in results[0].boxes:
                cls_id = int(box.cls[0].cpu().numpy())
                cls_indices.append(cls_id)

        # 保存结果图片
        if save_img:
            result_img = results[0].plot()
            save_path = save_dir / Path(img_path).name
            cv2.imwrite(str(save_path), result_img)
            print(f"      ✅ 保存结果: {save_path}")

        # 保存标签文件
        if save_txt and results[0].boxes is not None:
            label_path = save_dir / "labels" / f"{Path(img_path).stem}.txt"
            label_path.parent.mkdir(parents=True, exist_ok=True)
            with open(label_path, 'w') as f:
                for box in results[0].boxes:
                    cls_id = int(box.cls[0].cpu().numpy())
                    conf = float(box.conf[0].cpu().numpy())
                    xywh = box.xywh[0].cpu().numpy()
                    line = f"{cls_id} {xywh[0]} {xywh[1]} {xywh[2]} {xywh[3]} {conf}\n"
                    f.write(line)

        # 保存CSV文件
        if save_csv and results[0].boxes is not None:
            csv_path = save_dir / "predictions.csv"
            with open(csv_path, 'a', newline='') as f:
                writer = csv.writer(f)
                if csv_path.stat().st_size == 0:
                    writer.writerow(['image', 'class_id', 'class_name', 'confidence', 'bbox'])
                for box in results[0].boxes:
                    cls_id = int(box.cls[0].cpu().numpy())
                    conf = float(box.conf[0].cpu().numpy())
                    xywh = box.xywh[0].cpu().numpy()
                    writer.writerow([Path(img_path).name, cls_id, CLASSES[cls_id], conf, xywh.tolist()])

        # 显示结果
        if view_img:
            result_img = results[0].plot()
            cv2.imshow('YOLOv11 Detection', result_img)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    # 统计各类别数量
    if cls_indices:
        counter = Counter(cls_indices)
        cls_indices = list(counter.keys())
        cls_counts = list(counter.values())

    # 打印统计信息
    print(f"\n✅ 检测完成")
    print(f"📊 检测结果统计:")
    for idx, count in zip(cls_indices, cls_counts):
        print(f"   {CLASSES_CN[idx]}({CLASSES[idx]}): {count} 个")

    if view_img:
        cv2.destroyAllWindows()

    return save_dir, cls_indices, cls_counts


def increment_path(path, exist_ok=False, sep=''):
    """
    Increments a path by adding a number suffix if it already exists.

    Args:
        path (Path): The path to increment.
        exist_ok (bool): If True, return the path as is.
        sep (str): Separator between the path and the number.

    Returns:
        Path: The incremented path.
    """
    path = Path(path)
    if not path.exists() or exist_ok:
        return path
    suffix = path.suffix
    parent = path.parent
    name = path.stem
    i = 1
    while True:
        new_path = parent / f"{name}{sep}{i}{suffix}"
        if not new_path.exists():
            return new_path
        i += 1


def check_file(file):
    """Downloads a file from a URL if it doesn't exist locally."""
    import urllib.request
    if file.startswith(('http://', 'https://')):
        filename = Path(file).name
        if not Path(filename).exists():
            print(f"📥 下载文件: {file}")
            urllib.request.urlretrieve(file, filename)
        return filename
    return file


def parse_opt():
    """Parses command-line arguments for YOLOv11 detection."""
    parser = argparse.ArgumentParser(description='YOLOv11 Detection')
    parser.add_argument("--weights", type=str, default=str(ROOT / "runs/train/exp/weights/best.pt"),
                        help="model path")
    parser.add_argument("--source", type=str, default=str(ROOT / "data/images"),
                        help="file/dir/URL/glob/screen/0(webcam)")
    parser.add_argument("--imgsz", "--img", "--img-size", nargs="+", type=int, default=[640],
                        help="inference size h,w")
    parser.add_argument("--conf-thres", type=float, default=0.25, help="confidence threshold")
    parser.add_argument("--iou-thres", type=float, default=0.45, help="NMS IoU threshold")
    parser.add_argument("--max-det", type=int, default=1000, help="maximum detections per image")
    parser.add_argument("--device", default="", help="cuda device, i.e. 0 or 0,1,2,3 or cpu")
    parser.add_argument("--view-img", action="store_true", help="show results")
    parser.add_argument("--save-txt", action="store_true", help="save results to *.txt")
    parser.add_argument("--save-csv", action="store_true", help="save results in CSV format")
    parser.add_argument("--save-conf", action="store_true", help="save confidences in --save-txt labels")
    parser.add_argument("--save-crop", action="store_true", help="save cropped prediction boxes")
    parser.add_argument("--nosave", action="store_true", help="do not save images/videos")
    parser.add_argument("--classes", nargs="+", type=int, help="filter by class: --classes 0, or --classes 0 2 3")
    parser.add_argument("--agnostic-nms", action="store_true", help="class-agnostic NMS")
    parser.add_argument("--augment", action="store_true", help="augmented inference")
    parser.add_argument("--visualize", action="store_true", help="visualize features")
    parser.add_argument("--update", action="store_true", help="update all models")
    parser.add_argument("--project", default=str(ROOT / "runs/detect"), help="save results to project/name")
    parser.add_argument("--name", default="exp", help="save results to project/name")
    parser.add_argument("--exist-ok", action="store_true", help="existing project/name ok, do not increment")
    parser.add_argument("--line-thickness", default=2, type=int, help="bounding box thickness (pixels)")
    parser.add_argument("--hide-labels", default=False, action="store_true", help="hide labels")
    parser.add_argument("--hide-conf", default=False, action="store_true", help="hide confidences")
    parser.add_argument("--half", action="store_true", help="use FP16 half-precision inference")
    parser.add_argument("--dnn", action="store_true", help="use OpenCV DNN for ONNX inference")
    parser.add_argument("--vid-stride", type=int, default=1, help="video frame-rate stride")
    opt = parser.parse_args()
    if len(opt.imgsz) == 1:
        opt.imgsz *= 2
    print_args(vars(opt))
    return opt


def print_args(args):
    """Prints the arguments passed to the script."""
    print("📋 参数配置:")
    for k, v in args.items():
        print(f"   {k}: {v}")


def main(opt):
    """Executes YOLOv11 model inference with given options."""
    run(**vars(opt))


if __name__ == "__main__":
    opt = parse_opt()
    main(opt)