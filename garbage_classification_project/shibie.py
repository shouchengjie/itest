# shibie.py
import os
import cv2
import warnings
from collections import Counter
from ultralytics import YOLO

warnings.filterwarnings('ignore')

# ==================== 6类垃圾 ====================
# 英文名称（模型实际使用的）
classes_en = [
    'BIODEGRADABLE',  # 0: 可降解/厨余垃圾
    'CARDBOARD',  # 1: 纸板
    'GLASS',  # 2: 玻璃
    'METAL',  # 3: 金属
    'PAPER',  # 4: 纸张
    'PLASTIC'  # 5: 塑料
]

# 中文名称（用于前端显示）
classes_cn = [
    '可降解',
    '纸板',
    '玻璃',
    '金属',
    '纸张',
    '塑料'
]

# 英文到中文的映射字典
en_to_cn = dict(zip(classes_en, classes_cn))


def get_detection(image_path):
    """
    调用YOLOv11进行垃圾识别

    Args:
        image_path: 图片文件名（例如: test.jpg）

    Returns:
        shibie_path: 识别结果图片路径
        cls_names: 识别的类别名称列表（中文）
        cls_num: 各类别数量列表
    """
    # 模型文件路径
    model_path = "model/best.pt"
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"YOLOv11模型文件不存在: {model_path}")

    # 输入图片路径
    input_path = f'static/image/up/{image_path}'
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"输入图片不存在: {input_path}")

    print(f"🔍 开始识别图片: {input_path}")
    print(f"📁 使用YOLOv11模型: {model_path}")

    try:
        # 加载YOLOv11模型
        model = YOLO(model_path)

        # 进行预测（置信度阈值0.25）
        results = model(input_path, conf=0.25)

        # 解析结果
        cls_indices = []
        cls_num = []

        if results[0].boxes is not None:
            # 获取所有检测结果
            boxes = results[0].boxes
            for box in boxes:
                cls_id = int(box.cls[0].cpu().numpy())
                cls_indices.append(cls_id)

            # 统计各类别数量
            counter = Counter(cls_indices)
            cls_indices = list(counter.keys())
            cls_num = list(counter.values())
        else:
            # 没有检测到物体
            cls_indices = []
            cls_num = []

        # 保存结果图片
        result_filename = f"result_{image_path}"
        result_dir = os.path.join('static/image/out', image_path.split('.')[0])
        result_path = os.path.join(result_dir, image_path)
        os.makedirs(result_dir, exist_ok=True)

        # 绘制检测结果到图片
        annotated_frame = results[0].plot()
        cv2.imwrite(result_path, annotated_frame)

        # 处理结果
        return process_results(result_path, cls_indices, cls_num, image_path)

    except Exception as e:
        print(f"❌ 识别失败: {e}")
        raise Exception(f"识别失败: {str(e)}")


def process_results(shibie_path, cls_indices, cls_num, image_path):
    """
    处理识别结果

    Args:
        shibie_path: 结果图片路径
        cls_indices: 类别索引列表
        cls_num: 各类别数量列表
        image_path: 原图片文件名

    Returns:
        shibie_path: 结果图片路径
        cls_names: 中文类别名称列表
        cls_num: 各类别数量列表
    """
    # 根据索引获取对应的中文类别名
    cls_names = [classes_cn[i] for i in cls_indices]

    # 构建返回路径
    result_path = f'/static/image/out/{image_path.split(".")[0]}/{image_path}'

    print(f"✅ 识别完成: {len(cls_names)} 个物体")
    for i, (name, num) in enumerate(zip(cls_names, cls_num)):
        print(f"   {i + 1}. {name}: {num} 个")

    return result_path, cls_names, cls_num