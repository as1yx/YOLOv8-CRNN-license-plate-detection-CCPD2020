"""
YOLOv3 车牌检测推理脚本
支持单张图片推理和批量推理
"""

import os
import cv2
import torch
import numpy as np
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')


def load_model(model_path):
    """加载训练好的模型"""
    try:
        from ultralytics import YOLO
        model = YOLO(model_path)
        print(f"模型加载成功: {model_path}")
        return model
    except Exception as e:
        print(f"模型加载失败: {e}")
        return None


def detect_single_image(model, image_path, conf_threshold=0.25, save_result=True, save_dir=None):
    """
    对单张图片进行车牌检测
    
    Args:
        model: YOLO模型
        image_path: 图片路径
        conf_threshold: 置信度阈值
        save_result: 是否保存结果
        save_dir: 结果保存目录
    
    Returns:
        检测结果列表 [(bbox, conf, cls), ...]
    """
    results = model(image_path, conf=conf_threshold, verbose=False)
    
    detections = []
    for result in results:
        boxes = result.boxes
        if boxes is not None and len(boxes) > 0:
            for box in boxes:
                bbox = box.xyxy[0].cpu().numpy()  # [x1, y1, x2, y2]
                conf = float(box.conf[0])
                cls = int(box.cls[0])
                detections.append({
                    'bbox': bbox,
                    'confidence': conf,
                    'class': cls,
                    'class_name': 'plate'
                })
    
    if save_result and save_dir:
        save_prediction(image_path, detections, save_dir)
    
    return detections


def save_prediction(image_path, detections, save_dir):
    """保存检测结果图片"""
    os.makedirs(save_dir, exist_ok=True)
    
    # 读取原图
    img = cv2.imread(image_path)
    if img is None:
        print(f"无法读取图片: {image_path}")
        return
    
    # 绘制检测框
    for det in detections:
        bbox = det['bbox']
        conf = det['confidence']
        
        x1, y1, x2, y2 = map(int, bbox)
        
        # 绘制边界框
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
        
        # 绘制标签
        label = f"plate: {conf:.2f}"
        label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(img, (x1, y1 - label_size[1] - 10), 
                     (x1 + label_size[0], y1), (0, 255, 0), -1)
        cv2.putText(img, label, (x1, y1 - 5),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    
    # 保存结果
    filename = Path(image_path).name
    save_path = os.path.join(save_dir, f"result_{filename}")
    cv2.imwrite(save_path, img)
    print(f"结果已保存: {save_path}")


def detect_batch(model, image_dir, conf_threshold=0.25, save_result=True, save_dir=None):
    """
    批量检测一个目录下的所有图片
    
    Args:
        model: YOLO模型
        image_dir: 图片目录
        conf_threshold: 置信度阈值
        save_result: 是否保存结果
        save_dir: 结果保存目录
    
    Returns:
        所有检测结果
    """
    image_dir = Path(image_dir)
    image_files = list(image_dir.glob('*.jpg')) + list(image_dir.glob('*.png'))
    
    print(f"找到 {len(image_files)} 张图片")
    
    all_detections = {}
    for idx, image_path in enumerate(image_files):
        if (idx + 1) % 100 == 0:
            print(f"进度: {idx + 1}/{len(image_files)}")
        
        detections = detect_single_image(
            model, str(image_path), 
            conf_threshold=conf_threshold,
            save_result=save_result,
            save_dir=save_dir
        )
        all_detections[str(image_path)] = detections
    
    return all_detections


def detect_video(model, video_path, conf_threshold=0.25, save_result=True, output_path=None):
    """
    对视频进行车牌检测
    
    Args:
        model: YOLO模型
        video_path: 视频路径
        conf_threshold: 置信度阈值
        save_result: 是否保存结果
        output_path: 输出视频路径
    """
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        print(f"无法打开视频: {video_path}")
        return
    
    # 获取视频信息
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    print(f"视频信息: {width}x{height}, {fps}fps, 共{total_frames}帧")
    
    # 创建输出视频 writer
    writer = None
    if save_result:
        if output_path is None:
            output_path = str(Path(video_path).with_name('result_' + Path(video_path).name))
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        print(f"输出视频: {output_path}")
    
    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        frame_idx += 1
        if frame_idx % 30 == 0:
            print(f"处理帧: {frame_idx}/{total_frames}")
        
        # 检测
        results = model(frame, conf=conf_threshold, verbose=False)
        
        # 绘制结果
        for result in results:
            boxes = result.boxes
            if boxes is not None and len(boxes) > 0:
                for box in boxes:
                    bbox = box.xyxy[0].cpu().numpy()
                    conf = float(box.conf[0])
                    
                    x1, y1, x2, y2 = map(int, bbox)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(frame, f"plate: {conf:.2f}", (x1, y1 - 10),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        
        if writer:
            writer.write(frame)
        
        # 显示 (可选，取消注释以显示实时检测)
        # cv2.imshow('Detection', frame)
        # if cv2.waitKey(1) & 0xFF == ord('q'):
        #     break
    
    cap.release()
    if writer:
        writer.release()
    
    print(f"视频检测完成，共处理 {frame_idx} 帧")
    if output_path:
        print(f"结果已保存: {output_path}")


def calculate_metrics(predictions, ground_truths):
    """
    计算检测指标 (用于评估)
    
    Args:
        predictions: 预测结果列表 [(x1, y1, x2, y2, conf), ...]
        ground_truths: 真实标注列表 [(x1, y1, x2, y2), ...]
    
    Returns:
        precision, recall, f1_score
    """
    if len(predictions) == 0:
        return 0, 0, 0
    if len(ground_truths) == 0:
        return 0, 0, 0
    
    iou_threshold = 0.5
    true_positives = 0
    false_positives = 0
    false_negatives = 0
    
    matched_gts = set()
    
    for pred in predictions:
        pred_box = pred[:4]
        matched = False
        
        for gt_idx, gt_box in enumerate(ground_truths):
            if gt_idx in matched_gts:
                continue
            
            iou = calculate_iou(pred_box, gt_box)
            if iou >= iou_threshold:
                true_positives += 1
                matched_gts.add(gt_idx)
                matched = True
                break
        
        if not matched:
            false_positives += 1
    
    false_negatives = len(ground_truths) - len(matched_gts)
    
    precision = true_positives / (true_positives + false_positives) if (true_positives + false_positives) > 0 else 0
    recall = true_positives / (true_positives + false_negatives) if (true_positives + false_negatives) > 0 else 0
    f1_score = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    
    return precision, recall, f1_score


def calculate_iou(box1, box2):
    """计算两个边界框的IoU"""
    x1_min, y1_min, x1_max, y1_max = box1
    x2_min, y2_min, x2_max, y2_max = box2
    
    # 计算交集
    inter_x_min = max(x1_min, x2_min)
    inter_y_min = max(y1_min, y2_min)
    inter_x_max = min(x1_max, x2_max)
    inter_y_max = min(y1_max, y2_max)
    
    if inter_x_max <= inter_x_min or inter_y_max <= inter_y_min:
        return 0
    
    inter_area = (inter_x_max - inter_x_min) * (inter_y_max - inter_y_min)
    
    # 计算各自面积
    box1_area = (x1_max - x1_min) * (y1_max - y1_min)
    box2_area = (x2_max - x2_min) * (y2_max - y2_min)
    
    # 计算并集
    union_area = box1_area + box2_area - inter_area
    
    return inter_area / union_area if union_area > 0 else 0


def main():
    """主函数"""
    # 模型路径
    model_path = r"C:\Users\29335\Desktop\CCPD2020\yolov3_plate_detection\yolov3_plate\weights\best.pt"
    
    # 如果没有训练好的模型，使用预训练模型
    if not os.path.exists(model_path):
        print("未找到训练好的模型，将下载预训练的YOLOv3模型...")
        from ultralytics import YOLO
        model = YOLO('yolov3.pt')
    else:
        model = load_model(model_path)
    
    if model is None:
        print("模型加载失败")
        return
    
    print("=" * 50)
    print("YOLOv3 车牌检测演示")
    print("=" * 50)
    print("1. 单张图片检测")
    print("2. 批量检测")
    print("3. 视频检测")
    
    choice = input("请选择功能 (1/2/3): ").strip()
    
    if choice == '1':
        image_path = input("请输入图片路径: ").strip().strip('"')
        save_dir = r"C:\Users\29335\Desktop\CCPD2020\yolov3_plate_detection\results"
        
        detections = detect_single_image(model, image_path, save_result=True, save_dir=save_dir)
        print(f"\n检测到 {len(detections)} 个车牌")
        for i, det in enumerate(detections):
            print(f"  车牌 {i+1}: 置信度={det['confidence']:.3f}, 位置={det['bbox']}")
    
    elif choice == '2':
        image_dir = input("请输入图片目录: ").strip().strip('"')
        save_dir = r"C:\Users\29335\Desktop\CCPD2020\yolov3_plate_detection\results"
        
        results = detect_batch(model, image_dir, save_result=True, save_dir=save_dir)
        total_plates = sum(len(dets) for dets in results.values())
        print(f"\n检测完成: 共检测到 {total_plates} 个车牌")
    
    elif choice == '3':
        video_path = input("请输入视频路径: ").strip().strip('"')
        output_path = r"C:\Users\29335\Desktop\CCPD2020\yolov3_plate_detection\results\result_video.mp4"
        
        detect_video(model, video_path, save_result=True, output_path=output_path)
    
    print("\n检测完成!")


if __name__ == "__main__":
    main()