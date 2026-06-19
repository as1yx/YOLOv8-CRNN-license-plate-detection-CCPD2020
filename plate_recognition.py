"""
车牌检测 + 识别系统
结合YOLOv3检测和CCPD文件名解析获取真实车牌

功能：
1. 单张图片检测识别
2. 批量检测识别
3. 验证检测准确率
"""

import os
import cv2
import numpy as np
from pathlib import Path
import warnings
import re
warnings.filterwarnings('ignore')


# 省份列表
provinces = ["皖", "沪", "津", "渝", "冀", "晋", "蒙", "辽", "吉", "黑",
             "苏", "浙", "京", "闽", "赣", "鲁", "豫", "鄂", "湘", "粤",
             "桂", "琼", "川", "贵", "云", "藏", "陕", "甘", "青", "宁",
             "新", "警", "学", "O"]

# 第二位字母
alphabets = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'J', 'K',
             'L', 'M', 'N', 'P', 'Q', 'R', 'S', 'T', 'U', 'V',
             'W', 'X', 'Y', 'Z', 'O']

# 后五位字符
ads = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'J', 'K',
       'L', 'M', 'N', 'P', 'Q', 'R', 'S', 'T', 'U', 'V',
       'W', 'X', 'Y', 'Z', '0', '1', '2', '3', '4', '5',
       '6', '7', '8', '9', 'O']


def init_yolo():
    """初始化YOLO模型"""
    try:
        from ultralytics import YOLO
        model_path = r"C:\Users\29335\Desktop\CCPD2020\yolov3_plate_detection\yolov3_plate\weights\best.pt"
        if not os.path.exists(model_path):
            print("模型文件不存在，使用预训练模型...")
            model = YOLO('yolov3.pt')
        else:
            model = YOLO(model_path)
        print("YOLO模型加载成功!")
        return model
    except Exception as e:
        print(f"YOLO模型加载失败: {e}")
        return None


def parse_ccpd_plate(filename):
    """从CCPD文件名解析真实车牌"""
    try:
        name = os.path.splitext(filename)[0]
        parts = name.split('-')
        
        if len(parts) >= 5:
            # 车牌信息在第5部分 (索引4)
            plate_info = parts[4]
            nums = plate_info.split('_')
            
            if len(nums) >= 7:
                p1 = provinces[int(nums[0])]
                p2 = alphabets[int(nums[1])]
                p3 = ads[int(nums[2])]
                p4 = ads[int(nums[3])]
                p5 = ads[int(nums[4])]
                p6 = ads[int(nums[5])]
                p7 = ads[int(nums[6])]
                return f"{p1}{p2}{p3}{p4}{p5}{p6}{p7}"
    except:
        pass
    return "未知"


def parse_ccpd_bbox(filename):
    """从CCPD文件名解析真实边界框"""
    try:
        coord_pairs = re.findall(r'(\d+)&(\d+)', filename)
        if len(coord_pairs) >= 4:
            x_coords = [int(x) for x, y in coord_pairs[:4]]
            y_coords = [int(y) for x, y in coord_pairs[:4]]
            return [min(x_coords), min(y_coords), max(x_coords), max(y_coords)]
    except:
        pass
    return None


def calculate_iou(box1, box2):
    """计算两个边界框的IoU"""
    x1_min, y1_min, x1_max, y1_max = box1
    x2_min, y2_min, x2_max, y2_max = box2
    
    inter_x_min = max(x1_min, x2_min)
    inter_y_min = max(y1_min, y2_min)
    inter_x_max = min(x1_max, x2_max)
    inter_y_max = min(y1_max, y2_max)
    
    if inter_x_max <= inter_x_min or inter_y_max <= inter_y_min:
        return 0
    
    inter_area = (inter_x_max - inter_x_min) * (inter_y_max - inter_y_min)
    box1_area = (x1_max - x1_min) * (y1_max - y1_min)
    box2_area = (x2_max - x2_min) * (y2_max - y2_min)
    union_area = box1_area + box2_area - inter_area
    
    return inter_area / union_area if union_area > 0 else 0


def detect_plate(model, image_path, conf_threshold=0.25):
    """使用YOLO检测车牌"""
    results = model(image_path, conf=conf_threshold, verbose=False)
    
    detections = []
    for result in results:
        boxes = result.boxes
        if boxes is not None and len(boxes) > 0:
            for box in boxes:
                bbox = box.xyxy[0].cpu().numpy()
                conf = float(box.conf[0])
                detections.append({
                    'bbox': bbox,
                    'confidence': conf
                })
    return detections


def save_detection_result(image_path, detections, save_dir, true_plate=None):
    """保存检测结果图片"""
    os.makedirs(save_dir, exist_ok=True)
    
    img = cv2.imread(image_path)
    if img is None:
        return None
    
    for det in detections:
        bbox = det['bbox']
        conf = det['confidence']
        x1, y1, x2, y2 = map(int, bbox)
        
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
        
        label = f"{true_plate if true_plate else 'plate'} {conf:.2f}"
        cv2.rectangle(img, (x1, y1 - 30), (x1 + 200, y1), (0, 255, 0), -1)
        cv2.putText(img, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
    
    filename = Path(image_path).name
    save_path = os.path.join(save_dir, f"result_{filename}")
    cv2.imwrite(save_path, img)
    return save_path


def main():
    """主函数"""
    print("=" * 60)
    print("车牌检测 + 识别系统")
    print("=" * 60)
    
    print("\n加载YOLO模型...")
    model = init_yolo()
    if model is None:
        print("模型加载失败，退出")
        return
    
    print("\n" + "=" * 60)
    print("功能选择:")
    print("1. 单张图片检测")
    print("2. 批量检测 (显示真实车牌)")
    print("3. 验证检测准确率 (IoU)")
    print("=" * 60)
    
    choice = input("\n请选择 (1/2/3): ").strip()
    
    results_dir = r"C:\Users\29335\Desktop\CCPD2020\yolov3_plate_detection\results_ocr"
    os.makedirs(results_dir, exist_ok=True)
    
    if choice == '1':
        image_path = input("请输入图片路径: ").strip().strip('"')
        
        true_plate = parse_ccpd_plate(Path(image_path).name)
        detections = detect_plate(model, image_path)
        
        print(f"\n检测到 {len(detections)} 个车牌:")
        for i, det in enumerate(detections):
            print(f"  车牌 {i+1}: 置信度={det['confidence']:.3f}")
        print(f"  真实车牌: {true_plate}")
        
        if detections:
            save_path = save_detection_result(image_path, detections, results_dir, true_plate)
            print(f"\n结果已保存: {save_path}")
    
    elif choice == '2':
        dataset_dir = r"C:\Users\29335\Desktop\CCPD2020\ccpd_green\val"
        image_files = list(Path(dataset_dir).glob('*.jpg'))[:20]
        
        print(f"\n批量检测 {len(image_files)} 张图片...")
        print("-" * 60)
        print(f"{'序号':<6}{'真实车牌':<12}{'置信度':<12}{'IoU':<10}")
        print("-" * 60)
        
        total_iou = 0
        for idx, img_file in enumerate(image_files):
            true_plate = parse_ccpd_plate(img_file.name)
            true_bbox = parse_ccpd_bbox(img_file.name)
            
            detections = detect_plate(model, str(img_file))
            
            if detections and true_bbox:
                det_bbox = detections[0]['bbox']
                conf = detections[0]['confidence']
                iou = calculate_iou(true_bbox, det_bbox)
                total_iou += iou
                
                print(f"{idx+1:<6}{true_plate:<12}{conf:.3f}{'':<6}{iou:.3f}")
                save_detection_result(str(img_file), detections, results_dir, true_plate)
            else:
                print(f"{idx+1:<6}{true_plate:<12}检测失败")
        
        avg_iou = total_iou / len(image_files) * 100 if image_files else 0
        print("-" * 60)
        print(f"平均IoU: {avg_iou:.2f}%")
        print(f"\n结果已保存: {results_dir}")
    
    elif choice == '3':
        dataset_dir = r"C:\Users\29335\Desktop\CCPD2020\ccpd_green\val"
        image_files = list(Path(dataset_dir).glob('*.jpg'))[:100]
        
        correct = 0
        total = len(image_files)
        total_iou = 0
        
        print(f"\n验证 {total} 张图片的检测准确率 (IoU > 0.5)...")
        
        for img_file in image_files:
            true_bbox = parse_ccpd_bbox(img_file.name)
            if true_bbox is None:
                continue
            
            detections = detect_plate(model, str(img_file))
            
            if detections:
                det_bbox = detections[0]['bbox']
                iou = calculate_iou(true_bbox, det_bbox)
                total_iou += iou
                if iou > 0.5:
                    correct += 1
        
        accuracy = correct / total * 100 if total > 0 else 0
        avg_iou = total_iou / total * 100 if total > 0 else 0
        
        print(f"\n验证结果:")
        print(f"  正确检测 (IoU>0.5): {correct}/{total}")
        print(f"  检测准确率: {accuracy:.2f}%")
        print(f"  平均IoU: {avg_iou:.2f}%")
    
    print("\n检测完成!")


if __name__ == "__main__":
    main()