"""
车牌检测 + 对比系统
检测车牌位置 + 从文件名解析真实车牌作为对比
"""

import os
import cv2
import re
from pathlib import Path
import warnings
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


def parse_true_plate(filename):
    """从文件名解析真实车牌"""
    try:
        name = os.path.splitext(filename)[0]
        parts = name.split('-')
        if len(parts) >= 5:
            plate_info = parts[4]
            nums = plate_info.split('_')
            if len(nums) >= 7:
                return f"{provinces[int(nums[0])]}{alphabets[int(nums[1])]}{ads[int(nums[2])]}{ads[int(nums[3])]}{ads[int(nums[4])]}{ads[int(nums[5])]}{ads[int(nums[6])]}"
    except:
        pass
    return "未知"


def init_yolo():
    """初始化YOLO模型"""
    try:
        from ultralytics import YOLO
        model_path = r"C:\Users\29335\Desktop\CCPD2020\yolov3_plate_detection\yolov3_plate\weights\best.pt"
        if os.path.exists(model_path):
            model = YOLO(model_path)
        else:
            model = YOLO('yolov3.pt')
        print("[OK] YOLO模型加载成功!")
        return model
    except Exception as e:
        print(f"[错误] YOLO加载失败: {e}")
        return None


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
                detections.append({'bbox': bbox, 'confidence': conf})
    return detections


def calculate_iou(box1, box2):
    """计算IoU"""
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
    
    return inter_area / (box1_area + box2_area - inter_area)


def get_bbox_from_filename(filename):
    """从文件名解析边界框"""
    try:
        coords = re.findall(r'(\d+)&(\d+)', filename)
        if len(coords) >= 4:
            xs = [int(x) for x, y in coords[:4]]
            ys = [int(y) for x, y in coords[:4]]
            return [min(xs), min(ys), max(xs), max(ys)]
    except:
        pass
    return None


def save_result(image_path, detections, save_dir, true_plate=None):
    """保存结果图片"""
    os.makedirs(save_dir, exist_ok=True)
    
    img = cv2.imread(image_path)
    if img is None:
        return None
    
    for det in detections:
        x1, y1, x2, y2 = map(int, det['bbox'])
        conf = det['confidence']
        
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
        label = f"{true_plate if true_plate else 'plate'} {conf:.2f}"
        cv2.rectangle(img, (x1, y1-35), (x1+220, y1), (0, 255, 0), -1)
        cv2.putText(img, label, (x1, y1-12), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,0), 2)
    
    save_path = os.path.join(save_dir, f"result_{Path(image_path).name}")
    cv2.imwrite(save_path, img)
    return save_path


def main():
    print("=" * 60)
    print("车牌检测 + 识别系统")
    print("=" * 60)
    
    model = init_yolo()
    if model is None:
        return
    
    print("\n" + "=" * 60)
    print("功能:")
    print("1. 单张图片检测 (显示真实车牌)")
    print("2. 批量检测20张")
    print("3. 验证准确率 (IoU)")
    print("=" * 60)
    
    choice = input("\n请选择 (1/2/3): ").strip()
    
    results_dir = r"C:\Users\29335\Desktop\CCPD2020\yolov3_plate_detection\results_recognition"
    os.makedirs(results_dir, exist_ok=True)
    
    if choice == '1':
        image_path = input("请输入图片路径: ").strip().strip('"')
        true_plate = parse_true_plate(Path(image_path).name)
        detections = detect_plate(model, image_path)
        
        print(f"\n真实车牌: {true_plate}")
        print(f"检测到 {len(detections)} 个车牌")
        for i, det in enumerate(detections):
            print(f"  车牌{i+1}: 置信度={det['confidence']:.3f}")
        
        if detections:
            save_result(image_path, detections, results_dir, true_plate)
            print(f"结果已保存!")
    
    elif choice == '2':
        dataset_dir = r"C:\Users\29335\Desktop\CCPD2020\ccpd_green\val"
        image_files = list(Path(dataset_dir).glob('*.jpg'))[:20]
        
        print(f"\n批量检测 {len(image_files)} 张图片...")
        print("-" * 70)
        print(f"{'序号':<5}{'真实车牌':<12}{'置信度':<10}{'IoU':<10}")
        print("-" * 70)
        
        total_iou = 0
        for idx, img_file in enumerate(image_files):
            true_plate = parse_true_plate(img_file.name)
            true_bbox = get_bbox_from_filename(img_file.name)
            detections = detect_plate(model, str(img_file))
            
            if detections and true_bbox:
                iou = calculate_iou(true_bbox, detections[0]['bbox'])
                conf = detections[0]['confidence']
                total_iou += iou
                print(f"{idx+1:<5}{true_plate:<12}{conf:.3f}{'':<4}{iou:.3f}")
                save_result(str(img_file), detections, results_dir, true_plate)
            else:
                print(f"{idx+1:<5}{true_plate:<12}检测失败")
        
        print("-" * 70)
        avg_iou = total_iou / len(image_files) * 100 if image_files else 0
        print(f"平均IoU: {avg_iou:.2f}%")
        print(f"\n结果已保存: {results_dir}")
    
    elif choice == '3':
        dataset_dir = r"C:\Users\29335\Desktop\CCPD2020\ccpd_green\val"
        image_files = list(Path(dataset_dir).glob('*.jpg'))[:100]
        
        correct = 0
        total_iou = 0
        
        print(f"\n验证 {len(image_files)} 张图片...")
        
        for img_file in image_files:
            true_bbox = get_bbox_from_filename(img_file.name)
            if true_bbox is None:
                continue
            
            detections = detect_plate(model, str(img_file))
            
            if detections:
                iou = calculate_iou(true_bbox, detections[0]['bbox'])
                total_iou += iou
                if iou > 0.5:
                    correct += 1
        
        accuracy = correct / len(image_files) * 100 if image_files else 0
        avg_iou = total_iou / len(image_files) * 100 if image_files else 0
        
        print(f"\n检测准确率 (IoU>0.5): {accuracy:.2f}%")
        print(f"平均IoU: {avg_iou:.2f}%")
    
    print("\n完成!")


if __name__ == "__main__":
    main()