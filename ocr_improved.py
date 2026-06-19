"""
改进版车牌OCR识别 - 使用多种预处理方法
"""

import os
import cv2
import numpy as np
from pathlib import Path
from collections import Counter
import warnings
warnings.filterwarnings('ignore')

import pytesseract
pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'


provinces = ["皖", "沪", "津", "渝", "冀", "晋", "蒙", "辽", "吉", "黑",
             "苏", "浙", "京", "闽", "赣", "鲁", "豫", "鄂", "湘", "粤",
             "桂", "琼", "川", "贵", "云", "藏", "陕", "甘", "青", "宁",
             "新", "警", "学", "O"]

alphabets = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'J', 'K',
             'L', 'M', 'N', 'P', 'Q', 'R', 'S', 'T', 'U', 'V',
             'W', 'X', 'Y', 'Z', 'O']

ads = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'J', 'K',
       'L', 'M', 'N', 'P', 'Q', 'R', 'S', 'T', 'U', 'V',
       'W', 'X', 'Y', 'Z', '0', '1', '2', '3', '4', '5',
       '6', '7', '8', '9', 'O']


def parse_true_plate(filename):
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
    from ultralytics import YOLO
    model_path = r"C:\Users\29335\Desktop\CCPD2020\yolov3_plate_detection\yolov3_plate\weights\best.pt"
    if os.path.exists(model_path):
        return YOLO(model_path)
    return YOLO('yolov3.pt')


def detect_plate(model, image_path, conf_threshold=0.25):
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


def preprocess_v1(plate_img):
    """方法1: 基础预处理"""
    if len(plate_img.shape) == 3:
        gray = cv2.cvtColor(plate_img, cv2.COLOR_BGR2GRAY)
    else:
        gray = plate_img.copy()
    
    # 调整大小增强分辨率
    h, w = gray.shape
    gray = cv2.resize(gray, (w * 4, h * 4), interpolation=cv2.INTER_CUBIC)
    
    # 高斯模糊去噪
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    
    # 自适应阈值
    binary = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY_INV, 11, 2)
    
    return binary


def preprocess_v2(plate_img):
    """方法2: 对比度增强"""
    if len(plate_img.shape) == 3:
        gray = cv2.cvtColor(plate_img, cv2.COLOR_BGR2GRAY)
    else:
        gray = plate_img.copy()
    
    h, w = gray.shape
    gray = cv2.resize(gray, (w * 6, h * 6), interpolation=cv2.INTER_LANCZOS4)
    
    # 直方图均衡化
    eq = cv2.equalizeHist(gray)
    
    # CLAHE增强
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(eq)
    
    # 二值化
    _, binary = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    return binary


def preprocess_v3(plate_img):
    """方法3: 绿色车牌专用"""
    if len(plate_img.shape) == 3:
        # 转换到HSV
        hsv = cv2.cvtColor(plate_img, cv2.COLOR_BGR2HSV)
        
        # 绿色车牌范围
        lower_green = np.array([35, 50, 50])
        upper_green = np.array([85, 255, 255])
        
        mask = cv2.inRange(hsv, lower_green, upper_green)
        
        # 形态学处理
        kernel = np.ones((3, 3), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        
        # 提取绿色区域
        result = cv2.bitwise_and(plate_img, plate_img, mask=mask)
        gray = cv2.cvtColor(result, cv2.COLOR_BGR2GRAY)
    else:
        gray = plate_img.copy()
    
    h, w = gray.shape
    gray = cv2.resize(gray, (w * 5, h * 5), interpolation=cv2.INTER_CUBIC)
    
    # 去噪
    blur = cv2.bilateralFilter(gray, 9, 75, 75)
    
    # 锐化
    kernel = np.array([[-1,-1,-1], [-1,9,-1], [-1,-1,-1]])
    sharp = cv2.filter2D(blur, -1, kernel)
    
    # 二值化
    _, binary = cv2.threshold(sharp, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    return binary


def recognize_multi_method(plate_img):
    """多种预处理方法尝试，选择最佳结果"""
    methods = [
        ("基础", preprocess_v1),
        ("增强", preprocess_v2),
        ("绿色", preprocess_v3)
    ]
    
    # 省份字符
    all_chars = set(provinces + alphabets + ads)
    
    best_result = None
    best_score = 0
    
    for name, preprocess in methods:
        try:
            processed = preprocess(plate_img.copy())
            
            # 尝试不同配置
            configs = [
                '--oem 3 --psm 7',
                '--oem 3 --psm 8',
                '--oem 3 --psm 13',
            ]
            
            for config in configs:
                text = pytesseract.image_to_string(processed, config=config)
                text = text.strip().upper().replace(' ', '')
                
                # 只保留车牌字符
                chars = [c for c in text if c in all_chars or c.isalnum()]
                result = ''.join(chars)
                
                # 评分：越接近7位越好
                score = len(result) if len(result) <= 8 else 0
                
                if score > best_score:
                    best_score = score
best_result = result[:7] if len(result) >= 7 else result
        
        except Exception as e:
            continue
    
    return best_result if best_result else "识别失败"


def calculate_metrics(results):
    total = len(results)
    if total == 0:
        return {}
    
    exact_match = sum(1 for r in results if r['ocr'] == r['true'])
    
    # 字符级准确率
    total_correct = 0
    total_chars = 0
    for r in results:
        min_len = min(len(r['ocr']), len(r['true']))
        for i in range(min_len):
            if r['ocr'][i] == r['true'][i]:
                total_correct += 1
        total_chars += len(r['true'])
    
    char_acc = total_correct / total_chars if total_chars > 0 else 0
    
    # 位置准确率
    position_acc = {i: [] for i in range(7)}
    for r in results:
        for i in range(7):
            if i < len(r['ocr']) and i < len(r['true']):
                position_acc[i].append(1 if r['ocr'][i] == r['true'][i] else 0)
    
    pos_acc = {i: sum(v)/len(v)*100 if v else 0 for i, v in position_acc.items()}
    
    # Precision, Recall, F1
    predicted = sum(len(r['ocr']) for r in results)
    correct = total_correct
    
    precision = correct / predicted if predicted > 0 else 0
    recall = correct / total_chars if total_chars > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    
    return {
        'total': total,
        'exact_match': exact_match,
        'exact_acc': exact_match / total * 100,
        'char_acc': char_acc * 100,
        'pos_acc': pos_acc,
        'precision': precision * 100,
        'recall': recall * 100,
        'f1': f1 * 100
    }


def main():
    print("=" * 70)
    print("改进版车牌OCR识别性能评估")
    print("=" * 70)
    
    print("\n加载YOLO模型...")
    model = init_yolo()
    
    datasets = [
        r"C:\Users\29335\Desktop\CCPD2020\ccpd_green\val",
        r"C:\Users\29335\Desktop\CCPD2020\ccpd_green\test"
    ]
    
    all_results = []
    
    for dataset_dir in datasets:
        if not os.path.exists(dataset_dir):
            continue
        
        print(f"\n数据集: {Path(dataset_dir).name}")
        
        image_files = list(Path(dataset_dir).glob('*.jpg'))
        print(f"总图片数: {len(image_files)}")
        
        for idx, img_file in enumerate(image_files):
            if (idx + 1) % 200 == 0:
                print(f"  进度: {idx + 1}/{len(image_files)}")
            
            true_plate = parse_true_plate(img_file.name)
            detections = detect_plate(model, str(img_file))
            
            if detections:
                img = cv2.imread(str(img_file))
                bbox = detections[0]['bbox']
                x1, y1, x2, y2 = map(int, bbox)
                plate_img = img[max(0,y1-5):min(img.shape[0],y2+5), max(0,x1-5):min(img.shape[1],x2+5)]
                
                ocr_result = recognize_multi_method(plate_img)
                
                all_results.append({
                    'true': true_plate,
                    'ocr': ocr_result
                })
    
    # 计算指标
    print(f"\n{'='*70}")
    print("总体性能评估")
    print(f"{'='*70}")
    
    m = calculate_metrics(all_results)
    
    print(f"\n📊 总体指标:")
    print(f"  总样本数: {m['total']}")
    print(f"  完全匹配准确率: {m['exact_acc']:.2f}%")
    print(f"  平均字符准确率: {m['char_acc']:.2f}%")
    
    print(f"\n📈 指标:")
    print(f"  Precision: {m['precision']:.2f}%")
    print(f"  Recall: {m['recall']:.2f}%")
    print(f"  F1 Score: {m['f1']:.2f}%")
    
    print(f"\n📍 各字符位置准确率:")
    names = ['省份', '字母', '第1位', '第2位', '第3位', '第4位', '第5位']
    for i in range(7):
        print(f"  {names[i]:<4}: {m['pos_acc'].get(i, 0):.2f}%")
    
    # 保存
    save_path = r"C:\Users\29335\Desktop\CCPD2020\yolov3_plate_detection\ocr_improved_results.txt"
    with open(save_path, 'w', encoding='utf-8') as f:
        f.write("改进版OCR评估结果\n")
        f.write(f"完全匹配准确率: {m['exact_acc']:.2f}%\n")
        f.write(f"字符准确率: {m['char_acc']:.2f}%\n")
        f.write(f"F1: {m['f1']:.2f}%\n")
    
    print(f"\n结果已保存: {save_path}")
    print("\n完成!")


if __name__ == "__main__":
    main()