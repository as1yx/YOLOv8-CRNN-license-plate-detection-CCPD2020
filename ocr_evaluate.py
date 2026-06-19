"""
车牌OCR识别性能评估
在test和val数据集上全量测试，统计识别性能
"""

import os
import cv2
import re
from pathlib import Path
from collections import Counter
import warnings
warnings.filterwarnings('ignore')

import pytesseract
pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'


# 省份列表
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
    from ultralytics import YOLO
    model_path = r"C:\Users\29335\Desktop\CCPD2020\yolov3_plate_detection\yolov3_plate\weights\best.pt"
    if os.path.exists(model_path):
        return YOLO(model_path)
    return YOLO('yolov3.pt')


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


def preprocess_plate(plate_img):
    """预处理车牌图像"""
    if len(plate_img.shape) == 3:
        gray = cv2.cvtColor(plate_img, cv2.COLOR_BGR2GRAY)
    else:
        gray = plate_img.copy()
    
    h, w = gray.shape
    new_w = max(int(w * 3), 300)
    gray = cv2.resize(gray, (new_w, h * 3))
    
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    
    return binary


def recognize_plate_tesseract(plate_img):
    """使用Tesseract识别车牌"""
    try:
        processed = preprocess_plate(plate_img)
        config = '--oem 3 --psm 7 -c tessedit_char_whitelist=ABCDEFGHJKLMNPQRSTUVWXYZ0123456789皖沪津渝冀晋蒙辽吉黑苏浙京闽赣鲁豫鄂湘粤桂琼川贵云藏陕甘青宁新警学O'
        text = pytesseract.image_to_string(processed, config=config, lang='chi_sim+eng')
        text = text.strip().upper().replace(' ', '')
        
        chars = list(text)
        result = ''
        for c in chars:
            if c in '皖沪津渝冀晋蒙辽吉黑苏浙京闽赣鲁豫鄂湘粤桂琼川贵云藏陕甘青宁新警学OABCDEFGHJKLMNPQRSTUVWXYZ0123456789':
                result += c
        
        return result[:7] if len(result) >= 7 else result
    except:
        return None


def calculate_char_accuracy(pred, true):
    """计算字符级准确率"""
    if not pred or not true or len(pred) == 0 or len(true) == 0:
        return 0.0
    
    correct = 0
    min_len = min(len(pred), len(true))
    
    for i in range(min_len):
        if pred[i] == true[i]:
            correct += 1
    
    return correct / len(true)


def calculate_metrics(results):
    """计算性能指标"""
    total = len(results)
    if total == 0:
        return {}
    
    # 完全匹配
    exact_match = sum(1 for r in results if r['ocr'] == r['true'])
    
    # 字符级准确率
    char_accs = [r['char_acc'] for r in results]
    avg_char_acc = sum(char_accs) / total
    
    # 计算每个字符位置准确率
    position_accuracy = {i: [] for i in range(7)}
    for r in results:
        for i in range(7):
            if i < len(r['ocr']) and i < len(r['true']):
                position_accuracy[i].append(1 if r['ocr'][i] == r['true'][i] else 0)
    
    position_acc = {i: sum(v)/len(v)*100 if v else 0 for i, v in position_accuracy.items()}
    
    # Precision, Recall, F1 (字符级)
    total_chars = sum(len(r['true']) for r in results)
    correct_chars = sum(r['char_acc'] * len(r['true']) for r in results)
    
    precision = correct_chars / (sum(len(r['ocr']) for r in results) + 0.001) if total > 0 else 0
    recall = correct_chars / total_chars if total_chars > 0 else 0
    f1 = 2 * precision * recall / (precision + recall + 0.001)
    
    return {
        'total': total,
        'exact_match': exact_match,
        'exact_accuracy': exact_match / total * 100,
        'avg_char_accuracy': avg_char_acc * 100,
        'position_accuracy': position_acc,
        'precision': precision * 100,
        'recall': recall * 100,
        'f1': f1 * 100
    }


def main():
    print("=" * 70)
    print("车牌OCR识别性能评估")
    print("=" * 70)
    
    print("\n加载YOLO模型...")
    model = init_yolo()
    
    # 数据集目录
    datasets = [
        r"C:\Users\29335\Desktop\CCPD2020\ccpd_green\val",
        r"C:\Users\29335\Desktop\CCPD2020\ccpd_green\test"
    ]
    
    all_results = []
    
    for dataset_dir in datasets:
        if not os.path.exists(dataset_dir):
            continue
        
        print(f"\n{'='*70}")
        print(f"数据集: {Path(dataset_dir).name}")
        print(f"{'='*70}")
        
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
                
                ocr_result = recognize_plate_tesseract(plate_img)
                char_acc = calculate_char_accuracy(ocr_result, true_plate)
                
                all_results.append({
                    'true': true_plate,
                    'ocr': ocr_result if ocr_result else "",
                    'char_acc': char_acc,
                    'dataset': Path(dataset_dir).name
                })
    
    # 计算总体指标
    print(f"\n{'='*70}")
    print("总体性能评估")
    print(f"{'='*70}")
    
    metrics = calculate_metrics(all_results)
    
    print(f"\n📊 总体指标:")
    print(f"  总样本数: {metrics['total']}")
    print(f"  完全匹配: {metrics['exact_match']}/{metrics['total']}")
    print(f"  完全匹配准确率: {metrics['exact_accuracy']:.2f}%")
    print(f"  平均字符准确率: {metrics['avg_char_accuracy']:.2f}%")
    
    print(f"\n📈 字符级指标:")
    print(f"  Precision (查准率): {metrics['precision']:.2f}%")
    print(f"  Recall (召回率): {metrics['recall']:.2f}%")
    print(f"  F1 Score: {metrics['f1']:.2f}%")
    
    print(f"\n📍 各字符位置准确率:")
    position_names = ['省份', '字母', '第1位', '第2位', '第3位', '第4位', '第5位']
    for i in range(7):
        print(f"  {position_names[i]:<6}: {metrics['position_accuracy'].get(i, 0):.2f}%")
    
    # 错误分析
    print(f"\n❌ 错误分析:")
    errors = [r for r in all_results if r['ocr'] != r['true']]
    print(f"  错误样本数: {len(errors)}")
    
    if errors:
        # 统计错误类型
        common_errors = Counter()
        for r in errors[:100]:  # 只统计前100个
            if len(r['ocr']) < len(r['true']):
                common_errors['识别不全'] += 1
            elif len(r['ocr']) > len(r['true']):
                common_errors['识别多余'] += 1
            else:
                common_errors['字符错误'] += 1
        
        print(f"  错误类型分布:")
        for err_type, count in common_errors.most_common():
            print(f"    {err_type}: {count}")
    
    # 保存结果
    save_path = r"C:\Users\29335\Desktop\CCPD2020\yolov3_plate_detection\ocr_evaluation_results.txt"
    with open(save_path, 'w', encoding='utf-8') as f:
        f.write("=" * 70 + "\n")
        f.write("车牌OCR识别性能评估报告\n")
        f.write("=" * 70 + "\n\n")
        
        f.write(f"总样本数: {metrics['total']}\n")
        f.write(f"完全匹配准确率: {metrics['exact_accuracy']:.2f}%\n")
        f.write(f"平均字符准确率: {metrics['avg_char_accuracy']:.2f}%\n")
        f.write(f"F1 Score: {metrics['f1']:.2f}%\n")
        f.write(f"Precision: {metrics['precision']:.2f}%\n")
        f.write(f"Recall: {metrics['recall']:.2f}%\n\n")
        
        f.write("各字符位置准确率:\n")
        for i in range(7):
            f.write(f"  {position_names[i]}: {metrics['position_accuracy'].get(i, 0):.2f}%\n")
    
    print(f"\n结果已保存: {save_path}")
    print("\n评估完成!")


if __name__ == "__main__":
    main()