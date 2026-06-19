"""
完整的车牌识别流程
YOLO检测 + OCR识别 + 性能评估
"""
import os
import cv2
import re
from ultralytics import YOLO
from cnocr import CnOcr
from tqdm import tqdm

# 车牌字符映射
provinces = ["皖", "沪", "津", "渝", "冀", "晋", "蒙", "辽", "吉", "黑", "苏", "浙", "京", "闽", "赣", "鲁", "豫", "鄂", "湘", "粤", "桂", "琼", "川", "贵", "云", "藏", "陕", "甘", "青", "宁", "新"]
alphabets = ["A", "B", "C", "D", "E", "F", "G", "H", "J", "K", "L", "M", "N", "P", "Q", "R", "S", "T", "U", "V", "W", "X", "Y", "Z"]
ads = ["A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M", "N", "O", "P", "Q", "R", "S", "T", "U", "V", "W", "X", "Y", "Z", "0", "1", "2", "3", "4", "5", "6", "7", "8", "9"]

def parse_true_plate(filename):
    """从文件名解析真实车牌"""
    try:
        name = os.path.basename(filename).split('.')[0]
        parts = name.split('-')
        if len(parts) < 5:
            return None
        plate_info = parts[4]
        nums = plate_info.split('_')
        if len(nums) < 7:
            return None
        plate = f"{provinces[int(nums[0])]}{alphabets[int(nums[1])]}{ads[int(nums[2])]}"
        for i in range(5):
            plate += ads[int(nums[3 + i])]
        return plate
    except:
        return None

def preprocess_plate(img):
    """预处理车牌图像"""
    # 灰度化
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # 高斯模糊
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    
    # 自适应阈值
    thresh = cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                    cv2.THRESH_BINARY_INV, 11, 2)
    
    # 调整大小
    resized = cv2.resize(thresh, (img.shape[1] * 2, img.shape[0] * 2))
    
    return resized

def recognize_plate(ocr, plate_img):
    """识别车牌文字"""
    try:
        # 预处理
        processed = preprocess_plate(plate_img)
        
        # 保存临时图片
        temp_path = "temp_plate.png"
        cv2.imwrite(temp_path, processed)
        
        # OCR识别
        result = ocr.ocr(temp_path)
        
        # 删除临时文件
        if os.path.exists(temp_path):
            os.remove(temp_path)
        
        if result:
            texts = []
            for item in result:
                texts.append(item['text'])
            return "".join(texts)
    except Exception as e:
        pass
    return ""

def clean_plate_text(text):
    """清理识别结果"""
    if text is None:
        return ""
    text = str(text).upper()
    text = re.sub(r'[^皖沪津渝冀晋蒙辽吉黑苏浙京闽赣鲁豫鄂湘粤桂琼川贵云藏陕甘青宁新ABCDEFGHJKLMNPQRSTUVWXYZ0123456789]', '', text)
    return text

def evaluate_dataset(yolo_model, ocr, image_dir, max_images=None):
    """评估数据集"""
    image_files = []
    for f in os.listdir(image_dir):
        if f.endswith(('.jpg', '.png', '.JPG', '.PNG')):
            image_files.append(os.path.join(image_dir, f))
    
    if max_images:
        image_files = image_files[:max_images]
    
    print(f"评估目录: {image_dir}")
    print(f"图片数量: {len(image_files)}")
    
    results = {
        'total': 0,
        'detected': 0,
        'exact_match': 0,
        'char_correct': 0,
        'char_total': 0,
        'tp': 0, 'fp': 0, 'fn': 0
    }
    
    for img_path in tqdm(image_files, desc="识别中"):
        true_plate = parse_true_plate(img_path)
        if true_plate is None:
            continue
        
        results['total'] += 1
        
        # 读取图像
        img = cv2.imread(img_path)
        if img is None:
            continue
        
        # YOLO检测
        results_det = yolo_model(img, conf=0.5)[0]
        
        if len(results_det.boxes) == 0:
            continue
        
        results['detected'] += 1
        
        # 取最大检测框
        box = results_det.boxes[0]
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        
        # 裁剪车牌区域 (稍微扩大一点)
        padding = 5
        y1 = max(0, y1 - padding)
        y2 = min(img.shape[0], y2 + padding)
        x1 = max(0, x1 - padding)
        x2 = min(img.shape[1], x2 + padding)
        
        plate_img = img[y1:y2, x1:x2]
        
        # OCR识别
        pred_plate = recognize_plate(ocr, plate_img)
        pred_clean = clean_plate_text(pred_plate)
        true_clean = clean_plate_text(true_plate)
        
        # 完全匹配
        if true_clean == pred_clean:
            results['exact_match'] += 1
        
        # 字符级准确率
        min_len = min(len(true_clean), len(pred_clean))
        for i in range(min_len):
            if true_clean[i] == pred_clean[i]:
                results['char_correct'] += 1
        results['char_total'] += len(true_clean)
        
        # TP/FP/FN
        matched = sum(1 for ch in pred_clean if ch in true_clean)
        results['tp'] += matched
        results['fp'] += len(pred_clean) - matched
        results['fn'] += len(true_clean) - matched
    
    return results

def print_results(results, name):
    """打印结果"""
    print(f"\n{'='*50}")
    print(f"{name} 评估结果")
    print(f"{'='*50}")
    print(f"总样本数: {results['total']}")
    print(f"检测到车牌: {results['detected']} ({results['detected']/results['total']*100:.1f}%)")
    print(f"完全匹配: {results['exact_match']} ({results['exact_match']/results['total']*100:.1f}%)")
    
    if results['char_total'] > 0:
        print(f"字符准确率: {results['char_correct']/results['char_total']*100:.2f}%")
    
    p = results['tp'] / (results['tp'] + results['fp']) if (results['tp'] + results['fp']) > 0 else 0
    r = results['tp'] / (results['tp'] + results['fn']) if (results['tp'] + results['fn']) > 0 else 0
    f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0
    
    print(f"精确率: {p*100:.2f}%")
    print(f"召回率: {r*100:.2f}%")
    print(f"F1分数: {f1*100:.2f}%")
    print(f"{'='*50}\n")
    
    return {'exact': results['exact_match']/results['total']*100, 'f1': f1*100, 'p': p*100, 'r': r*100}

def main():
    base_dir = r"C:\Users\29335\Desktop\CCPD2020\ccpd_green"
    
    print("正在加载模型...")
    # 加载YOLO模型
    yolo_model = YOLO(r"C:\Users\29335\Desktop\CCPD2020\yolov3_plate_detection\yolov3_plate\weights\best.pt")
    
    # 加载OCR模型
    ocr = CnOcr()
    print("模型加载完成")
    
    # 评估验证集
    val_dir = os.path.join(base_dir, "val")
    if os.path.exists(val_dir):
        val_results = evaluate_dataset(yolo_model, ocr, val_dir)
        val_stats = print_results(val_results, "验证集")
    
    # 评估测试集
    test_dir = os.path.join(base_dir, "test")
    if os.path.exists(test_dir):
        test_results = evaluate_dataset(yolo_model, ocr, test_dir)
        test_stats = print_results(test_results, "测试集")

if __name__ == "__main__":
    main()