"""
车牌检测 + Tesseract OCR识别系统
"""

import os
import cv2
import re
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

import pytesseract

# 设置Tesseract路径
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


def preprocess_plate(plate_img):
    """预处理车牌图像"""
    # 转灰度
    if len(plate_img.shape) == 3:
        gray = cv2.cvtColor(plate_img, cv2.COLOR_BGR2GRAY)
    else:
        gray = plate_img.copy()
    
    # 调整大小
    h, w = gray.shape
    new_w = max(int(w * 3), 300)
    gray = cv2.resize(gray, (new_w, h * 3))
    
    # 二值化
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    # 去噪
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    
    return binary


def recognize_plate_tesseract(plate_img):
    """使用Tesseract识别车牌"""
    try:
        processed = preprocess_plate(plate_img)
        
        # Tesseract配置：英文+数字，使用PSM单行模式
        config = '--oem 3 --psm 7 -c tessedit_char_whitelist=ABCDEFGHJKLMNPQRSTUVWXYZ0123456789皖沪津渝冀晋蒙辽吉黑苏浙京闽赣鲁豫鄂湘粤桂琼川贵云藏陕甘青宁新警学O'
        
        text = pytesseract.image_to_string(processed, config=config, lang='chi_sim+eng')
        
        # 清理结果
        text = text.strip().upper().replace(' ', '')
        
        # 只保留车牌格式的字符
        chars = list(text)
        result = ''
        for c in chars:
            if c in '皖沪津渝冀晋蒙辽吉黑苏浙京闽赣鲁豫鄂湘粤桂琼川贵云藏陕甘青宁新警学OABCDEFGHJKLMNPQRSTUVWXYZ0123456789':
                result += c
        
        return result if len(result) >= 7 else text[:7] if len(text) >= 7 else text
        
    except Exception as e:
        print(f"识别错误: {e}")
        return None


def save_result(image_path, detections, save_dir, plate_text=None, true_plate=None):
    """保存结果图片"""
    os.makedirs(save_dir, exist_ok=True)
    
    img = cv2.imread(image_path)
    if img is None:
        return None
    
    for det in detections:
        x1, y1, x2, y2 = map(int, det['bbox'])
        conf = det['confidence']
        
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
        
        if plate_text:
            label = f"OCR:{plate_text}"
        elif true_plate:
            label = f"真实:{true_plate}"
        else:
            label = f"plate {conf:.2f}"
        
        label = f"{label} ({conf:.2f})"
        cv2.rectangle(img, (x1, y1-35), (x1+280, y1), (0, 255, 0), -1)
        cv2.putText(img, label, (x1, y1-12), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,0), 2)
    
    save_path = os.path.join(save_dir, f"ocr_{Path(image_path).name}")
    cv2.imwrite(save_path, img)
    return save_path


def main():
    print("=" * 60)
    print("车牌检测 + Tesseract OCR识别")
    print("=" * 60)
    
    model = init_yolo()
    if model is None:
        return
    
    print("\n" + "=" * 60)
    print("功能:")
    print("1. 单张图片检测识别")
    print("2. 批量检测10张 + 对比真实车牌")
    print("=" * 60)
    
    choice = input("\n请选择 (1/2): ").strip()
    
    results_dir = r"C:\Users\29335\Desktop\CCPD2020\yolov3_plate_detection\results_ocr"
    os.makedirs(results_dir, exist_ok=True)
    
    if choice == '1':
        image_path = input("请输入图片路径: ").strip().strip('"')
        true_plate = parse_true_plate(Path(image_path).name)
        
        print("\n[1/3] 检测车牌位置...")
        detections = detect_plate(model, image_path)
        print(f"检测到 {len(detections)} 个车牌")
        
        if detections:
            print("\n[2/3] 识别车牌文字...")
            img = cv2.imread(image_path)
            bbox = detections[0]['bbox']
            x1, y1, x2, y2 = map(int, bbox)
            plate_img = img[max(0,y1-5):min(img.shape[0],y2+5), max(0,x1-5):min(img.shape[1],x2+5)]
            
            plate_text = recognize_plate_tesseract(plate_img)
            
            print("\n[3/3] 保存结果...")
            print(f"\n真实车牌: {true_plate}")
            print(f"OCR识别: {plate_text}")
            print(f"置信度: {detections[0]['confidence']:.3f}")
            
            save_result(image_path, detections, results_dir, plate_text, true_plate)
            print(f"结果已保存: {results_dir}")
    
    elif choice == '2':
        dataset_dir = r"C:\Users\29335\Desktop\CCPD2020\ccpd_green\val"
        image_files = list(Path(dataset_dir).glob('*.jpg'))[:10]
        
        print(f"\n批量检测 {len(image_files)} 张图片...")
        print("-" * 70)
        print(f"{'序号':<5}{'真实车牌':<12}{'OCR识别':<15}{'置信度':<10}")
        print("-" * 70)
        
        for idx, img_file in enumerate(image_files):
            true_plate = parse_true_plate(img_file.name)
            detections = detect_plate(model, str(img_file))
            
            if detections:
                img = cv2.imread(str(img_file))
                bbox = detections[0]['bbox']
                x1, y1, x2, y2 = map(int, bbox)
                plate_img = img[max(0,y1-5):min(img.shape[0],y2+5), max(0,x1-5):min(img.shape[1],x2+5)]
                
                plate_text = recognize_plate_tesseract(plate_img)
                conf = detections[0]['confidence']
                
                match = "✓" if plate_text == true_plate else "✗"
                print(f"{idx+1:<5}{true_plate:<12}{plate_text:<15}{conf:.3f} {match}")
                
                save_result(str(img_file), detections, results_dir, plate_text, true_plate)
            else:
                print(f"{idx+1:<5}{true_plate:<12}检测失败")
        
        print("-" * 70)
        print(f"结果已保存: {results_dir}")
    
    print("\n完成!")


if __name__ == "__main__":
    main()