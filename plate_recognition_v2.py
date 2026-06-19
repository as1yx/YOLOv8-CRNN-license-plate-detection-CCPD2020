"""
车牌检测 + OCR识别系统 (使用PaddleOCR)
检测车牌位置 + 识别车牌文字
"""

import os
import cv2
import numpy as np
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')


def init_yolo():
    """初始化YOLO模型"""
    try:
        from ultralytics import YOLO
        model_path = r"C:\Users\29335\Desktop\CCPD2020\yolov3_plate_detection\yolov3_plate\weights\best.pt"
        if os.path.exists(model_path):
            model = YOLO(model_path)
        else:
            model = YOLO('yolov3.pt')
        print("[YOLO] 模型加载成功!")
        return model
    except Exception as e:
        print(f"[YOLO] 加载失败: {e}")
        return None


def init_ocr():
    """初始化PaddleOCR"""
    try:
        from paddleocr import PaddleOCR
        print("[OCR] 初始化PaddleOCR...")
        ocr = PaddleOCR(use_angle_cls=True, lang='ch', use_gpu=True, show_log=False)
        print("[OCR] PaddleOCR加载成功!")
        return ocr, 'paddle'
    except ImportError:
        print("[OCR] PaddleOCR未安装，尝试EasyOCR...")
    except Exception as e:
        print(f"[OCR] PaddleOCR加载失败: {e}")
    
    # 备用: 尝试EasyOCR
    try:
        import easyocr
        print("[OCR] 初始化EasyOCR...")
        ocr = easyocr.Reader(['ch_sim', 'en'], gpu=True)
        print("[OCR] EasyOCR加载成功!")
        return ocr, 'easyocr'
    except Exception as e:
        print(f"[OCR] EasyOCR也失败: {e}")
    
    return None, None


def detect_plate(model, image_path, conf_threshold=0.25):
    """使用YOLO检测车牌位置"""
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


def recognize_plate_paddleocr(ocr, plate_img):
    """使用PaddleOCR识别车牌"""
    try:
        result = ocr.ocr(plate_img, cls=True)
        if result and result[0]:
            texts = []
            for line in result[0]:
                if line[1]:
                    texts.append(line[1][0])
            return ''.join(texts)
    except Exception as e:
        pass
    return None


def recognize_plate_easyocr(ocr, plate_img):
    """使用EasyOCR识别车牌"""
    try:
        results = ocr.readtext(plate_img)
        if results:
            text = ''
            for _, char, _ in results:
                text += char
            return text.replace(' ', '')
    except Exception as e:
        pass
    return None


def recognize_plate(ocr, ocr_type, plate_img):
    """识别车牌文字"""
    if ocr is None or ocr_type is None:
        return "OCR未安装"
    
    # 预处理车牌图像
    h, w = plate_img.shape[:2]
    
    # 确保车牌区域足够大
    if h < 30 or w < 60:
        plate_img = cv2.resize(plate_img, (max(w, 120), max(h, 40)))
    
    if ocr_type == 'paddle':
        return recognize_plate_paddleocr(ocr, plate_img)
    elif ocr_type == 'easyocr':
        return recognize_plate_easyocr(ocr, plate_img)
    
    return None


def save_result(image_path, detections, save_dir, plate_text=None):
    """保存带标注的结果图片"""
    os.makedirs(save_dir, exist_ok=True)
    
    img = cv2.imread(image_path)
    if img is None:
        return None
    
    for det in detections:
        bbox = det['bbox']
        conf = det['confidence']
        x1, y1, x2, y2 = map(int, bbox)
        
        # 扩大边界框
        x1 = max(0, x1 - 5)
        y1 = max(0, y1 - 5)
        x2 = min(img.shape[1], x2 + 5)
        y2 = min(img.shape[0], y2 + 5)
        
        # 绘制边界框
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
        
        # 显示车牌文字
        label = f"{plate_text if plate_text else 'plate'} {conf:.2f}"
        cv2.rectangle(img, (x1, y1 - 35), (x1 + 250, y1), (0, 255, 0), -1)
        cv2.putText(img, label, (x1, y1 - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
    
    filename = Path(image_path).name
    save_path = os.path.join(save_dir, f"ocr_{filename}")
    cv2.imwrite(save_path, img)
    return save_path


def main():
    print("=" * 60)
    print("车牌检测 + OCR识别系统")
    print("=" * 60)
    
    print("\n加载模型...")
    model = init_yolo()
    ocr, ocr_type = init_ocr()
    
    if model is None:
        return
    
    print("\n" + "=" * 60)
    print("功能:")
    print("1. 单张图片检测识别")
    print("2. 批量检测识别")
    print("=" * 60)
    
    choice = input("\n请选择 (1/2): ").strip()
    
    results_dir = r"C:\Users\29335\Desktop\CCPD2020\yolov3_plate_detection\results_ocr"
    os.makedirs(results_dir, exist_ok=True)
    
    if choice == '1':
        image_path = input("请输入图片路径: ").strip().strip('"')
        
        print("\n[1/2] 检测车牌位置...")
        detections = detect_plate(model, image_path)
        print(f"检测到 {len(detections)} 个车牌")
        
        if detections:
            print("\n[2/2] 识别车牌文字...")
            img = cv2.imread(image_path)
            bbox = detections[0]['bbox']
            x1, y1, x2, y2 = map(int, bbox)
            x1, y1 = max(0, x1-5), max(0, y1-5)
            x2, y2 = min(img.shape[1], x2+5), min(img.shape[0], y2+5)
            plate_img = img[y1:y2, x1:x2]
            
            plate_text = recognize_plate(ocr, ocr_type, plate_img)
            
            print(f"\n识别结果: {plate_text}")
            print(f"置信度: {detections[0]['confidence']:.3f}")
            
            save_path = save_result(image_path, detections, results_dir, plate_text)
            print(f"结果已保存: {save_path}")
    
    elif choice == '2':
        dataset_dir = r"C:\Users\29335\Desktop\CCPD2020\ccpd_green\val"
        image_files = list(Path(dataset_dir).glob('*.jpg'))[:20]
        
        print(f"\n批量检测 {len(image_files)} 张图片...")
        print("-" * 60)
        
        for idx, img_file in enumerate(image_files):
            detections = detect_plate(model, str(img_file))
            
            if detections:
                img = cv2.imread(str(img_file))
                bbox = detections[0]['bbox']
                x1, y1, x2, y2 = map(int, bbox)
                plate_img = img[max(0,y1-5):min(img.shape[0],y2+5), max(0,x1-5):min(img.shape[1],x2+5)]
                
                plate_text = recognize_plate(ocr, ocr_type, plate_img)
                conf = detections[0]['confidence']
                
                print(f"[{idx+1:2d}] 识别: {plate_text:<12} 置信度: {conf:.3f}")
                
                save_result(str(img_file), detections, results_dir, plate_text)
        
        print("-" * 60)
        print(f"结果已保存: {results_dir}")
    
    print("\n完成!")


if __name__ == "__main__":
    main()