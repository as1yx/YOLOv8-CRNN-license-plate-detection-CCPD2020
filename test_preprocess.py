"""多种预处理方法测试"""
from cnocr import CnOcr
import os, cv2
import numpy as np

print("加载CnOCR...")
ocr = CnOcr()

out_dir = r"C:\Users\29335\Desktop\CCPD2020\yolov3_plate_detection\cropped_plates"
files = [f for f in os.listdir(out_dir) if f.endswith('.jpg')][:1]

for f in files:
    img = cv2.imread(os.path.join(out_dir, f))
    print(f"原始图片尺寸: {img.shape}")
    
    # 方法1: 放大4倍
    m1 = cv2.resize(img, (img.shape[1]*4, img.shape[0]*4))
    cv2.imwrite(f"m1_{f}", m1)
    r1 = ocr.ocr(f"m1_{f}")
    print(f"方法1(放大4倍): {r1}")
    os.remove(f"m1_{f}")
    
    # 方法2: 灰度+放大
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    m2 = cv2.resize(gray, (gray.shape[1]*4, gray.shape[0]*4))
    cv2.imwrite(f"m2_{f}", m2)
    r2 = ocr.ocr(f"m2_{f}")
    print(f"方法2(灰度放大): {r2}")
    os.remove(f"m2_{f}")
    
    # 方法3: 二值化+放大
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV+cv2.THRESH_OTSU)
    m3 = cv2.resize(binary, (binary.shape[1]*4, binary.shape[0]*4))
    cv2.imwrite(f"m3_{f}", m3)
    r3 = ocr.ocr(f"m3_{f}")
    print(f"方法3(二值化放大): {r3}")
    os.remove(f"m3_{f}")
    
    # 方法4: 增强对比度+放大
    equ = cv2.equalizeHist(gray)
    m4 = cv2.resize(equ, (equ.shape[1]*4, equ.shape[0]*4))
    cv2.imwrite(f"m4_{f}", m4)
    r4 = ocr.ocr(f"m4_{f}")
    print(f"方法4(直方图均衡): {r4}")
    os.remove(f"m4_{f}")
    
    # 方法5: 大幅放大8倍
    m5 = cv2.resize(gray, (gray.shape[1]*8, gray.shape[0]*8))
    cv2.imwrite(f"m5_{f}", m5)
    r5 = ocr.ocr(f"m5_{f}")
    print(f"方法5(放大8倍): {r5}")
    os.remove(f"m5_{f}")