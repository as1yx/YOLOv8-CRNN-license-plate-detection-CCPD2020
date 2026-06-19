"""测试PaddleOCR识别效果"""
from paddleocr import PaddleOCR
import os

# 初始化
ocr = PaddleOCR(use_textline_orientation=True, lang='ch')
print("PaddleOCR初始化完成")

# 测试单张图片
test_dir = r"C:\Users\29335\Desktop\CCPD2020\ccpd_green\val"
files = [f for f in os.listdir(test_dir) if f.endswith('.jpg')][:5]

for f in files:
    img_path = os.path.join(test_dir, f)
    print(f"\n图片: {f}")
    print(f"真实车牌(从文件名): {f.split('-')[4].split('_')[0:3]}")
    
    result = ocr.ocr(img_path)
    print(f"OCR结果: {result}")
    
    if result and result[0]:
        for line in result[0]:
            print(f"  检测框: {line[0]}")
            print(f"  文本: {line[1]}")