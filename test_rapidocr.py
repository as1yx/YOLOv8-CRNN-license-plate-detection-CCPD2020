"""使用RapidOCR测试识别"""
from rapidocr_onnxruntime import RapidOCR
import os

print("加载RapidOCR...")
ocr = RapidOCR()
print("完成")

# 测试保存的车牌图片
files = [f for f in os.listdir('.') if f.startswith('plate_') and f.endswith('.jpg')]
print(f"找到{len(files)}个车牌图片")

for f in files:
    result = ocr(f)
    print(f"\n图片: {f}")
    if result:
        for item in result:
            print(f"  识别: {item[1]}, 置信度: {item[2]:.2f}")
    else:
        print("  未识别到文字")