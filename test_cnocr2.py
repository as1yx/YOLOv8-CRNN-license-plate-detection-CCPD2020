"""直接使用cnocr的识别功能"""
from cnocr import CnOcr
import os, cv2

print("加载CnOCR...")
ocr = CnOcr()
print("完成")

# 先预处理车牌图片再识别
def preprocess_and_recognize(img_path, ocr):
    img = cv2.imread(img_path)
    if img is None:
        return ""
    
    # 灰度化并放大
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    large = cv2.resize(gray, (img.shape[1]*3, img.shape[0]*3))
    
    # 保存处理后的图片
    cv2.imwrite("processed.png", large)
    
    # 识别
    result = ocr.ocr("processed.png")
    os.remove("processed.png")
    
    if result:
        return "".join([item['text'] for item in result])
    return ""

files = [f for f in os.listdir('.') if f.startswith('plate_') and f.endswith('.jpg')]
print(f"\n测试{len(files)}个车牌图片")

for f in files:
    pred = preprocess_and_recognize(f, ocr)
    print(f"{f}: {pred}")