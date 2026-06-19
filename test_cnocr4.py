"""测试OCR识别"""
from cnocr import CnOcr
import os, cv2

print("加载CnOCR...")
ocr = CnOcr()
print("完成")

def preprocess_and_recognize(img_path, ocr):
    img = cv2.imread(img_path)
    if img is None:
        return ""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    large = cv2.resize(gray, (img.shape[1]*3, img.shape[0]*3))
    cv2.imwrite("processed.png", large)
    result = ocr.ocr("processed.png")
    os.remove("processed.png")
    if result:
        return "".join([item['text'] for item in result])
    return ""

out_dir = r"C:\Users\29335\Desktop\CCPD2020\yolov3_plate_detection\cropped_plates"
files = [f for f in os.listdir(out_dir) if f.endswith('.jpg')]
print(f"\n测试{len(files)}个车牌图片")

# 真实车牌
provinces = ["皖", "沪", "津", "渝", "冀", "晋", "蒙", "辽", "吉", "黑", "苏", "浙", "京", "闽", "赣", "鲁", "豫", "鄂", "湘", "粤", "桂", "琼", "川", "贵", "云", "藏", "陕", "甘", "青", "宁", "新"]
alphabets = ["A", "B", "C", "D", "E", "F", "G", "H", "J", "K", "L", "M", "N", "P", "Q", "R", "S", "T", "U", "V", "W", "X", "Y", "Z"]
ads = ["A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M", "N", "O", "P", "Q", "R", "S", "T", "U", "V", "W", "X", "Y", "Z", "0", "1", "2", "3", "4", "5", "6", "7", "8", "9"]

for f in files:
    name = f.split('.')[0]
    parts = name.split('-')
    nums = parts[4].split('_')
    true_plate = f"{provinces[int(nums[0])]}{alphabets[int(nums[1])]}{ads[int(nums[2])]}"
    for i in range(5): true_plate += ads[int(nums[3+i])]
    
    pred = preprocess_and_recognize(os.path.join(out_dir, f), ocr)
    print(f"真实: {true_plate} | 识别: {pred}")