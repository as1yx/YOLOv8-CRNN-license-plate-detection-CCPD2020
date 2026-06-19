"""快速测试CnOCR识别效果"""
from cnocr import CnOcr
import os

# 初始化
print("正在初始化CnOCR...")
ocr = CnOcr()
print("CnOCR初始化完成")

# 测试单张图片
test_dir = r"C:\Users\29335\Desktop\CCPD2020\ccpd_green\val"
files = [f for f in os.listdir(test_dir) if f.endswith('.jpg')][:3]

for f in files:
    img_path = os.path.join(test_dir, f)
    print(f"\n图片: {f}")
    
    # 解析真实车牌
    name = f.split('.')[0]
    parts = name.split('-')
    plate_info = parts[4]
    nums = plate_info.split('_')
    provinces = ["皖", "沪", "津", "渝", "冀", "晋", "蒙", "辽", "吉", "黑", "苏", "浙", "京", "闽", "赣", "鲁", "豫", "鄂", "湘", "粤", "桂", "琼", "川", "贵", "云", "藏", "陕", "甘", "青", "宁", "新"]
    alphabets = ["A", "B", "C", "D", "E", "F", "G", "H", "J", "K", "L", "M", "N", "P", "Q", "R", "S", "T", "U", "V", "W", "X", "Y", "Z"]
    ads = ["A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M", "N", "O", "P", "Q", "R", "S", "T", "U", "V", "W", "X", "Y", "Z", "0", "1", "2", "3", "4", "5", "6", "7", "8", "9"]
    true_plate = f"{provinces[int(nums[0])]}{alphabets[int(nums[1])]}{ads[int(nums[2])]}"
    for i in range(5):
        true_plate += ads[int(nums[3 + i])]
    
    print(f"真实车牌: {true_plate}")
    
    # OCR识别
    result = ocr.ocr(img_path)
    print(f"OCR结果: {result}")