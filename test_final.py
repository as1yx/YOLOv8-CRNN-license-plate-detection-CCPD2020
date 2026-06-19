"""极简测试"""
import os, cv2, re
from ultralytics import YOLO
from cnocr import CnOcr

provinces = ["皖", "沪", "津", "渝", "冀", "晋", "蒙", "辽", "吉", "黑", "苏", "浙", "京", "闽", "赣", "鲁", "豫", "鄂", "湘", "粤", "桂", "琼", "川", "贵", "云", "藏", "陕", "甘", "青", "宁", "新"]
alphabets = ["A", "B", "C", "D", "E", "F", "G", "H", "J", "K", "L", "M", "N", "P", "Q", "R", "S", "T", "U", "V", "W", "X", "Y", "Z"]
ads = ["A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M", "N", "O", "P", "Q", "R", "S", "T", "U", "V", "W", "X", "Y", "Z", "0", "1", "2", "3", "4", "5", "6", "7", "8", "9"]

print("加载模型...")
yolo = YOLO(r"C:\Users\29335\Desktop\CCPD2020\yolov3_plate_detection\yolov3_plate\weights\best.pt")
ocr = CnOcr()
print("完成")

test_dir = r"C:\Users\29335\Desktop\CCPD2020\ccpd_green\val"
files = [f for f in os.listdir(test_dir) if f.endswith('.jpg')][:3]

for f in files:
    name = f.split('.')[0]
    parts = name.split('-')
    nums = parts[4].split('_')
    true_plate = f"{provinces[int(nums[0])]}{alphabets[int(nums[1])]}{ads[int(nums[2])]}"
    for i in range(5): true_plate += ads[int(nums[3+i])]
    
    img = cv2.imread(os.path.join(test_dir, f))
    res = yolo(img, conf=0.5)[0]
    
    if len(res.boxes) > 0:
        x1,y1,x2,y2 = map(int, res.boxes[0].xyxy[0])
        plate = img[y1:y2, x1:x2]
        cv2.imwrite("t.png", plate)
        ocr_result = ocr.ocr("t.png")
        pred = "".join([item['text'] for item in ocr_result]) if ocr_result else ""
        os.remove("t.png")
        print(f"真实: {true_plate} | 识别: {pred}")