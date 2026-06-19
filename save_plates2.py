"""保存车牌图片到指定目录"""
import os, cv2
from ultralytics import YOLO

print("加载YOLO...")
yolo = YOLO(r"C:\Users\29335\Desktop\CCPD2020\yolov3_plate_detection\yolov3_plate\weights\best.pt")

out_dir = r"C:\Users\29335\Desktop\CCPD2020\yolov3_plate_detection\cropped_plates"
os.makedirs(out_dir, exist_ok=True)

test_dir = r"C:\Users\29335\Desktop\CCPD2020\ccpd_green\val"
files = [f for f in os.listdir(test_dir) if f.endswith('.jpg')][:3]

for f in files:
    img = cv2.imread(os.path.join(test_dir, f))
    res = yolo(img, conf=0.5)[0]
    
    if len(res.boxes) > 0:
        x1,y1,x2,y2 = map(int, res.boxes[0].xyxy[0])
        plate = img[y1:y2, x1:x2]
        out_path = os.path.join(out_dir, f)
        cv2.imwrite(out_path, plate)
        print(f"保存: {out_path}, 尺寸: {plate.shape}")