"""把 YOLO 切出来的车牌小图存下来，肉眼检查问题"""
import os, sys
sys.path.insert(0, r"C:\Users\29335\Desktop\CCPD2020\yolov3_plate_detection")
import torch, cv2, numpy as np
from ultralytics import YOLO

base = r"C:\Users\29335\Desktop\CCPD2020\yolov3_plate_detection"
yolo = YOLO(os.path.join(base, "yolov3_plate", "weights", "best.pt"))

test_dir = r"C:\Users\29335\Desktop\CCPD2020\ccpd_green\test"
out_dir = os.path.join(base, "debug_crops")
os.makedirs(out_dir, exist_ok=True)

files = sorted([f for f in os.listdir(test_dir) if f.lower().endswith(".jpg")])[:30]

for i, fn in enumerate(files):
    img = cv2.imread(os.path.join(test_dir, fn))
    if img is None: continue
    r = yolo(img, conf=0.5, verbose=False)[0]
    if r.boxes is None or len(r.boxes) == 0:
        continue
    b = r.boxes[0]
    x1, y1, x2, y2 = map(int, b.xyxy[0])
    p = 2
    h, w = img.shape[:2]
    y1p, y2p = max(0, y1-p), min(h, y2+p)
    x1p, x2p = max(0, x1-p), min(w, x2+p)
    crop = img[y1p:y2p, x1p:x2p]
    name = fn.replace(".jpg", "")
    true_label = name.split("-")[4]  # raw indexes
    cv2.imwrite(os.path.join(out_dir, f"{i:02d}_{true_label}_conf{float(b.conf[0]):.2f}.jpg"), crop)
print(f"saved to {out_dir}")
