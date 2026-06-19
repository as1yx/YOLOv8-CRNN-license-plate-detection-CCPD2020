"""看几个失败案例，找问题"""
import os, sys
sys.path.insert(0, r"C:\Users\29335\Desktop\CCPD2020\yolov3_plate_detection")
import torch, cv2, numpy as np
from ultralytics import YOLO
from run_yolo_bestocr import (
    CRNN, NUM_CLASSES, parse_true_plate,
    clean_plate_text, prepare_plate_for_ocr, decode_crnn_output,
)

base = r"C:\Users\29335\Desktop\CCPD2020\yolov3_plate_detection"
yolo = YOLO(os.path.join(base, "yolov3_plate", "weights", "best.pt"))
device = "cuda" if torch.cuda.is_available() else "cpu"
ocr = CRNN(NUM_CLASSES).to(device)
ocr.load_state_dict(torch.load(os.path.join(base, "ocr_model", "best_ocr.pt"), map_location=device))
ocr.eval()

test_dir = r"C:\Users\29335\Desktop\CCPD2020\ccpd_green\test"
files = sorted([f for f in os.listdir(test_dir) if f.lower().endswith(".jpg")])[:50]

print(f"{'idx':>3} {'真实':<10} {'预测':<10}  match")
print("-" * 60)
for i, fn in enumerate(files):
    tp = parse_true_plate(fn)
    if tp is None: continue
    tc = clean_plate_text(tp)
    img = cv2.imread(os.path.join(test_dir, fn))
    if img is None: continue
    r = yolo(img, conf=0.5, verbose=False)[0]
    if r.boxes is None or len(r.boxes) == 0:
        print(f"{i:>3} {tc:<10} {'<NO-DET>':<10}  -")
        continue
    # 用训练时的方式：取 boxes[0] 第一个，padding=2
    b = r.boxes[0]
    x1, y1, x2, y2 = map(int, b.xyxy[0])
    p = 2
    h, w = img.shape[:2]
    y1p, y2p = max(0, y1-p), min(h, y2+p)
    x1p, x2p = max(0, x1-p), min(w, x2+p)
    crop = img[y1p:y2p, x1p:x2p]
    ten = prepare_plate_for_ocr(crop)
    with torch.no_grad():
        out = ocr(ten.to(device))
    pred = clean_plate_text(decode_crnn_output(out)[0])
    mark = "OK" if pred == tc else "X"
    print(f"{i:>3} {tc:<10} {pred:<10}  {mark}")
