"""快速验证：测试集前 200 张，验证 YOLO + best_ocr.pt 流程跑得通"""
import os, sys, time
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
files = sorted([f for f in os.listdir(test_dir) if f.lower().endswith(".jpg")])[:200]
print(f"快速验证 {len(files)} 张")

total = 0; det = 0; em = 0; cc = 0; ct = 0
t0 = time.time()
for i, fn in enumerate(files):
    tp = parse_true_plate(fn)
    if tp is None: continue
    tc = clean_plate_text(tp)
    img = cv2.imread(os.path.join(test_dir, fn))
    if img is None: continue
    total += 1
    r = yolo(img, conf=0.5, verbose=False)[0]
    if r.boxes is None or len(r.boxes) == 0: continue
    det += 1
    best = max(r.boxes, key=lambda b: float(b.conf[0]))
    x1, y1, x2, y2 = map(int, best.xyxy[0])
    p = 4
    h, w = img.shape[:2]
    y1p, y2p = max(0, y1-p), min(h, y2+p)
    x1p, x2p = max(0, x1-p), min(w, x2+p)
    crop = img[y1p:y2p, x1p:x2p]
    ten = prepare_plate_for_ocr(crop)
    if ten is None: continue
    with torch.no_grad():
        out = ocr(ten.to(device))
    pred = clean_plate_text(decode_crnn_output(out)[0])
    ml = min(len(pred), len(tc))
    cc += sum(1 for j in range(ml) if pred[j] == tc[j])
    ct += len(tc)
    if pred == tc: em += 1

elapsed = time.time() - t0
print(f"\n[200 张] 用时 {elapsed:.1f}s (约 {200/elapsed:.1f} fps)")
print(f"总样本={total}, 检出={det} ({det/total*100:.1f}%)")
print(f"完全匹配={em} ({em/total*100:.2f}%)")
print(f"字符准确率={cc/ct*100:.2f}%")
