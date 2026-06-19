"""严谨对比 v1 vs v2 模型 - 同样 test 集前 200 张"""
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

test_dir = r"C:\Users\29335\Desktop\CCPD2020\ccpd_green\test"
files = sorted([f for f in os.listdir(test_dir) if f.lower().endswith(".jpg")])[:200]

models = {
    'v1_best_ocr': os.path.join(base, "ocr_model", "best_ocr.pt"),
    'v2_best_ocr': os.path.join(base, "ocr_model", "best_ocr_v2.pt"),
}

results = {}
for name, path in models.items():
    print(f"\n[LOAD] {name}: {path}")
    ocr = CRNN(NUM_CLASSES).to(device)
    ocr.load_state_dict(torch.load(path, map_location=device))
    ocr.eval()
    stats = {'total': 0, 'det': 0, 'em': 0, 'cc': 0, 'ct': 0, 'pos_c': [0]*8, 'pos_t': [0]*8}
    for fn in files:
        tp = parse_true_plate(fn)
        if tp is None: continue
        tc = clean_plate_text(tp)
        if len(tc) != 8: continue
        img = cv2.imread(os.path.join(test_dir, fn))
        if img is None: continue
        stats['total'] += 1
        r = yolo(img, conf=0.5, verbose=False)[0]
        if r.boxes is None or len(r.boxes) == 0: continue
        stats['det'] += 1
        best = max(r.boxes, key=lambda b: float(b.conf[0]))
        x1, y1, x2, y2 = map(int, best.xyxy[0])
        p = 4; h, w = img.shape[:2]
        y1p, y2p = max(0, y1-p), min(h, y2+p)
        x1p, x2p = max(0, x1-p), min(w, x2+p)
        crop = img[y1p:y2p, x1p:x2p]
        ten = prepare_plate_for_ocr(crop)
        if ten is None: continue
        with torch.no_grad():
            out = ocr(ten.to(device))
        pred = clean_plate_text(decode_crnn_output(out)[0])
        if pred == tc: stats['em'] += 1
        ml = min(len(pred), len(tc))
        for j in range(ml):
            if pred[j] == tc[j]: stats['cc'] += 1
        stats['ct'] += len(tc)
        for j in range(8):
            if j < len(pred) and j < len(tc):
                stats['pos_t'][j] += 1
                if pred[j] == tc[j]: stats['pos_c'][j] += 1
    results[name] = stats

print("\n" + "="*70)
print("对比报告：test 集前 200 张, YOLO + CRNN")
print("="*70)
print(f"{'指标':<20} {'v1':>15} {'v2':>15} {'提升':>10}")
print("-"*70)
v1, v2 = results['v1_best_ocr'], results['v2_best_ocr']
print(f"{'总样本数':<20} {v1['total']:>15} {v2['total']:>15}")
print(f"{'YOLO 检出率':<20} {v1['det']/v1['total']*100:>14.2f}% {v2['det']/v2['total']*100:>14.2f}%")
em1 = v1['em']/v1['total']*100; em2 = v2['em']/v2['total']*100
print(f"{'完全匹配率':<20} {em1:>14.2f}% {em2:>14.2f}% {em2-em1:>+9.2f}%")
ca1 = v1['cc']/v1['ct']*100; ca2 = v2['cc']/v2['ct']*100
print(f"{'字符准确率':<20} {ca1:>14.2f}% {ca2:>14.2f}% {ca2-ca1:>+9.2f}%")
print("-"*70)
for j in range(8):
    p1 = v1['pos_c'][j]/max(v1['pos_t'][j],1)*100
    p2 = v2['pos_c'][j]/max(v2['pos_t'][j],1)*100
    print(f"{'位置' + str(j+1) + ' 准确率':<20} {p1:>14.2f}% {p2:>14.2f}% {p2-p1:>+9.2f}%")
print("="*70)
