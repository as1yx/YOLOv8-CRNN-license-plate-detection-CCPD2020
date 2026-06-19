"""从日志抢救训练历史，重跑测试集对比 v1 vs v2"""
import os, re, json, sys
sys.path.insert(0, r"C:\Users\29335\Desktop\CCPD2020\yolov3_plate_detection")
import torch, cv2, numpy as np
from ultralytics import YOLO
from run_yolo_bestocr import (
    CRNN, NUM_CLASSES, parse_true_plate,
    clean_plate_text, prepare_plate_for_ocr, decode_crnn_output,
)

# 抢救训练历史
log_path = r"C:\Users\29335\Desktop\CCPD2020\yolov3_plate_detection\ocr_model\train_v2_log.txt"
hist = {'epoch': [], 'train_loss': [], 'val_em': [], 'val_ca': []}
with open(log_path, 'r', encoding='utf-8', errors='ignore') as f:
    text = f.read()
pat = re.compile(r"--- Epoch (\d+)/20.*?loss=([\d.]+)\s+val_em=([\d.]+)%.*?val_ca=([\d.]+)%", re.S)
for m in pat.finditer(text):
    ep = int(m.group(1))
    loss = float(m.group(2))
    em = float(m.group(3))
    ca = float(m.group(4))
    hist['epoch'].append(ep)
    hist['train_loss'].append(loss)
    hist['val_em'].append(em)
    hist['val_ca'].append(ca)
hist_path = r"C:\Users\29335\Desktop\CCPD2020\yolov3_plate_detection\ocr_model\training_history_v2.json"
with open(hist_path, 'w', encoding='utf-8') as f:
    json.dump(hist, f, indent=2, ensure_ascii=False)
print(f"[HIST] 抢救 {len(hist['epoch'])} 个 epoch -> {hist_path}")
for e, l, em, ca in zip(hist['epoch'], hist['train_loss'], hist['val_em'], hist['val_ca']):
    print(f"  ep{e:2d}  loss={l:.4f}  val_em={em:5.2f}%  val_ca={ca:5.2f}%")

# 加载 v2 模型
base = r"C:\Users\29335\Desktop\CCPD2020\yolov3_plate_detection"
yolo = YOLO(os.path.join(base, "yolov3_plate", "weights", "best.pt"))
device = "cuda" if torch.cuda.is_available() else "cpu"

ocr = CRNN(NUM_CLASSES).to(device)
ocr.load_state_dict(torch.load(os.path.join(base, "ocr_model", "best_ocr_v2.pt"), map_location=device))
ocr.eval()

# 评估 test 集 (前 500 张省时间，够说明问题)
test_dir = r"C:\Users\29335\Desktop\CCPD2020\ccpd_green\test"
files = sorted([f for f in os.listdir(test_dir) if f.lower().endswith(".jpg")])[:500]
print(f"\n[TEST] 评估 v2 模型 on {len(files)} 张")

total = 0; det = 0; em = 0; cc = 0; ct = 0
pos_correct = [0]*8; pos_total = [0]*8
for fn in files:
    tp = parse_true_plate(fn)
    if tp is None: continue
    tc = clean_plate_text(tp)
    if len(tc) != 8: continue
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
    if pred == tc: em += 1
    ml = min(len(pred), len(tc))
    for j in range(ml):
        if pred[j] == tc[j]: cc += 1
    ct += len(tc)
    for j in range(8):
        if j < len(pred) and j < len(tc):
            pos_total[j] += 1
            if pred[j] == tc[j]: pos_correct[j] += 1

print(f"\n=== v2 (best_ocr_v2.pt) on test 500 ===")
print(f"  总样本={total}  检出={det} ({det/total*100:.1f}%)")
print(f"  完全匹配={em} ({em/total*100:.2f}%)")
print(f"  字符准确率={cc/ct*100:.2f}%")
print(f"  位置准确率: " + " ".join(f"p{i+1}={pos_correct[i]/max(pos_total[i],1)*100:.1f}%" for i in range(8)))
