"""
车牌检测 + CRNN OCR 识别（用 best_ocr.pt）
YOLO检测车牌区域 -> CRNN识别字符
"""
import os
import cv2
import re
import sys
import torch
import torch.nn as nn
import numpy as np
from pathlib import Path
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# ============= 字符集（与 train_ocr.py 完全一致） =============
PROVINCES = ["皖", "沪", "津", "渝", "冀", "晋", "蒙", "辽", "吉", "黑",
             "苏", "浙", "京", "闽", "赣", "鲁", "豫", "鄂", "湘", "粤",
             "桂", "琼", "川", "贵", "云", "藏", "陕", "甘", "青", "宁",
             "新", "警", "学", "O"]
ALPHABETS = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'J', 'K',
             'L', 'M', 'N', 'P', 'Q', 'R', 'S', 'T', 'U', 'V',
             'W', 'X', 'Y', 'Z', 'O']
ADS = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'J', 'K',
       'L', 'M', 'N', 'P', 'Q', 'R', 'S', 'T', 'U', 'V',
       'W', 'X', 'Y', 'Z', '0', '1', '2', '3', '4', '5',
       '6', '7', '8', '9', 'O']

CHARS = ['_blank_'] + PROVINCES + ALPHABETS + ADS
NUM_CLASSES = len(CHARS)
BLANK_TOKEN = 0
IMG_HEIGHT = 32
IMG_WIDTH = 128


# ============= CRNN 模型结构（必须与 train_ocr.py 一致） =============
class CRNN(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 64, 3, 1, 1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, 3, 1, 1), nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d(2, 2),
            nn.Conv2d(128, 256, 3, 1, 1), nn.BatchNorm2d(256), nn.ReLU(),
            nn.Conv2d(256, 256, 3, 1, 1), nn.BatchNorm2d(256), nn.ReLU(),
            nn.MaxPool2d((2, 2), (2, 1)),
            nn.Conv2d(256, 512, 3, 1, 1), nn.BatchNorm2d(512), nn.ReLU(),
            nn.Conv2d(512, 512, 3, 1, 1), nn.BatchNorm2d(512), nn.ReLU(),
            nn.MaxPool2d((2, 2), (2, 1)),
            nn.Conv2d(512, 512, 2, 1, 0), nn.BatchNorm2d(512), nn.ReLU(),
        )
        self.rnn = nn.LSTM(512, 256, bidirectional=True, batch_first=False, num_layers=2)
        self.fc = nn.Linear(512, num_classes)

    def forward(self, x):
        conv = self.cnn(x)
        conv = conv.squeeze(2)
        conv = conv.permute(2, 0, 1)
        rnn_out, _ = self.rnn(conv)
        output = self.fc(rnn_out)
        return output


def decode_crnn_output(outputs):
    """CTC 解码：outputs shape = (T, B, C)"""
    outputs = outputs.permute(1, 0, 2)  # -> (B, T, C)
    results = []
    for pred in outputs:
        decoded = []
        prev = -1
        for p in pred:
            idx = p.argmax().item()
            if idx != BLANK_TOKEN and idx != prev:
                decoded.append(CHARS[idx])
            prev = idx
        results.append(''.join(decoded))
    return results


# ============= 工具函数 =============
def parse_true_plate(filename):
    """从 CCPD 文件名解析真实车牌"""
    try:
        name = os.path.splitext(filename)[0]
        parts = name.split('-')
        if len(parts) < 5:
            return None
        nums = parts[4].split('_')
        if len(nums) < 7:
            return None
        plate = PROVINCES[int(nums[0])] + ALPHABETS[int(nums[1])] + ADS[int(nums[2])]
        for i in range(5):
            plate += ADS[int(nums[3 + i])]
        return plate
    except Exception:
        return None


def clean_plate_text(text):
    """只保留车牌合法字符"""
    if text is None:
        return ''
    text = str(text)
    valid = set(PROVINCES + ALPHABETS + ADS)
    return ''.join(c for c in text if c in valid)


def prepare_plate_for_ocr(plate_img):
    """统一裁剪后的车牌 -> 32x128 灰度张量"""
    if plate_img is None or plate_img.size == 0:
        return None
    if len(plate_img.shape) == 3:
        gray = cv2.cvtColor(plate_img, cv2.COLOR_BGR2GRAY)
    else:
        gray = plate_img
    resized = cv2.resize(gray, (IMG_WIDTH, IMG_HEIGHT))
    arr = resized.astype(np.float32) / 255.0
    arr = np.expand_dims(arr, axis=0)  # (1, H, W)
    arr = np.expand_dims(arr, axis=0)  # (1, 1, H, W)
    return torch.FloatTensor(arr)


# ============= 主流程 =============
def main():
    base_dir = r"C:\Users\29335\Desktop\CCPD2020\yolov3_plate_detection"
    yolo_path = os.path.join(base_dir, "yolov3_plate", "weights", "best.pt")
    ocr_path = os.path.join(base_dir, "ocr_model", "best_ocr.pt")
    output_dir = os.path.join(base_dir, "results_best_ocr")
    os.makedirs(output_dir, exist_ok=True)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"[INFO] device: {device}")

    # 1. 加载 YOLO
    print(f"[INFO] loading YOLO: {yolo_path}")
    from ultralytics import YOLO
    yolo = YOLO(yolo_path)

    # 2. 加载 CRNN
    print(f"[INFO] loading CRNN: {ocr_path}")
    ocr_model = CRNN(NUM_CLASSES).to(device)
    state = torch.load(ocr_path, map_location=device)
    ocr_model.load_state_dict(state)
    ocr_model.eval()
    print(f"[INFO] CRNN ready, num_classes={NUM_CLASSES}")

    # 3. 评估测试集
    test_dir = r"C:\Users\29335\Desktop\CCPD2020\ccpd_green\test"
    val_dir = r"C:\Users\29335\Desktop\CCPD2020\ccpd_green\val"

    for split_name, split_dir in [('test', test_dir), ('val', val_dir)]:
        if not os.path.exists(split_dir):
            print(f"[WARN] skip missing: {split_dir}")
            continue

        image_files = sorted([f for f in os.listdir(split_dir)
                              if f.lower().endswith(('.jpg', '.png'))])
        print(f"\n[INFO] === {split_name.upper()} set: {len(image_files)} images ===")

        stats = {
            'total': 0, 'detected': 0, 'exact_match': 0,
            'char_correct': 0, 'char_total': 0,
        }

        for i, fname in enumerate(image_files):
            if (i + 1) % 500 == 0:
                print(f"  progress {i+1}/{len(image_files)}")

            true_plate = parse_true_plate(fname)
            if true_plate is None:
                continue
            true_clean = clean_plate_text(true_plate)

            img_path = os.path.join(split_dir, fname)
            img = cv2.imread(img_path)
            if img is None:
                continue

            stats['total'] += 1

            # YOLO 检测
            det = yolo(img, conf=0.5, verbose=False)[0]
            if det.boxes is None or len(det.boxes) == 0:
                continue

            stats['detected'] += 1

            # 取置信度最高的一个框
            best_box = None
            best_conf = -1.0
            for b in det.boxes:
                c = float(b.conf[0])
                if c > best_conf:
                    best_conf = c
                    best_box = b
            x1, y1, x2, y2 = map(int, best_box.xyxy[0])

            # 加 padding
            pad = 4
            h, w = img.shape[:2]
            y1p, y2p = max(0, y1 - pad), min(h, y2 + pad)
            x1p, x2p = max(0, x1 - pad), min(w, x2 + pad)
            plate_img = img[y1p:y2p, x1p:x2p]

            # CRNN 识别
            tensor = prepare_plate_for_ocr(plate_img)
            if tensor is None:
                continue
            tensor = tensor.to(device)
            with torch.no_grad():
                out = ocr_model(tensor)
            pred = decode_crnn_output(out)[0]
            pred_clean = clean_plate_text(pred)

            # 字符级准确率
            min_len = min(len(pred_clean), len(true_clean))
            for j in range(min_len):
                if pred_clean[j] == true_clean[j]:
                    stats['char_correct'] += 1
            stats['char_total'] += len(true_clean)

            if pred_clean == true_clean:
                stats['exact_match'] += 1

        # 汇总
        n = stats['total']
        det = stats['detected']
        em = stats['exact_match']
        ca = (stats['char_correct'] / stats['char_total'] * 100) if stats['char_total'] else 0.0
        em_pct = (em / n * 100) if n else 0.0
        det_pct = (det / n * 100) if n else 0.0

        print(f"\n=== {split_name.upper()} 结果 ===")
        print(f"  总样本: {n}")
        print(f"  YOLO检出: {det} ({det_pct:.2f}%)")
        print(f"  完全匹配: {em} ({em_pct:.2f}%)")
        print(f"  字符准确率: {ca:.2f}%")

        # 追加写入
        report_path = os.path.join(output_dir, f"report_{split_name}.txt")
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write(f"{split_name} set 评估\n")
            f.write(f"总样本: {n}\n")
            f.write(f"YOLO检出: {det} ({det_pct:.2f}%)\n")
            f.write(f"完全匹配: {em} ({em_pct:.2f}%)\n")
            f.write(f"字符准确率: {ca:.2f}%\n")
        print(f"  报告: {report_path}")


if __name__ == "__main__":
    main()
