"""
best_ocr_v2 模型可视化
- 训练曲线 (loss / val_em / val_ca)
- 8 位置准确率柱状图
- 数字 0-9 混淆矩阵（只统计尾 5 位）
- 字母 A-Z 混淆矩阵（统计位置 2-3）
- 省份 31 类混淆矩阵（位置 1）
- 检测结果图：YOLO 框 + 真/预测车牌
"""
import os
import sys
import json
import numpy as np
import cv2
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import rcParams
from pathlib import Path
from collections import Counter, defaultdict
from ultralytics import YOLO

sys.path.insert(0, r"C:\Users\29335\Desktop\CCPD2020\yolov3_plate_detection")
from run_yolo_bestocr import (
    CRNN, NUM_CLASSES, parse_true_plate,
    clean_plate_text, prepare_plate_for_ocr, decode_crnn_output,
)

# 中文字体
rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
rcParams['axes.unicode_minus'] = False

BASE = r"C:\Users\29335\Desktop\CCPD2020\yolov3_plate_detection"
OCR_PATH = os.path.join(BASE, "ocr_model", "best_ocr_v2.pt")
YOLO_PATH = os.path.join(BASE, "yolov3_plate", "weights", "best.pt")
HISTORY_PATH = os.path.join(BASE, "ocr_model", "training_history_v2.json")
TEST_DIR = r"C:\Users\29335\Desktop\CCPD2020\ccpd_green\test"
OUT_DIR = os.path.join(BASE, "visualization_v2")
os.makedirs(OUT_DIR, exist_ok=True)

N_EVAL = 1000  # 评估样本数


# ============ 模型加载 ============
def load_models():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    yolo = YOLO(YOLO_PATH)
    ocr = CRNN(NUM_CLASSES).to(device)
    ocr.load_state_dict(torch.load(OCR_PATH, map_location=device))
    ocr.eval()
    return yolo, ocr, device


# ============ 评估 ============
def evaluate(yolo, ocr, device, n=N_EVAL):
    files = sorted([f for f in os.listdir(TEST_DIR) if f.lower().endswith('.jpg')])[:n]
    records = []
    for fn in files:
        tp = parse_true_plate(fn)
        if tp is None:
            continue
        tc = clean_plate_text(tp)
        if len(tc) != 8:
            continue
        img_path = os.path.join(TEST_DIR, fn)
        img = cv2.imread(img_path)
        if img is None:
            continue
        r = yolo(img, conf=0.5, verbose=False)[0]
        if r.boxes is None or len(r.boxes) == 0:
            continue
        best = max(r.boxes, key=lambda b: float(b.conf[0]))
        x1, y1, x2, y2 = map(int, best.xyxy[0])
        p = 4
        h, w = img.shape[:2]
        y1p, y2p = max(0, y1 - p), min(h, y2 + p)
        x1p, x2p = max(0, x1 - p), min(w, x2 + p)
        crop = img[y1p:y2p, x1p:x2p]
        ten = prepare_plate_for_ocr(crop)
        if ten is None:
            continue
        with torch.no_grad():
            out = ocr(ten.to(device))
        pred = clean_plate_text(decode_crnn_output(out)[0])
        records.append({
            'file': fn,
            'true': tc,
            'pred': pred,
            'img': img,
            'bbox': (x1, y1, x2, y2),
            'conf': float(best.conf[0]),
        })
    return records


# ============ 图1: 训练曲线 ============
def plot_training_curve():
    with open(HISTORY_PATH, 'r', encoding='utf-8') as f:
        hist = json.load(f)
    ep = hist['epoch']
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    ax = axes[0]
    ax.plot(ep, hist['train_loss'], 'o-', color='#e74c3c', linewidth=2, markersize=7, label='Train Loss')
    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('Loss', fontsize=12)
    ax.set_title('Training Loss', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=11)

    ax = axes[1]
    ax.plot(ep, hist['val_em'], 'o-', color='#27ae60', linewidth=2, markersize=7, label='Val 完全匹配率 (EM)')
    ax.plot(ep, hist['val_ca'], 's-', color='#3498db', linewidth=2, markersize=7, label='Val 字符准确率 (CA)')
    # 标注最佳点
    best_idx = hist['val_em'].index(max(hist['val_em']))
    ax.scatter(ep[best_idx], hist['val_em'][best_idx], s=200, c='red', marker='*', zorder=5,
               label=f'Best EM: ep{ep[best_idx]}={hist["val_em"][best_idx]:.2f}%')
    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('Accuracy (%)', fontsize=12)
    ax.set_title('Validation Accuracy', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=10, loc='lower right')
    ax.set_ylim(0, 105)

    plt.tight_layout()
    p = os.path.join(OUT_DIR, '01_training_curve.png')
    plt.savefig(p, dpi=150, bbox_inches='tight')
    plt.close()
    return p


# ============ 图2: 8 位置准确率 ============
def plot_position_accuracy(records):
    pos_c = [0] * 8
    pos_t = [0] * 8
    for r in records:
        for j in range(8):
            if j < len(r['pred']) and j < len(r['true']):
                pos_t[j] += 1
                if r['pred'][j] == r['true'][j]:
                    pos_c[j] += 1
    acc = [pos_c[j] / max(pos_t[j], 1) * 100 for j in range(8)]
    labels = ['1-省份', '2-字母', '3-D/F', '4-数字1', '5-数字2', '6-数字3', '7-数字4', '8-数字5']

    fig, ax = plt.subplots(figsize=(11, 5.5))
    colors = ['#27ae60' if a >= 95 else '#f39c12' if a >= 85 else '#e74c3c' for a in acc]
    bars = ax.bar(range(8), acc, color=colors, edgecolor='black', linewidth=0.8)

    for b, a, c, t in zip(bars, acc, pos_c, pos_t):
        ax.text(b.get_x() + b.get_width() / 2, a + 0.5,
                f'{a:.2f}%\n({c}/{t})', ha='center', va='bottom',
                fontsize=10, fontweight='bold')

    ax.set_xticks(range(8))
    ax.set_xticklabels(labels, fontsize=11)
    ax.set_ylabel('Accuracy (%)', fontsize=12)
    ax.set_title('每个字符位置准确率', fontsize=14, fontweight='bold')
    ax.set_ylim(0, 105)
    ax.grid(True, axis='y', alpha=0.3)
    ax.axhline(y=95, color='gray', linestyle='--', alpha=0.5, label='95% 阈值')
    ax.legend(fontsize=10)

    plt.tight_layout()
    p = os.path.join(OUT_DIR, '02_position_accuracy.png')
    plt.savefig(p, dpi=150, bbox_inches='tight')
    plt.close()
    return p


# ============ 图3: 数字 0-9 混淆矩阵 ============
def plot_digit_confusion(records):
    cm = np.zeros((10, 10), dtype=int)
    for r in records:
        for j in range(2, 8):  # 位置 3-8 (含 D/F + 5位数字)
            if j < len(r['true']) and r['true'][j] in '0123456789':
                t = int(r['true'][j])
                if j < len(r['pred']) and r['pred'][j] in '0123456789':
                    p = int(r['pred'][j])
                    cm[t][p] += 1
                else:
                    cm[t][9] += 0  # 漏识

    # 归一化 (按行)
    cm_norm = cm.astype(float) / np.maximum(cm.sum(axis=1, keepdims=True), 1)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    # 原始计数
    ax = axes[0]
    im = ax.imshow(cm, cmap='Blues')
    ax.set_xticks(range(10))
    ax.set_yticks(range(10))
    ax.set_xticklabels(list('0123456789'))
    ax.set_yticklabels(list('0123456789'))
    ax.set_xlabel('预测', fontsize=12)
    ax.set_ylabel('真实', fontsize=12)
    ax.set_title('数字混淆矩阵 (位置 3-8)', fontsize=13, fontweight='bold')
    for i in range(10):
        for j in range(10):
            v = cm[i][j]
            if v > 0:
                color = 'white' if v > cm.max() / 2 else 'black'
                ax.text(j, i, str(v), ha='center', va='center', fontsize=10, color=color)
    plt.colorbar(im, ax=ax)

    # 归一化
    ax = axes[1]
    im = ax.imshow(cm_norm, cmap='Blues', vmin=0, vmax=1)
    ax.set_xticks(range(10))
    ax.set_yticks(range(10))
    ax.set_xticklabels(list('0123456789'))
    ax.set_yticklabels(list('0123456789'))
    ax.set_xlabel('预测', fontsize=12)
    ax.set_ylabel('真实', fontsize=12)
    ax.set_title('数字混淆矩阵 (归一化)', fontsize=13, fontweight='bold')
    for i in range(10):
        for j in range(10):
            v = cm_norm[i][j]
            color = 'white' if v > 0.5 else 'black'
            ax.text(j, i, f'{v:.2f}', ha='center', va='center', fontsize=10, color=color)
    plt.colorbar(im, ax=ax)

    plt.tight_layout()
    p = os.path.join(OUT_DIR, '03_digit_confusion.png')
    plt.savefig(p, dpi=150, bbox_inches='tight')
    plt.close()
    return p


# ============ 图4: 字母 A-Z 混淆矩阵 ============
def plot_letter_confusion(records):
    letters = list('ABCDEFGHJKLMNOPQRSTUVWXYZ')  # 25 类（不含 I）
    n = len(letters)
    cm = np.zeros((n, n), dtype=int)
    letter2idx = {c: i for i, c in enumerate(letters)}
    for r in records:
        for j in range(1, 3):  # 位置 2-3 (字母 + D/F)
            if j < len(r['true']) and r['true'][j] in letter2idx:
                t = letter2idx[r['true'][j]]
                if j < len(r['pred']) and r['pred'][j] in letter2idx:
                    p = letter2idx[r['pred'][j]]
                    cm[t][p] += 1
    cm_norm = cm.astype(float) / np.maximum(cm.sum(axis=1, keepdims=True), 1)

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    ax = axes[0]
    im = ax.imshow(cm, cmap='Greens')
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(letters)
    ax.set_yticklabels(letters)
    ax.set_xlabel('预测', fontsize=12)
    ax.set_ylabel('真实', fontsize=12)
    ax.set_title('字母混淆矩阵 (位置 2-3)', fontsize=13, fontweight='bold')
    for i in range(n):
        for j in range(n):
            v = cm[i][j]
            if v > 0:
                color = 'white' if v > cm.max() / 2 else 'black'
                ax.text(j, i, str(v), ha='center', va='center', fontsize=9, color=color)
    plt.colorbar(im, ax=ax)

    ax = axes[1]
    im = ax.imshow(cm_norm, cmap='Greens', vmin=0, vmax=1)
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(letters)
    ax.set_yticklabels(letters)
    ax.set_xlabel('预测', fontsize=12)
    ax.set_ylabel('真实', fontsize=12)
    ax.set_title('字母混淆矩阵 (归一化)', fontsize=13, fontweight='bold')
    for i in range(n):
        for j in range(n):
            v = cm_norm[i][j]
            if v > 0:
                color = 'white' if v > 0.5 else 'black'
                ax.text(j, i, f'{v:.2f}', ha='center', va='center', fontsize=8, color=color)
    plt.colorbar(im, ax=ax)

    plt.tight_layout()
    p = os.path.join(OUT_DIR, '04_letter_confusion.png')
    plt.savefig(p, dpi=150, bbox_inches='tight')
    plt.close()
    return p


# ============ 图5: 省份混淆矩阵 ============
def plot_province_confusion(records):
    provinces = ["皖", "沪", "津", "渝", "冀", "晋", "蒙", "辽", "吉", "黑",
                 "苏", "浙", "京", "闽", "赣", "鲁", "豫", "鄂", "湘", "粤",
                 "桂", "琼", "川", "贵", "云", "藏", "陕", "甘", "青", "宁", "新"]
    n = len(provinces)
    cm = np.zeros((n, n), dtype=int)
    p2i = {c: i for i, c in enumerate(provinces)}
    for r in records:
        if r['true'][0] in p2i:
            t = p2i[r['true'][0]]
            if r['pred'] and r['pred'][0] in p2i:
                p = p2i[r['pred'][0]]
                cm[t][p] += 1
    cm_norm = cm.astype(float) / np.maximum(cm.sum(axis=1, keepdims=True), 1)

    fig, axes = plt.subplots(1, 2, figsize=(18, 7))
    ax = axes[0]
    im = ax.imshow(cm, cmap='Oranges')
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(provinces, fontsize=10)
    ax.set_yticklabels(provinces, fontsize=10)
    ax.set_xlabel('预测', fontsize=12)
    ax.set_ylabel('真实', fontsize=12)
    ax.set_title('省份混淆矩阵 (位置 1)', fontsize=13, fontweight='bold')
    for i in range(n):
        for j in range(n):
            v = cm[i][j]
            if v > 0:
                color = 'white' if v > cm.max() / 2 else 'black'
                ax.text(j, i, str(v), ha='center', va='center', fontsize=8, color=color)
    plt.colorbar(im, ax=ax)

    ax = axes[1]
    im = ax.imshow(cm_norm, cmap='Oranges', vmin=0, vmax=1)
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(provinces, fontsize=10)
    ax.set_yticklabels(provinces, fontsize=10)
    ax.set_xlabel('预测', fontsize=12)
    ax.set_ylabel('真实', fontsize=12)
    ax.set_title('省份混淆矩阵 (归一化)', fontsize=13, fontweight='bold')
    for i in range(n):
        for j in range(n):
            v = cm_norm[i][j]
            if v > 0:
                color = 'white' if v > 0.5 else 'black'
                ax.text(j, i, f'{v:.2f}', ha='center', va='center', fontsize=7, color=color)
    plt.colorbar(im, ax=ax)

    plt.tight_layout()
    p = os.path.join(OUT_DIR, '05_province_confusion.png')
    plt.savefig(p, dpi=150, bbox_inches='tight')
    plt.close()
    return p


# ============ 图6: 整体混淆矩阵 (8位) ============
def plot_full_confusion(records):
    """8 位置 × 全部字符的混淆矩阵"""
    # 收集所有出现过的字符
    chars = set()
    for r in records:
        chars.update(r['true'])
        chars.update(r['pred'])
    # 排序：省份 > 字母 > 数字
    order = ["皖", "沪", "津", "渝", "冀", "晋", "蒙", "辽", "吉", "黑",
             "苏", "浙", "京", "闽", "赣", "鲁", "豫", "鄂", "湘", "粤",
             "桂", "琼", "川", "贵", "云", "藏", "陕", "甘", "青", "宁", "新"]
    letters = list('ABCDEFGHJKLMNOPQRSTUVWXYZ')
    digits = list('0123456789')
    full_order = [c for c in order if c in chars] + [c for c in letters if c in chars] + [c for c in digits if c in chars]
    n = len(full_order)
    cm = np.zeros((n, n), dtype=int)
    c2i = {c: i for i, c in enumerate(full_order)}
    for r in records:
        for j in range(8):
            if j < len(r['true']) and r['true'][j] in c2i:
                t = c2i[r['true'][j]]
                if j < len(r['pred']) and r['pred'][j] in c2i:
                    p = c2i[r['pred'][j]]
                    cm[t][p] += 1
    cm_norm = cm.astype(float) / np.maximum(cm.sum(axis=1, keepdims=True), 1)

    fig, axes = plt.subplots(1, 2, figsize=(22, 9))
    ax = axes[0]
    im = ax.imshow(cm, cmap='Reds')
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(full_order, fontsize=9)
    ax.set_yticklabels(full_order, fontsize=9)
    ax.set_xlabel('预测', fontsize=12)
    ax.set_ylabel('真实', fontsize=12)
    ax.set_title('全部字符混淆矩阵 (8位)', fontsize=14, fontweight='bold')
    for i in range(n):
        for j in range(n):
            v = cm[i][j]
            if v > 0:
                color = 'white' if v > cm.max() / 2 else 'black'
                ax.text(j, i, str(v), ha='center', va='center', fontsize=7, color=color)
    plt.colorbar(im, ax=ax)

    ax = axes[1]
    im = ax.imshow(cm_norm, cmap='Reds', vmin=0, vmax=1)
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(full_order, fontsize=9)
    ax.set_yticklabels(full_order, fontsize=9)
    ax.set_xlabel('预测', fontsize=12)
    ax.set_ylabel('真实', fontsize=12)
    ax.set_title('全部字符混淆矩阵 (归一化)', fontsize=14, fontweight='bold')
    for i in range(n):
        for j in range(n):
            v = cm_norm[i][j]
            if v > 0:
                color = 'white' if v > 0.5 else 'black'
                ax.text(j, i, f'{v:.2f}', ha='center', va='center', fontsize=6, color=color)
    plt.colorbar(im, ax=ax)

    plt.tight_layout()
    p = os.path.join(OUT_DIR, '06_full_confusion.png')
    plt.savefig(p, dpi=150, bbox_inches='tight')
    plt.close()
    return p


# ============ 图7: 检测结果图 (8 成功 + 8 失败 拼图) ============
def plot_detection_results(records, n_each=8):
    succ = [r for r in records if r['true'] == r['pred']]
    fail = [r for r in records if r['true'] != r['pred']]

    # 抽 8 张成功 + 8 张失败
    sample_succ = succ[:n_each]
    sample_fail = fail[:n_each]

    fig, axes = plt.subplots(4, 4, figsize=(18, 16))
    fig.suptitle('检测结果 (绿=完全正确, 红=识别错误)', fontsize=16, fontweight='bold')

    for idx, (recs, color) in enumerate([(sample_succ, 'success'), (sample_fail, 'fail')]):
        for i, r in enumerate(recs):
            ax = axes[idx * 2 + i // 4, i % 4]
            img = r['img'].copy()
            x1, y1, x2, y2 = r['bbox']
            box_color = (0, 255, 0) if color == 'success' else (0, 0, 255)
            cv2.rectangle(img, (x1, y1), (x2, y2), box_color, 3)

            label = f"T: {r['true']}\nP: {r['pred']}"
            if color == 'fail':
                # 标出错位
                errs = [j for j in range(8) if j < len(r['true']) and j < len(r['pred']) and r['true'][j] != r['pred'][j]]
                label += f"\n错位: {[j+1 for j in errs]}"
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            ax.imshow(img_rgb)
            ax.set_title(label, fontsize=10,
                         color='green' if color == 'success' else 'red',
                         fontweight='bold')
            ax.axis('off')

    plt.tight_layout()
    p = os.path.join(OUT_DIR, '07_detection_results.png')
    plt.savefig(p, dpi=130, bbox_inches='tight')
    plt.close()
    return p


# ============ 图8: 错误分布分析 ============
def plot_error_analysis(records):
    # 错误距离
    edit_dists = []
    char_diffs = [[] for _ in range(8)]
    for r in records:
        if r['true'] == r['pred']:
            edit_dists.append(0)
        else:
            # 简单 char diff
            diff = sum(1 for j in range(8) if j < len(r['true']) and j < len(r['pred']) and r['true'][j] != r['pred'][j])
            edit_dists.append(diff)
        for j in range(8):
            if j < len(r['true']) and j < len(r['pred']):
                char_diffs[j].append(0 if r['true'][j] == r['pred'][j] else 1)

    # 错误长度直方图
    counter = Counter(edit_dists)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    ax = axes[0]
    keys = sorted(counter.keys())
    vals = [counter[k] for k in keys]
    bars = ax.bar(keys, vals, color='#9b59b6', edgecolor='black')
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 2, str(v), ha='center', fontsize=10, fontweight='bold')
    ax.set_xlabel('错误字符数', fontsize=12)
    ax.set_ylabel('样本数', fontsize=12)
    ax.set_title('错误字符数分布', fontsize=14, fontweight='bold')
    ax.set_xticks(range(0, 9))
    ax.grid(True, axis='y', alpha=0.3)

    # 各位置错误率
    ax = axes[1]
    pos_err = [sum(d) / max(len(d), 1) * 100 for d in char_diffs]
    colors = ['#e74c3c' if e > 15 else '#f39c12' if e > 5 else '#27ae60' for e in pos_err]
    bars = ax.bar(range(8), pos_err, color=colors, edgecolor='black')
    for b, e in zip(bars, pos_err):
        ax.text(b.get_x() + b.get_width() / 2, e + 0.3, f'{e:.1f}%',
                ha='center', fontsize=10, fontweight='bold')
    ax.set_xticks(range(8))
    ax.set_xticklabels([f'位置{i+1}' for i in range(8)], fontsize=11)
    ax.set_ylabel('错误率 (%)', fontsize=12)
    ax.set_title('各位置错误率', fontsize=14, fontweight='bold')
    ax.grid(True, axis='y', alpha=0.3)

    plt.tight_layout()
    p = os.path.join(OUT_DIR, '08_error_analysis.png')
    plt.savefig(p, dpi=150, bbox_inches='tight')
    plt.close()
    return p


# ============ 单图大图: 单张高亮检测 ============
def plot_single_detections(records, indices=None):
    """画 6 张单图 (大图)，混合 3 成功 3 失败"""
    succ = [r for r in records if r['true'] == r['pred']]
    fail = [r for r in records if r['true'] != r['pred']]
    samples = succ[:3] + fail[:3]
    titles = ['正确' for _ in range(3)] + ['错误' for _ in range(3)]

    fig, axes = plt.subplots(2, 3, figsize=(18, 11))
    for idx, (r, t) in enumerate(zip(samples, titles)):
        ax = axes[idx // 3, idx % 3]
        img = r['img'].copy()
        x1, y1, x2, y2 = r['bbox']
        box_color = (0, 255, 0) if t == '正确' else (0, 0, 255)
        cv2.rectangle(img, (x1, y1), (x2, y2), box_color, 4)
        # 放大 crop 显示在右下角
        crop = img[y1:y2, x1:x2]
        if crop.size > 0:
            h, w = crop.shape[:2]
            scale = max(1, 200 // max(h, 1))
            crop_big = cv2.resize(crop, (w * scale, h * scale), interpolation=cv2.INTER_NEAREST)
            ch, cw = crop_big.shape[:2]
            img[10:10 + ch, img.shape[1] - cw - 10:img.shape[1] - 10] = crop_big
            cv2.rectangle(img, (img.shape[1] - cw - 10, 10), (img.shape[1] - 10, 10 + ch), box_color, 2)

        label = f"真实: {r['true']}\n预测: {r['pred']}"
        ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        ax.set_title(label, fontsize=14, color='green' if t == '正确' else 'red', fontweight='bold')
        ax.axis('off')

    plt.tight_layout()
    p = os.path.join(OUT_DIR, '09_single_detections.png')
    plt.savefig(p, dpi=150, bbox_inches='tight')
    plt.close()
    return p


# ============ Main ============
def main():
    print('[1/9] loading models...')
    yolo, ocr, device = load_models()

    print(f'[2/9] evaluating {N_EVAL} samples...')
    records = evaluate(yolo, ocr, device, N_EVAL)
    total = len(records)
    em = sum(1 for r in records if r['true'] == r['pred'])
    print(f'  total={total}  EM={em}/{total} = {em/total*100:.2f}%')

    out_files = []
    print('[3/9] plot 01: training curve...')
    out_files.append(plot_training_curve())
    print('[4/9] plot 02: position accuracy...')
    out_files.append(plot_position_accuracy(records))
    print('[5/9] plot 03: digit confusion...')
    out_files.append(plot_digit_confusion(records))
    print('[6/9] plot 04: letter confusion...')
    out_files.append(plot_letter_confusion(records))
    print('[7/9] plot 05: province confusion...')
    out_files.append(plot_province_confusion(records))
    print('[8/9] plot 06: full confusion...')
    out_files.append(plot_full_confusion(records))
    print('[9/9] plot 07-09: detection results & error analysis...')
    out_files.append(plot_detection_results(records))
    out_files.append(plot_error_analysis(records))
    out_files.append(plot_single_detections(records))

    # summary txt
    summary = os.path.join(OUT_DIR, 'summary.txt')
    with open(summary, 'w', encoding='utf-8') as f:
        f.write(f'best_ocr_v2 模型可视化报告\n')
        f.write(f'评估样本: {total} (test 集前 {N_EVAL} 张)\n')
        f.write(f'完全匹配率: {em/total*100:.2f}% ({em}/{total})\n')
        char_c = sum(sum(1 for j in range(8) if j < len(r['pred']) and j < len(r['true']) and r['pred'][j] == r['true'][j]) for r in records)
        char_t = sum(min(len(r['pred']), len(r['true']), 8) for r in records)
        f.write(f'字符准确率: {char_c/char_t*100:.2f}% ({char_c}/{char_t})\n\n')
        f.write('生成图片:\n')
        for fp in out_files:
            f.write(f'  {os.path.basename(fp)}\n')
    print(f'\n[OUTPUT] {OUT_DIR}')
    for fp in out_files:
        print(f'  {os.path.basename(fp)}')
    print(f'  summary.txt')


if __name__ == '__main__':
    main()
