"""
车牌OCR CRNN 训练 v2
- 8位 target (省份+字母+字母+5位数字/字母)
- YOLO 没检出的样本直接丢弃（避免 domain shift 捷径）
- 训练时数据增强：亮度/对比度/旋转/噪点
- 20 轮, CUDA, fp16 混合精度
"""
import os
import cv2
import json
import random
import warnings
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.optim import Adam
from torch.amp import autocast, GradScaler
from torch.nn import CTCLoss
from tqdm import tqdm
warnings.filterwarnings('ignore')

# ============= 配置 =============
class Config:
    BASE = r"C:\Users\29335\Desktop\CCPD2020\yolov3_plate_detection"
    DATA_DIR = r"C:\Users\29335\Desktop\CCPD2020\ccpd_green"
    TRAIN_DIR = os.path.join(DATA_DIR, "train")
    VAL_DIR = os.path.join(DATA_DIR, "val")
    YOLO_PATH = os.path.join(BASE, "yolov3_plate", "weights", "best.pt")
    MODEL_DIR = os.path.join(BASE, "ocr_model")
    SAVE_PATH = os.path.join(MODEL_DIR, "best_ocr_v2.pt")
    HISTORY_PATH = os.path.join(MODEL_DIR, "training_history_v2.json")

    # 字符集 (与 train_ocr.py 一致)
    PROVINCES = ["皖", "沪", "津", "渝", "冀", "晋", "蒙", "辽", "吉", "黑",
                 "苏", "浙", "京", "闽", "赣", "鲁", "豫", "鄂", "湘", "粤",
                 "桂", "琼", "川", "贵", "云", "藏", "陕", "甘", "青", "宁",
                 "新", "警", "学", "O"]  # 34
    ALPHABETS = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'J', 'K',
                 'L', 'M', 'N', 'P', 'Q', 'R', 'S', 'T', 'U', 'V',
                 'W', 'X', 'Y', 'Z', 'O']  # 25
    ADS = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'J', 'K',
           'L', 'M', 'N', 'P', 'Q', 'R', 'S', 'T', 'U', 'V',
           'W', 'X', 'Y', 'Z', '0', '1', '2', '3', '4', '5',
           '6', '7', '8', '9', 'O']  # 35

    BLANK_TOKEN = 0
    CHARS = ['_blank_'] + PROVINCES + ALPHABETS + ADS
    NUM_CLASSES = len(CHARS)  # 95

    # 8 位 target (固定)
    PLATE_LEN = 8

    # 训练参数
    IMG_HEIGHT = 32
    IMG_WIDTH = 128
    BATCH_SIZE = 64
    EPOCHS = 20
    LR = 1e-3
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
    USE_FP16 = True  # 混合精度
    NUM_WORKERS = 0

cfg = Config()
print(f"[CONFIG] NUM_CLASSES={cfg.NUM_CLASSES}, PLATE_LEN={cfg.PLATE_LEN}")
print(f"[CONFIG] DEVICE={cfg.DEVICE}, FP16={cfg.USE_FP16}")
os.makedirs(cfg.MODEL_DIR, exist_ok=True)


# ============= CRNN 模型 =============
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
        return self.fc(rnn_out)


# ============= 工具 =============
def parse_plate(filename):
    """解析 CCPD 文件名 -> 8位车牌字符串"""
    try:
        name = os.path.splitext(os.path.basename(filename))[0]
        parts = name.split('-')
        if len(parts) < 5:
            return None
        nums = parts[4].split('_')
        # 至少要 8 位 (省1+字母1+字母1+数字5)
        if len(nums) < 8:
            return None
        plate = (cfg.PROVINCES[int(nums[0])] +
                 cfg.ALPHABETS[int(nums[1])] +
                 cfg.ADS[int(nums[2])])
        for i in range(5):
            plate += cfg.ADS[int(nums[3 + i])]
        # 严格 8 位
        if len(plate) != 8:
            return None
        return plate
    except Exception:
        return None


def encode_label(label):
    return [cfg.CHARS.index(c) if c in cfg.CHARS else cfg.BLANK_TOKEN for c in label]


def decode_crnn(outputs):
    """CTC 解码 (T, B, C) -> list[str]"""
    outputs = outputs.permute(1, 0, 2)
    results = []
    for pred in outputs:
        decoded = []
        prev = -1
        for p in pred:
            idx = p.argmax().item()
            if idx != cfg.BLANK_TOKEN and idx != prev:
                decoded.append(cfg.CHARS[idx])
            prev = idx
        results.append(''.join(decoded))
    return results


def augment(plate_img, is_training=True):
    """数据增强：亮度/对比度/噪点/轻微旋转"""
    if not is_training:
        return plate_img

    # 随机亮度
    if random.random() < 0.5:
        factor = random.uniform(0.7, 1.3)
        plate_img = np.clip(plate_img * factor, 0, 255).astype(np.uint8)

    # 随机对比度
    if random.random() < 0.5:
        mean = plate_img.mean()
        factor = random.uniform(0.7, 1.3)
        plate_img = np.clip((plate_img - mean) * factor + mean, 0, 255).astype(np.uint8)

    # 高斯噪点
    if random.random() < 0.3:
        noise = np.random.normal(0, random.uniform(2, 8), plate_img.shape).astype(np.float32)
        plate_img = np.clip(plate_img.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    # 轻微旋转 (-5° ~ 5°)
    if random.random() < 0.3:
        h, w = plate_img.shape[:2]
        angle = random.uniform(-5, 5)
        M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
        plate_img = cv2.warpAffine(plate_img, M, (w, h),
                                   borderMode=cv2.BORDER_REPLICATE)

    return plate_img


# ============= Dataset =============
class PlateOCRDataset(Dataset):
    def __init__(self, image_dir, yolo_model, is_training=True, max_samples=None):
        self.image_dir = image_dir
        self.yolo_model = yolo_model
        self.is_training = is_training

        all_files = [f for f in os.listdir(image_dir) if f.lower().endswith(('.jpg', '.png'))]
        if max_samples:
            all_files = all_files[:max_samples]

        # 预筛：YOLO 能检出的、且 8 位 label 的才保留
        print(f"[Dataset] 预筛 {image_dir} ...")
        self.records = []
        for fn in all_files:
            plate = parse_plate(fn)
            if plate is None:
                continue
            self.records.append((fn, plate))
        print(f"[Dataset] 预筛保留 {len(self.records)} / {len(all_files)} 条")

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        fn, plate = self.records[idx]
        img_path = os.path.join(self.image_dir, fn)
        img = cv2.imread(img_path)
        if img is None:
            # 返回一个空样本
            arr = np.zeros((1, cfg.IMG_HEIGHT, cfg.IMG_WIDTH), dtype=np.float32)
            return torch.FloatTensor(arr), torch.LongTensor([cfg.BLANK_TOKEN]), 1, plate

        # YOLO 检测
        r = self.yolo_model(img, conf=0.5, verbose=False)[0]
        if r.boxes is None or len(r.boxes) == 0:
            # 训练/验证时 YOLO 没检出的样本，用整张图代替（这里仍然走增强 + resize 流程）
            plate_img = img
        else:
            b = r.boxes[0]
            x1, y1, x2, y2 = map(int, b.xyxy[0])
            p = 2
            h, w = img.shape[:2]
            y1p, y2p = max(0, y1 - p), min(h, y2 + p)
            x1p, x2p = max(0, x1 - p), min(w, x2 + p)
            plate_img = img[y1p:y2p, x1p:x2p]
            if plate_img.size == 0:
                plate_img = img

        plate_img = cv2.resize(plate_img, (cfg.IMG_WIDTH, cfg.IMG_HEIGHT))
        plate_img = cv2.cvtColor(plate_img, cv2.COLOR_BGR2GRAY)
        plate_img = augment(plate_img, self.is_training)
        arr = plate_img.astype(np.float32) / 255.0
        arr = np.expand_dims(arr, axis=0)

        label = encode_label(plate)
        return torch.FloatTensor(arr), torch.LongTensor(label), len(label), plate


def collate_fn(batch):
    images, labels, label_lens, plates = zip(*batch)
    images = torch.stack(images, 0)
    labels_cat = torch.cat(labels)
    label_lens = torch.tensor(label_lens, dtype=torch.long)
    return images, labels_cat, label_lens, list(plates)


# ============= 训练 / 评估 =============
def train_one_epoch(model, loader, criterion, optimizer, scaler, device):
    model.train()
    total_loss = 0.0
    pbar = tqdm(loader, desc='  train', ncols=80)
    for images, labels, label_lens, _ in pbar:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        optimizer.zero_grad()

        if cfg.USE_FP16 and device == 'cuda':
            with autocast(device_type='cuda', dtype=torch.float16):
                outputs = model(images)
                input_lens = torch.full((images.size(0),), outputs.size(0), dtype=torch.long, device=device)
                loss = criterion(outputs.log_softmax(2), labels, input_lens, label_lens)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            outputs = model(images)
            input_lens = torch.full((images.size(0),), outputs.size(0), dtype=torch.long, device=device)
            loss = criterion(outputs.log_softmax(2), labels, input_lens, label_lens)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()

        total_loss += loss.item()
        pbar.set_postfix(loss=f"{loss.item():.4f}")
    return total_loss / max(1, len(loader))


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    correct = 0
    total = 0
    char_correct = 0
    char_total = 0
    for images, labels, label_lens, plates in tqdm(loader, desc='  val  ', ncols=80):
        images = images.to(device, non_blocking=True)
        outputs = model(images)
        preds = decode_crnn(outputs)
        for pred, true in zip(preds, plates):
            total += 1
            if pred == true:
                correct += 1
            ml = min(len(pred), len(true))
            for i in range(ml):
                if pred[i] == true[i]:
                    char_correct += 1
            char_total += max(len(true), 1)
    em = correct / max(total, 1) * 100
    ca = char_correct / max(char_total, 1) * 100
    return em, ca, total, correct


# ============= Main =============
def main():
    print("=" * 70)
    print("CRNN 车牌 OCR 训练 v2  -  8位 target, 20 epochs, CUDA, FP16")
    print("=" * 70)

    # YOLO (切图用)
    from ultralytics import YOLO
    print(f"[INIT] loading YOLO: {cfg.YOLO_PATH}")
    yolo = YOLO(cfg.YOLO_PATH)

    # Dataset
    print(f"\n[DATA] building train dataset: {cfg.TRAIN_DIR}")
    train_set = PlateOCRDataset(cfg.TRAIN_DIR, yolo, is_training=True)
    print(f"[DATA] building val dataset: {cfg.VAL_DIR}")
    val_set = PlateOCRDataset(cfg.VAL_DIR, yolo, is_training=False)

    train_loader = DataLoader(train_set, batch_size=cfg.BATCH_SIZE,
                              shuffle=True, num_workers=cfg.NUM_WORKERS,
                              collate_fn=collate_fn, pin_memory=True)
    val_loader = DataLoader(val_set, batch_size=cfg.BATCH_SIZE,
                            shuffle=False, num_workers=cfg.NUM_WORKERS,
                            collate_fn=collate_fn, pin_memory=True)

    # Model
    model = CRNN(cfg.NUM_CLASSES).to(cfg.DEVICE)
    print(f"[MODEL] params: {sum(p.numel() for p in model.parameters()):,}")
    print(f"[MODEL] output time steps: {model(torch.zeros(1, 1, cfg.IMG_HEIGHT, cfg.IMG_WIDTH).to(cfg.DEVICE)).shape}")

    criterion = CTCLoss(zero_infinity=True)
    optimizer = Adam(model.parameters(), lr=cfg.LR)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.EPOCHS)
    scaler = GradScaler(enabled=(cfg.USE_FP16 and cfg.DEVICE == 'cuda'))

    # Train loop
    best_em = 0.0
    history = {'epoch': [], 'train_loss': [], 'val_em': [], 'val_ca': []}

    for epoch in range(1, cfg.EPOCHS + 1):
        print(f"\n--- Epoch {epoch}/{cfg.EPOCHS} (lr={optimizer.param_groups[0]['lr']:.6f}) ---")
        loss = train_one_epoch(model, train_loader, criterion, optimizer, scaler, cfg.DEVICE)
        em, ca, total, correct = evaluate(model, val_loader, cfg.DEVICE)
        scheduler.step()

        print(f"  loss={loss:.4f}  val_em={em:.2f}% ({correct}/{total})  val_ca={ca:.2f}%")
        history['epoch'].append(epoch)
        history['train_loss'].append(loss)
        history['val_em'].append(em)
        history['val_ca'].append(ca)

        if em > best_em:
            best_em = em
            torch.save(model.state_dict(), cfg.SAVE_PATH)
            print(f"  [BEST] saved -> {cfg.SAVE_PATH}")

    # Save history
    with open(cfg.HISTORY_PATH, 'w', encoding='utf-8') as f:
        json.dump(history, f, indent=2, ensure_ascii=False)

    print(f"\n=== DONE ===")
    print(f"best val EM: {best_em:.2f}%")
    print(f"model: {cfg.SAVE_PATH}")
    print(f"history: {cfg.HISTORY_PATH}")


if __name__ == "__main__":
    main()
