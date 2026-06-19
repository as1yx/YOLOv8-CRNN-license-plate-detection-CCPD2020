"""
车牌OCR识别模型训练
使用CCPD数据集训练专门的CRNN模型
"""
import os
import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.optim import Adam
from torch.nn import CTCLoss
import random
from tqdm import tqdm
import json
import string

# ========== 配置 ==========
class Config:
    # 数据路径
    DATA_DIR = r"C:\Users\29335\Desktop\CCPD2020\ccpd_green"
    TRAIN_DIR = os.path.join(DATA_DIR, "train")
    VAL_DIR = os.path.join(DATA_DIR, "val")
    
    # 模型保存路径
    MODEL_DIR = r"C:\Users\29335\Desktop\CCPD2020\yolov3_plate_detection\ocr_model"
    os.makedirs(MODEL_DIR, exist_ok=True)
    
    # 字符集 - 正确的CCPD2020字符映射 (无重复)
    PROVINCES = ["皖", "沪", "津", "渝", "冀", "晋", "蒙", "辽", "吉", "黑", 
                 "苏", "浙", "京", "闽", "赣", "鲁", "豫", "鄂", "湘", "粤", 
                 "桂", "琼", "川", "贵", "云", "藏", "陕", "甘", "青", "宁", 
                 "新", "警", "学", "O"]  # 34类
    
    ALPHABETS = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'J', 'K', 
                 'L', 'M', 'N', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 
                 'W', 'X', 'Y', 'Z', 'O']  # 25类 (不含I)
    
    # 后五位字符（字母+数字，共34类 + O）
    ADS = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'J', 'K', 
           'L', 'M', 'N', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 
           'W', 'X', 'Y', 'Z', '0', '1', '2', '3', '4', '5', 
           '6', '7', '8', '9', 'O']  # 35类
    
    # 构建字符表
    BLANK_TOKEN = 0  # CTC空白符
    CHARS = ['_blank_'] + PROVINCES + ALPHABETS + ADS
    NUM_CLASSES = len(CHARS)
    
    # 训练参数
    IMG_HEIGHT = 32
    IMG_WIDTH = 128
    BATCH_SIZE = 64
    EPOCHS = 5
    LR = 0.001
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

cfg = Config()
print(f"字符集大小: {cfg.NUM_CLASSES}")
print(f"  PROVINCES: {len(cfg.PROVINCES)}")
print(f"  ALPHABETS: {len(cfg.ALPHABETS)}")
print(f"  ADS: {len(cfg.ADS)}")

def parse_plate_from_filename(filename):
    """从文件名解析车牌"""
    name = os.path.basename(filename).split('.')[0]
    parts = name.split('-')
    if len(parts) < 5:
        return None
    
    nums = parts[4].split('_')
    if len(nums) < 7:
        return None
    
    try:
        plate = cfg.PROVINCES[int(nums[0])] + cfg.ALPHABETS[int(nums[1])] + cfg.ADS[int(nums[2])]
        for i in range(5):
            plate += cfg.ADS[int(nums[3 + i])]
        return plate
    except:
        return None

def encode_label(label):
    """将标签转换为数字序列"""
    encoded = []
    for ch in label:
        if ch in cfg.CHARS:
            encoded.append(cfg.CHARS.index(ch))
        else:
            encoded.append(cfg.BLANK_TOKEN)
    return encoded

def decode_prediction(preds, raw=True):
    """解码预测结果"""
    if raw:
        preds = preds.permute(1, 0, 2)
    
    results = []
    for pred in preds:
        decoded = []
        prev = -1
        for p in pred:
            p = p.argmax().item()
            if p != cfg.BLANK_TOKEN and p != prev:
                decoded.append(cfg.CHARS[p])
            prev = p
        results.append(''.join(decoded))
    return results

class PlateOCRDataset(Dataset):
    def __init__(self, image_dir, yolo_model, max_samples=None):
        self.image_dir = image_dir
        self.yolo_model = yolo_model
        self.image_files = [f for f in os.listdir(image_dir) if f.endswith(('.jpg', '.png'))]
        if max_samples:
            self.image_files = self.image_files[:max_samples]
    
    def __len__(self):
        return len(self.image_files)
    
    def __getitem__(self, idx):
        filename = self.image_files[idx]
        img_path = os.path.join(self.image_dir, filename)
        
        plate = parse_plate_from_filename(filename)
        if plate is None:
            plate = "皖A00000"
        
        img = cv2.imread(img_path)
        if img is None:
            img = np.zeros((32, 128, 3), dtype=np.uint8)
        
        results = self.yolo_model(img, conf=0.5)[0]
        if len(results.boxes) > 0:
            x1, y1, x2, y2 = map(int, results.boxes[0].xyxy[0])
            plate_img = img[max(0, y1-2):min(img.shape[0], y2+2), 
                          max(0, x1-2):min(img.shape[1], x2+2)]
        else:
            plate_img = img
        
        plate_img = cv2.resize(plate_img, (cfg.IMG_WIDTH, cfg.IMG_HEIGHT))
        plate_img = cv2.cvtColor(plate_img, cv2.COLOR_BGR2GRAY)
        plate_img = plate_img.astype(np.float32) / 255.0
        plate_img = np.expand_dims(plate_img, axis=0)
        
        label = encode_label(plate)
        
        return torch.FloatTensor(plate_img), torch.LongTensor(label), len(label), plate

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

def train_one_epoch(model, train_loader, criterion, optimizer, device):
    model.train()
    total_loss = 0
    
    for images, labels, label_lengths, _ in tqdm(train_loader, desc="Training"):
        images = images.to(device)
        labels = labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(images)
        
        input_lengths = torch.full((images.size(0),), outputs.size(0), dtype=torch.long)
        
        loss = criterion(outputs.log_softmax(2), labels, input_lengths, label_lengths)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
    
    return total_loss / len(train_loader)

def evaluate(model, val_loader, device):
    model.eval()
    correct = 0
    total = 0
    char_correct = 0
    char_total = 0
    
    with torch.no_grad():
        for images, labels, label_lengths, plates in tqdm(val_loader, desc="Evaluating"):
            images = images.to(device)
            outputs = model(images)
            
            preds = decode_prediction(outputs)
            
            for pred, true in zip(preds, plates):
                total += 1
                if pred == true:
                    correct += 1
                min_len = min(len(pred), len(true))
                char_correct += sum(1 for i in range(min_len) if pred[i] == true[i])
                char_total += len(true)
    
    return correct, total, char_correct, char_total

def main():
    print("=" * 60)
    print("车牌OCR识别模型训练")
    print("=" * 60)
    
    print(f"训练设备: {cfg.DEVICE}")
    
    print("\n加载YOLO检测模型...")
    from ultralytics import YOLO
    yolo_path = r"C:\Users\29335\Desktop\CCPD2020\yolov3_plate_detection\yolov3_plate\weights\best.pt"
    yolo_model = YOLO(yolo_path)
    
    print("\n准备数据集...")
    train_dataset = PlateOCRDataset(cfg.TRAIN_DIR, yolo_model)
    val_dataset = PlateOCRDataset(cfg.VAL_DIR, yolo_model)
    
    print(f"训练集: {len(train_dataset)} 张图片")
    print(f"验证集: {len(val_dataset)} 张图片")
    
    train_loader = DataLoader(train_dataset, batch_size=cfg.BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=cfg.BATCH_SIZE, shuffle=False, num_workers=0)
    
    print("\n创建CRNN模型...")
    model = CRNN(cfg.NUM_CLASSES).to(cfg.DEVICE)
    print(f"模型参数量: {sum(p.numel() for p in model.parameters()):,}")
    
    criterion = CTCLoss(zero_infinity=True)
    optimizer = Adam(model.parameters(), lr=cfg.LR)
    
    best_acc = 0
    history = {'train_loss': [], 'val_acc': [], 'char_acc': []}
    
    for epoch in range(cfg.EPOCHS):
        print(f"\nEpoch {epoch+1}/{cfg.EPOCHS}")
        print("-" * 40)
        
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, cfg.DEVICE)
        correct, total, char_correct, char_total = evaluate(model, val_loader, cfg.DEVICE)
        
        val_acc = correct / total * 100 if total > 0 else 0
        char_acc = char_correct / char_total * 100 if char_total > 0 else 0
        
        print(f"Train Loss: {train_loss:.4f}")
        print(f"Val Accuracy: {val_acc:.2f}% ({correct}/{total})")
        print(f"Char Accuracy: {char_acc:.2f}%")
        
        history['train_loss'].append(train_loss)
        history['val_acc'].append(val_acc)
        history['char_acc'].append(char_acc)
        
        if val_acc > best_acc:
            best_acc = val_acc
            save_path = os.path.join(cfg.MODEL_DIR, 'best_ocr.pt')
            torch.save(model.state_dict(), save_path)
            print(f"最佳模型已保存: {save_path}")
    
    history_path = os.path.join(cfg.MODEL_DIR, 'training_history.json')
    with open(history_path, 'w', encoding='utf-8') as f:
        json.dump(history, f, indent=2)
    
    print("\n" + "=" * 60)
    print(f"训练完成! 最佳准确率: {best_acc:.2f}%")
    print(f"模型保存位置: {cfg.MODEL_DIR}")
    print("=" * 60)

if __name__ == "__main__":
    main()
