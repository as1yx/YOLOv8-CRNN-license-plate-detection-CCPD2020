"""
车牌OCR识别评估
使用训练好的CRNN模型进行识别
"""
import os
import cv2
import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
import string
from ultralytics import YOLO

# ========== 配置 ==========
class Config:
    DATA_DIR = r"C:\Users\29335\Desktop\CCPD2020\ccpd_green"
    TEST_DIR = os.path.join(DATA_DIR, "test")
    VAL_DIR = os.path.join(DATA_DIR, "val")
    MODEL_DIR = r"C:\Users\29335\Desktop\CCPD2020\yolov3_plate_detection\ocr_model"
    
    # 正确的CCPD2020字符映射
    PROVINCES = ["皖", "沪", "津", "渝", "冀", "晋", "蒙", "辽", "吉", "黑", 
                 "苏", "浙", "京", "闽", "赣", "鲁", "豫", "鄂", "湘", "粤", 
                 "桂", "琼", "川", "贵", "云", "藏", "陕", "甘", "青", "宁", 
                 "新", "警", "学", "O"]  # 34类
    
    ALPHABETS = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'J', 'K', 
                 'L', 'M', 'N', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 
                 'W', 'X', 'Y', 'Z', 'O']  # 25类
    
    ADS = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'J', 'K', 
           'L', 'M', 'N', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 
           'W', 'X', 'Y', 'Z', '0', '1', '2', '3', '4', '5', 
           '6', '7', '8', '9', 'O']  # 35类
    
    BLANK_TOKEN = 0
    CHARS = ['_blank_'] + PROVINCES + ALPHABETS + ADS
    NUM_CLASSES = len(CHARS)
    
    IMG_HEIGHT = 32
    IMG_WIDTH = 128
    BATCH_SIZE = 64
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

cfg = Config()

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
        # 正确的解析逻辑
        plate = cfg.PROVINCES[int(nums[0])] + cfg.ALPHABETS[int(nums[1])] + cfg.ADS[int(nums[2])]
        for i in range(5):
            plate += cfg.ADS[int(nums[3 + i])]
        return plate
    except:
        return None

def decode_prediction(preds):
    """解码预测结果"""
    preds = preds.permute(1, 0, 2)  # (N, T, C)
    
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

# ========== CRNN模型 ==========
class CRNN(torch.nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        
        self.cnn = torch.nn.Sequential(
            torch.nn.Conv2d(1, 64, 3, 1, 1), torch.nn.BatchNorm2d(64), torch.nn.ReLU(), torch.nn.MaxPool2d(2, 2),
            torch.nn.Conv2d(64, 128, 3, 1, 1), torch.nn.BatchNorm2d(128), torch.nn.ReLU(), torch.nn.MaxPool2d(2, 2),
            torch.nn.Conv2d(128, 256, 3, 1, 1), torch.nn.BatchNorm2d(256), torch.nn.ReLU(), 
            torch.nn.Conv2d(256, 256, 3, 1, 1), torch.nn.BatchNorm2d(256), torch.nn.ReLU(), 
            torch.nn.MaxPool2d((2, 2), (2, 1)),
            torch.nn.Conv2d(256, 512, 3, 1, 1), torch.nn.BatchNorm2d(512), torch.nn.ReLU(),
            torch.nn.Conv2d(512, 512, 3, 1, 1), torch.nn.BatchNorm2d(512), torch.nn.ReLU(),
            torch.nn.MaxPool2d((2, 2), (2, 1)),
            torch.nn.Conv2d(512, 512, 2, 1, 0), torch.nn.BatchNorm2d(512), torch.nn.ReLU(),
        )
        
        self.rnn = torch.nn.LSTM(512, 256, bidirectional=True, batch_first=False, num_layers=2)
        
        self.fc = torch.nn.Linear(512, num_classes)
    
    def forward(self, x):
        conv = self.cnn(x)
        conv = conv.squeeze(2)
        conv = conv.permute(2, 0, 1)
        rnn_out, _ = self.rnn(conv)
        output = self.fc(rnn_out)
        return output

# ========== 数据集 ==========
class PlateTestDataset(Dataset):
    def __init__(self, image_dir, yolo_model):
        self.yolo_model = yolo_model
        self.samples = []
        
        for f in os.listdir(image_dir):
            if f.endswith(('.jpg', '.png', '.JPG', '.PNG')):
                plate = parse_plate_from_filename(f)
                if plate and len(plate) == 8:
                    self.samples.append((os.path.join(image_dir, f), plate))
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        img = cv2.imread(img_path)
        
        if img is None:
            return torch.zeros(1, cfg.IMG_HEIGHT, cfg.IMG_WIDTH), label
        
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
        
        return torch.FloatTensor(plate_img), label

def evaluate():
    print("=" * 50)
    print("车牌OCR识别评估")
    print("=" * 50)
    
    # 加载YOLO模型
    print("\n加载YOLO检测模型...")
    from ultralytics import YOLO
    yolo_path = r"C:\Users\29335\Desktop\CCPD2020\yolov3_plate_detection\yolov3_plate\weights\best.pt"
    yolo_model = YOLO(yolo_path)
    
    # 加载OCR模型
    print("加载OCR模型...")
    ocr_model = CRNN(cfg.NUM_CLASSES).to(cfg.DEVICE)
    model_path = os.path.join(cfg.MODEL_DIR, 'best_ocr.pt')
    
    if not os.path.exists(model_path):
        print(f"错误: 模型文件不存在 {model_path}")
        return
    
    ocr_model.load_state_dict(torch.load(model_path, map_location=cfg.DEVICE, weights_only=False))
    ocr_model.eval()
    print(f"设备: {cfg.DEVICE}")
    
    # 评估函数
    def evaluate_dataset(name, image_dir):
        dataset = PlateTestDataset(image_dir, yolo_model)
        print(f"\n{name}: {len(dataset)} 张图片")
        
        correct = 0
        total = 0
        char_correct = 0
        char_total = 0
        
        with torch.no_grad():
            for i in range(0, len(dataset), cfg.BATCH_SIZE):
                batch_samples = []
                texts = []
                
                for j in range(i, min(i + cfg.BATCH_SIZE, len(dataset))):
                    img, text = dataset[j]
                    batch_samples.append(img)
                    texts.append(text)
                
                images = torch.stack(batch_samples).to(cfg.DEVICE)
                outputs = ocr_model(images)
                preds = decode_prediction(outputs)
                
                for pred, true in zip(preds, texts):
                    total += 1
                    if pred == true:
                        correct += 1
                    else:
                        pass  # 调试用: print(f"错误: {true} -> {pred}")
                    
                    # 字符级准确率
                    min_len = min(len(pred), len(true))
                    for k in range(min_len):
                        if pred[k] == true[k]:
                            char_correct += 1
                    char_total += len(true)
        
        acc = correct / total * 100 if total > 0 else 0
        char_acc = char_correct / char_total * 100 if char_total > 0 else 0
        print(f"  完全匹配准确率: {acc:.2f}% ({correct}/{total})")
        print(f"  字符准确率: {char_acc:.2f}%")
        
        return {
            'accuracy': acc,
            'char_accuracy': char_acc,
            'correct': correct,
            'total': total
        }
    
    # 评估验证集和测试集
    val_results = evaluate_dataset("验证集", cfg.VAL_DIR)
    test_results = evaluate_dataset("测试集", cfg.TEST_DIR)
    
    # 总体结果
    total_correct = val_results['correct'] + test_results['correct']
    total_samples = val_results['total'] + test_results['total']
    
    print("\n" + "=" * 50)
    print("总体评估结果")
    print("=" * 50)
    print(f"总样本数: {total_samples}")
    print(f"完全匹配准确率: {total_correct/total_samples*100:.2f}% ({total_correct}/{total_samples})")

if __name__ == "__main__":
    evaluate()
