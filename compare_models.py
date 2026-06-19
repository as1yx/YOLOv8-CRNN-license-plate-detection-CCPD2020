"""
对比多个OCR模型的可视化效果
"""
import os
import cv2
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
from tqdm import tqdm

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

DATA_DIR = r"C:\Users\29335\Desktop\CCPD2020\ccpd_green"
TEST_DIR = os.path.join(DATA_DIR, "test")
VAL_DIR = os.path.join(DATA_DIR, "val")
OUTPUT_DIR = r"C:\Users\29335\Desktop\CCPD2020\yolov3_plate_detection\model_comparison"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 字符集 - 95类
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

BLANK_TOKEN = 0
CHARS = ['_blank_'] + PROVINCES + ALPHABETS + ADS
NUM_CLASSES = len(CHARS)
IMG_HEIGHT = 32
IMG_WIDTH = 128
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

def parse_plate_from_filename(filename):
    name = os.path.basename(filename).split('.')[0]
    parts = name.split('-')
    if len(parts) < 5:
        return None
    nums = parts[4].split('_')
    if len(nums) < 7:
        return None
    try:
        plate = PROVINCES[int(nums[0])] + ALPHABETS[int(nums[1])] + ADS[int(nums[2])]
        for i in range(5):
            plate += ADS[int(nums[3 + i])]
        return plate
    except:
        return None

def decode_prediction(preds):
    preds = preds.permute(1, 0, 2)
    results = []
    for pred in preds:
        decoded = []
        prev = -1
        for p in pred:
            p = p.argmax().item()
            if p != BLANK_TOKEN and p != prev:
                decoded.append(CHARS[p])
            prev = p
        results.append(''.join(decoded))
    return results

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

class CRNN_94(nn.Module):
    """94类CRNN模型"""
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

def recognize_plate(ocr_model, img_path, use_94_classes=False):
    img = cv2.imread(img_path)
    if img is None:
        return "", None
    # 使用YOLO检测车牌区域 - 使用训练时相同的YOLO模型！
    from ultralytics import YOLO
    yolo_model = YOLO(r"C:\Users\29335\Desktop\CCPD2020\yolov3_plate_detection\yolov3_plate\weights\best.pt")
    results = yolo_model(img, conf=0.5)[0]
    if len(results.boxes) > 0:
        x1, y1, x2, y2 = map(int, results.boxes[0].xyxy[0])
        plate_img = img[max(0, y1-2):min(img.shape[0], y2+2), 
                      max(0, x1-2):min(img.shape[1], x2+2)]
    else:
        plate_img = img
    plate_img = cv2.resize(plate_img, (IMG_WIDTH, IMG_HEIGHT))
    plate_img_gray = cv2.cvtColor(plate_img, cv2.COLOR_BGR2GRAY)
    plate_input = plate_img_gray.astype(np.float32) / 255.0
    plate_input = np.expand_dims(plate_input, axis=0)
    plate_tensor = torch.FloatTensor(plate_input).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        outputs = ocr_model(plate_tensor)
        pred = decode_prediction(outputs)[0]
    return pred, plate_img_gray

def test_model(model_path, model_name, is_94_classes=False, num_samples=50):
    """测试单个模型"""
    print(f"\n{'='*60}")
    print(f"Testing: {model_name}")
    print(f"{'='*60}")
    
    # 创建模型
    num_classes = 94 if is_94_classes else 95
    if is_94_classes:
        ocr_model = CRNN_94(num_classes).to(DEVICE)
    else:
        ocr_model = CRNN(num_classes).to(DEVICE)
    
    # 加载权重
    try:
        ocr_model.load_state_dict(torch.load(model_path, map_location=DEVICE, weights_only=False))
        print(f"Model loaded successfully: {model_path}")
    except Exception as e:
        print(f"Error loading model: {e}")
        return None
    
    ocr_model.eval()
    
    # 获取测试图片
    image_files = [f for f in os.listdir(VAL_DIR) if f.endswith(('.jpg', '.png'))][:num_samples]
    
    results_data = []
    for f in tqdm(image_files, desc=f"Recognizing {model_name}"):
        img_path = os.path.join(VAL_DIR, f)
        true_plate = parse_plate_from_filename(f)
        if true_plate is None:
            continue
        pred_plate, plate_img = recognize_plate(ocr_model, img_path, is_94_classes)
        results_data.append({
            'filename': f, 
            'true_plate': true_plate, 
            'pred_plate': pred_plate,
            'plate_img': plate_img, 
            'correct': true_plate == pred_plate
        })
    
    # 计算指标
    correct = sum(1 for d in results_data if d['correct'])
    total = len(results_data)
    accuracy = correct / total * 100 if total > 0 else 0
    
    total_chars, correct_chars = 0, 0
    for d in results_data:
        true, pred = d['true_plate'], d['pred_plate']
        min_len = min(len(true), len(pred))
        correct_chars += sum(1 for i in range(min_len) if true[i] == pred[i])
        total_chars += len(true)
    char_accuracy = correct_chars / total_chars * 100 if total_chars > 0 else 0
    
    print(f"\n{model_name} Results:")
    print(f"  Total Samples: {total}")
    print(f"  Correct: {correct}")
    print(f"  Full Match Accuracy: {accuracy:.2f}%")
    print(f"  Character Accuracy: {char_accuracy:.2f}%")
    
    return {
        'name': model_name,
        'path': model_path,
        'accuracy': accuracy,
        'char_accuracy': char_accuracy,
        'total': total,
        'correct': correct,
        'results': results_data
    }

def create_comparison_visualization(all_results):
    """创建模型对比可视化"""
    print("\nCreating comparison visualization...")
    
    # 创建大图显示所有模型的样例结果
    n_models = len(all_results)
    fig, axes = plt.subplots(n_models, 2, figsize=(20, 6*n_models))
    
    for idx, result in enumerate(all_results):
        if n_models == 1:
            ax_samples = axes[0]
            ax_metrics = axes[1]
        else:
            ax_samples = axes[idx, 0]
            ax_metrics = axes[idx, 1]
        
        # 显示前10个样例
        samples = result['results'][:10]
        for i, sample in enumerate(samples):
            ax_samples.text(0.1, 0.9 - i*0.1, 
                          f"True: {sample['true_plate']} | Pred: {sample['pred_plate']}", 
                          fontsize=10, 
                          color='green' if sample['correct'] else 'red',
                          transform=ax_samples.transAxes)
        ax_samples.set_title(f"{result['name']} - Sample Results", fontsize=14, fontweight='bold')
        ax_samples.axis('off')
        
        # 显示指标
        ax_metrics.text(0.5, 0.8, f"Full Match Accuracy: {result['accuracy']:.2f}%", 
                      fontsize=16, ha='center', transform=ax_metrics.transAxes)
        ax_metrics.text(0.5, 0.6, f"Character Accuracy: {result['char_accuracy']:.2f}%", 
                      fontsize=16, ha='center', transform=ax_metrics.transAxes)
        ax_metrics.text(0.5, 0.4, f"Correct: {result['correct']}/{result['total']}", 
                      fontsize=14, ha='center', transform=ax_metrics.transAxes)
        ax_metrics.set_title(f"{result['name']} - Metrics", fontsize=14, fontweight='bold')
        ax_metrics.axis('off')
    
    plt.tight_layout()
    output_path = os.path.join(OUTPUT_DIR, "model_comparison.png")
    plt.savefig(output_path, dpi=100, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"Saved: {output_path}")
    
    # 创建柱状图对比
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    model_names = [r['name'] for r in all_results]
    full_acc = [r['accuracy'] for r in all_results]
    char_acc = [r['char_accuracy'] for r in all_results]
    
    axes[0].bar(model_names, full_acc, color='steelblue')
    axes[0].set_ylim(0, 100)
    axes[0].set_ylabel('Accuracy (%)')
    axes[0].set_title('Full Match Accuracy Comparison')
    for i, v in enumerate(full_acc):
        axes[0].text(i, v + 1, f'{v:.2f}%', ha='center', fontsize=10)
    
    axes[1].bar(model_names, char_acc, color='darkorange')
    axes[1].set_ylim(0, 100)
    axes[1].set_ylabel('Accuracy (%)')
    axes[1].set_title('Character Accuracy Comparison')
    for i, v in enumerate(char_acc):
        axes[1].text(i, v + 1, f'{v:.2f}%', ha='center', fontsize=10)
    
    plt.tight_layout()
    output_path2 = os.path.join(OUTPUT_DIR, "accuracy_comparison.png")
    plt.savefig(output_path2, dpi=100, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"Saved: {output_path2}")

def main():
    print("=" * 60)
    print("OCR Model Comparison")
    print("=" * 60)
    
    MODEL_DIR = r"C:\Users\29335\Desktop\CCPD2020\yolov3_plate_detection\ocr_model"
    
    # 定义要测试的模型
    models = [
        (os.path.join(MODEL_DIR, "best_ocr.pt"), "best_ocr (95类)", False),
        (os.path.join(MODEL_DIR, "last_ocr_old94.pt"), "last_ocr_old94 (94类)", True),
        (os.path.join(MODEL_DIR, "last_ocr_old.pt"), "last_ocr_old (94类)", True),
    ]
    
    all_results = []
    for model_path, model_name, is_94 in models:
        if os.path.exists(model_path):
            result = test_model(model_path, model_name, is_94, num_samples=50)
            if result:
                all_results.append(result)
        else:
            print(f"Model not found: {model_path}")
    
    if all_results:
        create_comparison_visualization(all_results)
        
        # 生成报告
        report_path = os.path.join(OUTPUT_DIR, "comparison_report.txt")
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write("=" * 60 + "\n")
            f.write("OCR Model Comparison Report\n")
            f.write("=" * 60 + "\n\n")
            for result in all_results:
                f.write(f"Model: {result['name']}\n")
                f.write(f"Path: {result['path']}\n")
                f.write(f"Full Match Accuracy: {result['accuracy']:.2f}%\n")
                f.write(f"Character Accuracy: {result['char_accuracy']:.2f}%\n")
                f.write(f"Correct: {result['correct']}/{result['total']}\n")
                f.write("-" * 40 + "\n")
        print(f"\nReport saved: {report_path}")
    
    print("\n" + "=" * 60)
    print(f"Comparison Complete! Output: {OUTPUT_DIR}")
    print("=" * 60)

if __name__ == "__main__":
    main()