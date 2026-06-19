import os
import cv2
import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
import string
from tqdm import tqdm
from ultralytics import YOLO

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

class Config:
    DATA_DIR = r"C:\Users\29335\Desktop\CCPD2020\ccpd_green"
    TEST_DIR = os.path.join(DATA_DIR, "test")
    VAL_DIR = os.path.join(DATA_DIR, "val")
    MODEL_DIR = r"C:\Users\29335\Desktop\CCPD2020\yolov3_plate_detection\ocr_model"
    OUTPUT_DIR = r"C:\Users\29335\Desktop\CCPD2020\yolov3_plate_detection\visualization"
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    PROVINCES = ["皖", "沪", "津", "渝", "冀", "晋", "蒙", "辽", "吉", "黑", "苏", "浙", "京", "闽", "赣", "鲁", "豫", "鄂", "湘", "粤", "桂", "琼", "川", "贵", "云", "藏", "陕", "甘", "青", "宁", "新"]
    ALPHABETS = list(string.ascii_uppercase)
    ADS = list(string.ascii_uppercase) + list(string.digits)
    
    BLANK_TOKEN = 0
    CHARS = ['_blank_'] + PROVINCES + ALPHABETS + ADS
    NUM_CLASSES = len(CHARS)
    
    IMG_HEIGHT = 32
    IMG_WIDTH = 128
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

cfg = Config()

def parse_plate_from_filename(filename):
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

def decode_prediction(preds):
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

class CRNN(torch.nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.cnn = torch.nn.Sequential(
            torch.nn.Conv2d(1, 64, 3, 1, 1), torch.nn.BatchNorm2d(64), torch.nn.ReLU(), torch.nn.MaxPool2d(2, 2),
            torch.nn.Conv2d(64, 128, 3, 1, 1), torch.nn.BatchNorm2d(128), torch.nn.ReLU(), torch.nn.MaxPool2d(2, 2),
            torch.nn.Conv2d(128, 256, 3, 1, 1), torch.nn.BatchNorm2d(256), torch.nn.ReLU(), torch.nn.MaxPool2d((2, 2), (2, 1)),
            torch.nn.Conv2d(256, 512, 3, 1, 1), torch.nn.BatchNorm2d(512), torch.nn.ReLU(), torch.nn.MaxPool2d((2, 2), (2, 1)),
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

def load_models():
    print("加载模型...")
    yolo_path = r"C:\Users\29335\Desktop\CCPD2020\yolov3_plate_detection\yolov3_plate\weights\best.pt"
    yolo_model = YOLO(yolo_path)
    
    ocr_model = CRNN(cfg.NUM_CLASSES).to(cfg.DEVICE)
    model_path = os.path.join(cfg.MODEL_DIR, 'best_ocr.pt')
    if os.path.exists(model_path):
        ocr_model.load_state_dict(torch.load(model_path, map_location=cfg.DEVICE, weights_only=False))
    ocr_model.eval()
    
    return yolo_model, ocr_model

def recognize_plate(yolo_model, ocr_model, img_path):
    img = cv2.imread(img_path)
    if img is None:
        return "", None
    
    results = yolo_model(img, conf=0.5)[0]
    if len(results.boxes) > 0:
        x1, y1, x2, y2 = map(int, results.boxes[0].xyxy[0])
        plate_img = img[max(0, y1-2):min(img.shape[0], y2+2), 
                      max(0, x1-2):min(img.shape[1], x2+2)]
    else:
        plate_img = img
    
    plate_img = cv2.resize(plate_img, (cfg.IMG_WIDTH, cfg.IMG_HEIGHT))
    plate_img_gray = cv2.cvtColor(plate_img, cv2.COLOR_BGR2GRAY)
    plate_input = plate_img_gray.astype(np.float32) / 255.0
    plate_input = np.expand_dims(plate_input, axis=0)
    plate_tensor = torch.FloatTensor(plate_input).unsqueeze(0).to(cfg.DEVICE)
    
    with torch.no_grad():
        outputs = ocr_model(plate_tensor)
        pred = decode_prediction(outputs)[0]
    
    return pred, plate_img_gray

def create_batch_visualization(yolo_model, ocr_model, image_dir, num_samples=100, filename="batch_results.png"):
    print(f"\n创建批量可视化结果 ({num_samples}张图片)...")
    
    image_files = [f for f in os.listdir(image_dir) if f.endswith(('.jpg', '.png'))][:num_samples]
    
    results_data = []
    for f in tqdm(image_files, desc="识别中"):
        img_path = os.path.join(image_dir, f)
        true_plate = parse_plate_from_filename(f)
        if true_plate is None:
            continue
        
        pred_plate, plate_img = recognize_plate(yolo_model, ocr_model, img_path)
        results_data.append({
            'filename': f,
            'true_plate': true_plate,
            'pred_plate': pred_plate,
            'plate_img': plate_img,
            'correct': true_plate == pred_plate
        })
    
    rows = 10
    cols = 10
    fig, axes = plt.subplots(rows, cols, figsize=(40, 40))
    fig.suptitle('车牌OCR识别结果对比\n绿色=正确 | 红色=错误', fontsize=24, fontweight='bold')
    
    for idx, data in enumerate(results_data):
        if idx >= rows * cols:
            break
        row = idx // cols
        col = idx % cols
        ax = axes[row, col]
        
        if data['plate_img'] is not None:
            ax.imshow(data['plate_img'], cmap='gray')
        
        color = 'green' if data['correct'] else 'red'
        title = f"真:{data['true_plate']}\n识:{data['pred_plate']}"
        ax.set_title(title, fontsize=8, color=color, fontweight='bold')
        ax.axis('off')
    
    for idx in range(len(results_data), rows * cols):
        row = idx // cols
        col = idx % cols
        axes[row, col].axis('off')
    
    plt.tight_layout()
    output_path = os.path.join(cfg.OUTPUT_DIR, filename)
    plt.savefig(output_path, dpi=100, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"批量结果图保存至: {output_path}")
    return results_data

def create_error_analysis(results_data, filename="error_analysis.png"):
    print("\n创建错误分析...")
    errors = [d for d in results_data if not d['correct']]
    
    fig, axes = plt.subplots(2, 2, figsize=(20, 16))
    
    ax1 = axes[0, 0]
    char_positions = {i: 0 for i in range(8)}
    for e in errors:
        true = e['true_plate']
        pred = e['pred_plate']
        for i in range(min(len(true), len(pred))):
            if true[i] != pred[i]:
                char_positions[i] += 1
    ax1.bar(char_positions.keys(), char_positions.values(), color='coral')
    ax1.set_xlabel('字符位置')
    ax1.set_ylabel('错误次数')
    ax1.set_title('各位置字符错误分布')
    ax1.set_xticks(range(8))
    ax1.set_xticklabels([f'位{i+1}' for i in range(8)])
    
    ax2 = axes[0, 1]
    error_chars = {}
    for e in errors:
        true = e['true_plate']
        pred = e['pred_plate']
        for i in range(min(len(true), len(pred))):
            if true[i] != pred[i]:
                key = f"{true[i]}->{pred[i]}"
                error_chars[key] = error_chars.get(key, 0) + 1
    top_errors = sorted(error_chars.items(), key=lambda x: x[1], reverse=True)[:10]
    if top_errors:
        chars, counts = zip(*top_errors)
        ax2.barh(chars, counts, color='salmon')
        ax2.set_xlabel('错误次数')
        ax2.set_title('最常见错误类型')
    
    ax3 = axes[1, 0]
    correct = sum(1 for d in results_data if d['correct'])
    incorrect = len(results_data) - correct
    ax3.pie([correct, incorrect], labels=[f'正确\n{correct}', f'错误\n{incorrect}'], 
            colors=['lightgreen', 'lightcoral'], autopct='%1.1f%%', startangle=90)
    ax3.set_title('识别准确率分布')
    
    ax4 = axes[1, 1]
    lengths = [len(d['pred_plate']) for d in results_data]
    true_lengths = [len(d['true_plate']) for d in results_data]
    ax4.hist([true_lengths, lengths], label=['真实长度', '识别长度'], 
            bins=[6,7,8,9,10,11], alpha=0.7, color=['green', 'blue'])
    ax4.set_xlabel('车牌长度')
    ax4.set_ylabel('数量')
    ax4.set_title('车牌长度分布')
    ax4.legend()
    
    plt.tight_layout()
    output_path = os.path.join(cfg.OUTPUT_DIR, filename)
    plt.savefig(output_path, dpi=100, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"错误分析图保存至: {output_path}")
    return errors

def create_metrics_summary(results_data, filename="metrics_summary.png"):
    print("\n创建性能指标汇总...")
    
    correct = sum(1 for d in results_data if d['correct'])
    total = len(results_data)
    accuracy = correct / total * 100 if total > 0 else 0
    
    total_chars = 0
    correct_chars = 0
    for d in results_data:
        true = d['true_plate']
        pred = d['pred_plate']
        min_len = min(len(true), len(pred))
        correct_chars += sum(1 for i in range(min_len) if true[i] == pred[i])
        total_chars += len(true)
    
    char_accuracy = correct_chars / total_chars * 100 if total_chars > 0 else 0
    
    position_correct = {i: 0 for i in range(8)}
    position_total = {i: 0 for i in range(8)}
    for d in results_data:
        true = d['true_plate']
        pred = d['pred_plate']
        for i in range(8):
            if i < len(true):
                position_total[i] += 1
                if i < len(pred) and true[i] == pred[i]:
                    position_correct[i] += 1
    
    position_accuracy = {i: position_correct[i]/position_total[i]*100 if position_total[i] > 0 else 0 
                         for i in range(8)}
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    ax1 = axes[0, 0]
    metrics_names = ['完全匹配准确率', '字符准确率']
    values = [accuracy, char_accuracy]
    bars = ax1.bar(metrics_names, values, color=['steelblue', 'darkorange'])
    ax1.set_ylim(0, 100)
    ax1.set_ylabel('准确率 (%)')
    ax1.set_title('OCR识别性能指标')
    for bar, val in zip(bars, values):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1, 
                f'{val:.2f}%', ha='center', fontsize=14, fontweight='bold')
    
    ax2 = axes[0, 1]
    positions = [f'位{i+1}' for i in range(8)]
    acc_values = [position_accuracy[i] for i in range(8)]
    bars = ax2.bar(positions, acc_values, color='teal')
    ax2.set_ylim(0, 100)
    ax2.set_xlabel('字符位置')
    ax2.set_ylabel('准确率 (%)')
    ax2.set_title('各位置识别准确率')
    ax2.axhline(y=accuracy, color='r', linestyle='--', label=f'总体准确率: {accuracy:.1f}%')
    ax2.legend()
    
    ax3 = axes[1, 0]
    error_list = [d for d in results_data if not d['correct']][:20]
    if error_list:
        y_positions = list(range(len(error_list)))
        texts = [f"真:{e['true_plate']} 识:{e['pred_plate']}" for e in error_list]
        ax3.set_xlim(0, 1)
        ax3.set_ylim(-1, len(error_list))
        for i, (text, y) in enumerate(zip(texts, y_positions)):
            ax3.text(0.5, y, text, fontsize=9, ha='center', va='center',
                    bbox=dict(boxstyle='round', facecolor='mistyrose', alpha=0.8))
        ax3.set_title('错误识别样本 (前20个)')
ax3.axis('off')
    
    ax4 = axes[1, 1]
    correct_samples = [d for d in results_data if d['correct']][:20]
    if correct_samples:
        y_positions = list(range(len(correct_samples)))
        texts = [f"{e['pred_plate']}" for e in correct_samples]
        ax4.set_xlim(0, 1)
        ax4.set_ylim(-1, len(correct_samples))
        for i, (text, y) in enumerate(zip(texts, y_positions)):
            ax4.text(0.5, y, text, fontsize=9, ha='center', va='center',
                    bbox=dict(boxstyle='round', facecolor='honeydew', alpha=0.8))
        ax4.set_title('正确识别样本 (前20个)')
        ax4.axis('off')
    
    plt.tight_layout()
    output_path = os.path.join(cfg.OUTPUT_DIR, filename)
    plt.savefig(output_path, dpi=100, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"性能指标汇总图保存至: {output_path}")
    
    return {
        'accuracy': accuracy,
        'char_accuracy': char_accuracy,
        'total': total,
        'correct': correct,
        'position_accuracy': position_accuracy
    }

def generate_report(results_data, metrics, filename="report.txt"):
    output_path = os.path.join(cfg.OUTPUT_DIR, filename)
    
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write("=" * 60 + "\n")
        f.write("车牌OCR识别结果报告\n")
        f.write("=" * 60 + "\n\n")
        
        f.write(f"总样本数: {metrics['total']}\n")
        f.write(f"正确识别: {metrics['correct']}\n")
        f.write(f"错误识别: {metrics['total'] - metrics['correct']}\n")
        f.write(f"完全匹配准确率: {metrics['accuracy']:.2f}%\n")
        f.write(f"字符准确率: {metrics['char_accuracy']:.2f}%\n\n")
        
        f.write("各位置准确率:\n")
        for i in range(8):
            f.write(f"  位{i+1}: {metrics['position_accuracy'][i]:.2f}%\n")
        
        f.write("\n" + "=" * 60 + "\n")
        f.write("错误识别详情:\n")
        f.write("=" * 60 + "\n")
        errors = [d for d in results_data if not d['correct']]
        for e in errors[:50]:
            f.write(f"  图片: {e['filename']}\n")
            f.write(f"    真实车牌: {e['true_plate']}\n")
            f.write(f"    识别结果: {e['pred_plate']}\n\n")
    
    print(f"文字报告保存至: {output_path}")
    return output_path

def main():
    print("=" * 60)
    print("车牌OCR识别结果可视化")
    print("=" * 60)
    
    yolo_model, ocr_model = load_models()
    
    val_results = create_batch_visualization(yolo_model, ocr_model, cfg.VAL_DIR, 
                                             num_samples=100, filename="val_batch_results.png")
    
    test_results = create_batch_visualization(yolo_model, ocr_model, cfg.TEST_DIR, 
                                            num_samples=100, filename="test_batch_results.png")
    
    all_results = val_results + test_results
    
    create_error_analysis(all_results)
    
    metrics = create_metrics_summary(all_results)
    
    generate_report(all_results, metrics)
    
    print("\n" + "=" * 60)
    print("可视化完成!")
    print(f"输出目录: {cfg.OUTPUT_DIR}")
    print("=" * 60)

if __name__ == "__main__":
    main()
