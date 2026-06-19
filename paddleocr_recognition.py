"""
基于PaddleOCR的车牌识别评估脚本
使用PaddleOCR进行车牌文字识别，计算F1、查准率、召回率等指标
"""
import os
import re
import shutil
from paddleocr import PaddleOCR
from tqdm import tqdm
import numpy as np

# 车牌字符映射
provinces = ["皖", "沪", "津", "渝", "冀", "晋", "蒙", "辽", "吉", "黑", "苏", "浙", "京", "闽", "赣", "鲁", "豫", "鄂", "湘", "粤", "桂", "琼", "川", "贵", "云", "藏", "陕", "甘", "青", "宁", "新"]
alphabets = ["A", "B", "C", "D", "E", "F", "G", "H", "J", "K", "L", "M", "N", "P", "Q", "R", "S", "T", "U", "V", "W", "X", "Y", "Z"]
ads = ["A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M", "N", "O", "P", "Q", "R", "S", "T", "U", "V", "W", "X", "Y", "Z", "0", "1", "2", "3", "4", "5", "6", "7", "8", "9"]

def parse_true_plate(filename):
    """从文件名解析真实车牌"""
    try:
        name = os.path.basename(filename).split('.')[0]
        parts = name.split('-')
        if len(parts) < 5:
            return None
        plate_info = parts[4]
        nums = plate_info.split('_')
        if len(nums) < 7:
            return None
        # 车牌格式: 省份_字母_城市_车牌号(5位)
        plate = f"{provinces[int(nums[0])]}{alphabets[int(nums[1])]}{ads[int(nums[2])]}"
        for i in range(5):
            plate += ads[int(nums[3 + i])]
        return plate
    except:
        return None

def clean_ocr_result(text):
    """清理OCR识别结果"""
    if text is None:
        return ""
    text = str(text).upper()
    # 只保留车牌字符
    text = re.sub(r'[^皖沪津渝冀晋蒙辽吉黑苏浙京闽赣鲁豫鄂湘粤桂琼川贵云藏陕甘青宁新ABCDEFGHJKLMNPQRSTUVWXYZ0123456789]', '', text)
    return text

def initialize_ocr():
    """初始化PaddleOCR"""
    print("正在初始化PaddleOCR...")
    ocr = PaddleOCR(
        use_textline_orientation=True,
        lang='ch'
    )
    print("PaddleOCR初始化完成")
    return ocr

def recognize_plate(ocr, image_path):
    """识别车牌"""
    try:
        result = ocr.ocr(image_path, cls=True)
        if result and result[0]:
            texts = []
            for line in result[0]:
                if line and len(line) >= 2:
                    text = line[1][0]
                    conf = line[1][1]
                    if conf > 0.5:  # 置信度阈值
                        texts.append((text, conf))
            # 按位置排序（左到右）
            texts.sort(key=lambda x: x[0])
            return "".join([t[0] for t in texts])
    except Exception as e:
        pass
    return ""

def evaluate_dataset(ocr, image_dir, max_images=None):
    """评估数据集"""
    image_files = []
    for f in os.listdir(image_dir):
        if f.endswith(('.jpg', '.png', '.JPG', '.PNG')):
            image_files.append(os.path.join(image_dir, f))
    
    if max_images:
        image_files = image_files[:max_images]
    
    print(f"评估目录: {image_dir}")
    print(f"图片数量: {len(image_files)}")
    
    results = {
        'total': 0,
        'exact_match': 0,
        'char_correct': 0,
        'char_total': 0,
        'tp': 0,  # True Positive
        'fp': 0,  # False Positive
        'fn': 0   # False Negative
    }
    
    for img_path in tqdm(image_files, desc="识别中"):
        true_plate = parse_true_plate(img_path)
        if true_plate is None:
            continue
        
        pred_plate = recognize_plate(ocr, img_path)
        true_plate_clean = clean_ocr_result(true_plate)
        pred_plate_clean = clean_ocr_result(pred_plate)
        
        results['total'] += 1
        
        # 完全匹配
        if true_plate_clean == pred_plate_clean:
            results['exact_match'] += 1
        
        # 字符级准确率
        min_len = min(len(true_plate_clean), len(pred_plate_clean))
        for i in range(min_len):
            if true_plate_clean[i] == pred_plate_clean[i]:
                results['char_correct'] += 1
        results['char_total'] += len(true_plate_clean)
        
        # 计算TP/FP/FN（用于精确率和召回率）
        # 正确识别为"正"的字符
        matched_chars = 0
        for ch in pred_plate_clean:
            if ch in true_plate_clean:
                matched_chars += 1
        
        results['tp'] += matched_chars
        results['fp'] += len(pred_plate_clean) - matched_chars
        results['fn'] += len(true_plate_clean) - matched_chars
    
    return results

def print_results(results, dataset_name):
    """打印评估结果"""
    print(f"\n{'='*50}")
    print(f"{dataset_name} 评估结果")
    print(f"{'='*50}")
    print(f"总样本数: {results['total']}")
    print(f"完全匹配数: {results['exact_match']}")
    print(f"完全匹配率: {results['exact_match']/results['total']*100:.2f}%")
    
    if results['char_total'] > 0:
        print(f"字符准确率: {results['char_correct']/results['char_total']*100:.2f}%")
    
    precision = results['tp'] / (results['tp'] + results['fp']) if (results['tp'] + results['fp']) > 0 else 0
    recall = results['tp'] / (results['tp'] + results['fn']) if (results['tp'] + results['fn']) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    
    print(f"精确率(Precision): {precision*100:.2f}%")
    print(f"召回率(Recall): {recall*100:.2f}%")
    print(f"F1分数: {f1*100:.2f}%")
    print(f"{'='*50}\n")
    
    return {
        'exact_match_rate': results['exact_match']/results['total']*100,
        'char_accuracy': results['char_correct']/results['char_total']*100 if results['char_total'] > 0 else 0,
        'precision': precision*100,
        'recall': recall*100,
        'f1': f1*100
    }

def main():
    base_dir = r"C:\Users\29335\Desktop\CCPD2020\ccpd_green"
    
    # 初始化OCR
    ocr = initialize_ocr()
    
    # 评估验证集
    val_dir = os.path.join(base_dir, "val")
    if os.path.exists(val_dir):
        val_results = evaluate_dataset(ocr, val_dir)
        val_stats = print_results(val_results, "验证集")
    else:
        print(f"验证集目录不存在: {val_dir}")
        val_stats = None
    
    # 评估测试集
    test_dir = os.path.join(base_dir, "test")
    if os.path.exists(test_dir):
        test_results = evaluate_dataset(ocr, test_dir)
        test_stats = print_results(test_results, "测试集")
    else:
        print(f"测试集目录不存在: {test_dir}")
        test_stats = None
    
    # 总体评估
    if val_stats and test_stats:
        print("\n" + "="*50)
        print("总体评估结果 (验证集+测试集)")
        print("="*50)
        print(f"完全匹配率: {(val_stats['exact_match_rate'] + test_stats['exact_match_rate'])/2:.2f}%")
        print(f"字符准确率: {(val_stats['char_accuracy'] + test_stats['char_accuracy'])/2:.2f}%")
        print(f"平均精确率: {(val_stats['precision'] + test_stats['precision'])/2:.2f}%")
        print(f"平均召回率: {(val_stats['recall'] + test_stats['recall'])/2:.2f}%")
        print(f"平均F1分数: {(val_stats['f1'] + test_stats['f1'])/2:.2f}%")
        print("="*50)

if __name__ == "__main__":
    main()