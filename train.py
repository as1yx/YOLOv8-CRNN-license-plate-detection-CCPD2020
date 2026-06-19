"""
YOLOv3 车牌检测训练脚本
基于Ultralytics YOLOv3实现
"""

import os
import torch
import warnings
warnings.filterwarnings('ignore')

# 检测CUDA
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"使用设备: {device}")

# 导入YOLOv3 (使用ultralytics库)
try:
    from ultralytics import YOLO
except ImportError:
    print("正在安装 ultralytics 库...")
    os.system('pip install ultralytics')
    from ultralytics import YOLO


def train_yolov3():
    """训练YOLOv3模型"""
    
    # 配置路径
    data_yaml = r"C:\Users\29335\Desktop\CCPD2020\yolov3_plate_detection\data.yaml"
    project_dir = r"C:\Users\29335\Desktop\CCPD2020\yolov3_plate_detection"
    
    print("=" * 50)
    print("开始训练 YOLOv3 车牌检测模型")
    print("=" * 50)
    
    # 加载预训练模型 (YOLOv8 - 最新版本，自动下载权重)
    model = YOLO('yolov8n.pt')
    
    # 开始训练
    results = model.train(
        # 数据配置
        data=data_yaml,
        
        # 训练参数 - 修复CUDA内存错误
        epochs=30,
        imgsz=416,
        batch=8,                 # 减小批次避免显存溢出
        patience=15,
        save=True,
        save_period=10,
        cache=False,              # 禁用缓存避免内存问题
        device=0,
        amp=False,               # 禁用AMP混合精度
        
        # 优化器参数
        optimizer='SGD',
        lr0=0.02,                # 提高学习率
        lrf=0.01,
        momentum=0.937,
        weight_decay=0.0005,
        
        # 数据增强
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=5,               # 减少旋转
        translate=0.1,
        scale=0.3,               # 减少缩放
        shear=0.0,
        perspective=0.0,
        flipud=0.0,
        fliplr=0.5,
        mosaic=0.8,              # 减少马赛克
        mixup=0.0,
        
        # 其他设置
        project=project_dir,
        name='yolov3_plate',
        exist_ok=True,
        pretrained=True,
        verbose=True,
        plots=True,
        workers=4,
        close_mosaic=5,
    )
    
    print("\n" + "=" * 50)
    print("训练完成!")
    print(f"最佳模型: {project_dir}/yolov3_plate/weights/best.pt")
    print("=" * 50)
    
    return results


def validate_model():
    """验证模型"""
    best_model_path = r"C:\Users\29335\Desktop\CCPD2020\yolov3_plate_detection\yolov3_plate\weights\best.pt"
    
    if not os.path.exists(best_model_path):
        print("模型文件不存在，训练后再验证")
        return None
    
    print("=" * 50)
    print("验证模型性能")
    print("=" * 50)
    
    # 加载模型
    model = YOLO(best_model_path)
    
    # 在测试集上验证
    data_yaml = r"C:\Users\29335\Desktop\CCPD2020\yolov3_plate_detection\data.yaml"
    
    metrics = model.val(
        data=data_yaml,
        split='test',
        imgsz=640,
        batch=16,
        device=0 if torch.cuda.is_available() else 'cpu',
        save=True,
        save_json=True,
        verbose=True
    )
    
    print("\n验证结果:")
    print(f"  mAP50: {metrics.box.map50:.4f}")
    print(f"  mAP50-95: {metrics.box.map:.4f}")
    print(f"  Precision: {metrics.box.mp:.4f}")
    print(f"  Recall: {metrics.box.mr:.4f}")
    
    return metrics


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1:
        if sys.argv[1] == 'train':
            train_yolov3()
        elif sys.argv[1] == 'val':
            validate_model()
        elif sys.argv[1] == 'all':
            train_yolov3()
            validate_model()
    else:
        # 默认先训练再验证
        train_yolov3()
        validate_model()