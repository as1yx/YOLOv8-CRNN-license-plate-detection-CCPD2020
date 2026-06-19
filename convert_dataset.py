"""
CCPD数据集转换为YOLO格式
CCPD2020文件名格式: 图片名包含边界框四个角点和车牌信息
格式: box_1_x&box_1_y_box_2_x&box_2_y_box_3_x&box_3_y_box_4_x&box_4_y-车牌信息-区域编号-状态编号.jpg
"""

import os
import re
import shutil
from pathlib import Path


def parse_ccpd_filename(filename):
    """
    解析CCPD文件名，提取车牌边界框信息
    文件名中包含多个 x&y 坐标对，用正则提取所有坐标
    返回: (x_min, y_min, x_max, y_max) 或 None
    """
    try:
        # 使用正则表达式提取所有 x&y 格式的坐标对
        coord_pairs = re.findall(r'(\d+)&(\d+)', filename)
        
        if len(coord_pairs) < 4:
            return None
        
        # 解析坐标
        x_coords = [int(x) for x, y in coord_pairs[:4]]
        y_coords = [int(y) for x, y in coord_pairs[:4]]
        
        # 计算边界框 (取四个角点的外接矩形)
        x_min = min(x_coords)
        x_max = max(x_coords)
        y_min = min(y_coords)
        y_max = max(y_coords)
        
        return (x_min, y_min, x_max, y_max)
    except Exception as e:
        print(f"解析文件 {filename} 失败: {e}")
        return None


def convert_box_to_yolo(x_min, y_min, x_max, y_max, img_width, img_height):
    """
    将边界框转换为YOLO格式 (归一化的中心点坐标 + 宽高)
    YOLO格式: class_id center_x center_y width height (归一化到0-1)
    车牌检测只有1个类别: class_id = 0
    """
    # 计算中心点和宽高
    x_center = (x_min + x_max) / 2.0
    y_center = (y_min + y_max) / 2.0
    width = x_max - x_min
    height = y_max - y_min
    
    # 归一化
    x_center_norm = x_center / img_width
    y_center_norm = y_center / img_height
    width_norm = width / img_width
    height_norm = height / img_height
    
    # 限制在0-1范围内
    x_center_norm = max(0, min(1, x_center_norm))
    y_center_norm = max(0, min(1, y_center_norm))
    width_norm = max(0, min(1, width_norm))
    height_norm = max(0, min(1, height_norm))
    
    return 0, x_center_norm, y_center_norm, width_norm, height_norm


def get_image_dimensions(image_path):
    """获取图片尺寸"""
    from PIL import Image
    try:
        with Image.open(image_path) as img:
            return img.width, img.height
    except Exception as e:
        print(f"无法读取图片 {image_path}: {e}")
        return None, None


def convert_dataset_to_yolo(src_dir, dest_dir, split_name):
    """
    将CCPD数据集的一个子集转换为YOLO格式
    
    Args:
        src_dir: 源目录 (train/val/test)
        dest_dir: 目标目录
        split_name: 子集名称 (train/val/test)
    """
    src_dir = Path(src_dir)
    dest_img_dir = Path(dest_dir) / 'images' / split_name
    dest_label_dir = Path(dest_dir) / 'labels' / split_name
    
    # 创建目录
    dest_img_dir.mkdir(parents=True, exist_ok=True)
    dest_label_dir.mkdir(parents=True, exist_ok=True)
    
    # 获取所有jpg文件
    image_files = list(src_dir.glob('*.jpg'))
    total = len(image_files)
    converted = 0
    failed = 0
    
    print(f"\n转换 {split_name} 集: 共 {total} 张图片")
    
    for idx, image_file in enumerate(image_files):
        if (idx + 1) % 500 == 0:
            print(f"  进度: {idx + 1}/{total}")
        
        # 解析文件名获取边界框
        bbox = parse_ccpd_filename(image_file.name)
        if bbox is None:
            failed += 1
            continue
        
        x_min, y_min, x_max, y_max = bbox
        
        # 获取图片尺寸
        img_width, img_height = get_image_dimensions(image_file)
        if img_width is None:
            failed += 1
            continue
        
        # 转换为YOLO格式
        class_id, x_center, y_center, width, height = convert_box_to_yolo(
            x_min, y_min, x_max, y_max, img_width, img_height
        )
        
        # 复制图片
        dest_img_path = dest_img_dir / image_file.name
        shutil.copy2(image_file, dest_img_path)
        
        # 写入标签文件
        label_file = dest_label_dir / (image_file.stem + '.txt')
        with open(label_file, 'w') as f:
            f.write(f"{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}\n")
        
        converted += 1
    
    print(f"  转换完成: {converted} 成功, {failed} 失败")
    return converted, failed


def create_dataset_yaml():
    """创建YOLO数据集配置文件"""
    yaml_content = """# CCPD 车牌检测数据集配置
# 数据集路径 (相对于此配置文件)
train: dataset/images/train
val: dataset/images/val
test: dataset/images/test

# 类别数量
nc: 1

# 类别名称
names: ['plate']
"""
    return yaml_content


def create_data_yaml(base_path):
    """在指定路径创建data.yaml"""
    yaml_content = f"""# CCPD 车牌检测数据集配置
train: {base_path}/dataset/images/train
val: {base_path}/dataset/images/val
test: {base_path}/dataset/images/test

nc: 1
names: ['plate']
"""
    return yaml_content


def main():
    """主函数: 转换所有数据集"""
    # 定义路径
    base_path = r"C:\Users\29335\Desktop\CCPD2020\yolov3_plate_detection"
    src_base = r"C:\Users\29335\Desktop\CCPD2020\ccpd_green"
    dest_dir = os.path.join(base_path, "dataset")
    
    print("=" * 50)
    print("CCPD 数据集转换为 YOLO 格式")
    print("=" * 50)
    
    # 转换训练集
    train_src = os.path.join(src_base, "train")
    convert_dataset_to_yolo(train_src, dest_dir, "train")
    
    # 转换验证集
    val_src = os.path.join(src_base, "val")
    convert_dataset_to_yolo(val_src, dest_dir, "val")
    
    # 转换测试集
    test_src = os.path.join(src_base, "test")
    convert_dataset_to_yolo(test_src, dest_dir, "test")
    
    # 创建data.yaml
    yaml_path = os.path.join(base_path, "data.yaml")
    with open(yaml_path, 'w', encoding='utf-8') as f:
        f.write(create_data_yaml(base_path))
    
    print("\n" + "=" * 50)
    print("数据集转换完成!")
    print(f"数据配置文件: {yaml_path}")
    print("=" * 50)


if __name__ == "__main__":
    main()