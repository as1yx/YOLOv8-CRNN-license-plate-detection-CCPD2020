# YOLOv8 + 自训练 CRNN 车牌检测与识别 (CCPD2020)

[![Python](https://img.shields.io/badge/Python-3.12-blue)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.5-orange)](https://pytorch.org/)
[![CUDA](https://img.shields.io/badge/CUDA-12.1-green)](https://developer.nvidia.com/cuda-zone)
[![License](https://img.shields.io/badge/License-MIT-yellow)](LICENSE)

CCPD2020 绿色车牌（新能源）端到端识别：YOLOv8 检测车牌位置 + 自训练 CRNN 识别 8 位车牌字符。

> ⚠️ **关于仓库名 / 文件名中的 `yolov3`**：本仓库目录和部分脚本沿用了历史命名 `yolov3_plate_detection`，最初确实使用过 YOLOv3 训练检测模型。**当前实际使用的车牌检测模型是 YOLOv8**（训练在 `train.py` 中调用 Ultralytics，权重 `yolov3_plate/weights/best.pt` 是用 YOLOv8 训出的）。目录名仅为历史沿用，不影响代码运行。如有洁癖可自行重命名，但需要同步修改脚本中的路径。

## 效果

| 模型 | 完全匹配率 | 字符准确率 | 备注 |
|---|---|---|---|
| YOLOv3 原始 v1 OCR | 48.0% | 80.2% | 训练时含全图 fallback，有数据泄漏 |
| **YOLOv8 + CRNN v2 (本项目)** | **75.7%** | **93.6%** | 8 位 target + 数据增强 + 严格评估 |

详细的可视化（混淆矩阵、检测样例、训练曲线）见 [`visualization_v2/`](visualization_v2/)。

## 项目结构

```
yolov3_plate_detection/
├── README.md                   # 本文件
├── .gitignore
├── requirements.txt
├── data.yaml                   # YOLO 数据集配置
│
├── convert_dataset.py          # CCPD → YOLO 格式转换
├── train.py                    # YOLOv8 训练入口
├── predict.py                  # YOLOv8 推理入口
│
├── train_ocr_v2.py             # ⭐ CRNN v2 训练 (8位 target)
├── run_yolo_bestocr.py         # ⭐ YOLO + best_ocr_v2 端到端识别
├── compare_v1_v2.py            # v1 vs v2 效果对比
├── eval_v2.py                  # v2 模型独立评估
├── visualize_v2.py             # ⭐ 生成混淆矩阵 / 检测样例 / 训练曲线
│
├── yolov3_plate/               # YOLO 检测模型 (git 里不含 *.pt)
│   └── weights/
│       └── best.pt             # 6 MB, 检出率 98%+
│
├── ocr_model/                  # OCR 训练产物 (git 里不含 *.pt)
│   ├── best_ocr_v2.pt          # 35 MB, 端到端用这个
│   ├── training_history_v2.json
│   └── train_v2_log.txt
│
└── visualization_v2/           # ⭐ 9 张可视化图 + summary.txt
    ├── 01_training_curve.png
    ├── 02_position_accuracy.png
    ├── 03_digit_confusion.png
    ├── 04_letter_confusion.png
    ├── 05_province_confusion.png
    ├── 06_full_confusion.png
    ├── 07_detection_results.png
    ├── 08_error_analysis.png
    ├── 09_single_detections.png
    └── summary.txt
```

## 模型下载

本仓库**不包含**训练好的 `.pt` 模型（体积大、且 git 不适合跟踪二进制文件）。请按需选择：

### 方式 1：从 GitHub Releases 下载（推荐） ⭐

到本仓库的 [**Releases 页面**](../../releases) 下载 `models.zip`（含两个 .pt），解压后放到对应目录：

```
yolov3_plate_detection/
├── yolov3_plate/weights/best.pt        # 6 MB
└── ocr_model/best_ocr_v2.pt            # 35 MB
```

### 方式 2：自行训练（最稳）

如果 Release 没提供或你想复现训练过程：

```bash
# 1. 准备 CCPD2020 数据集 (放在 C:\Users\29335\Desktop\CCPD2020\ccpd_green\)
# 2. 训练 YOLOv8 检测模型 (~30 分钟, RTX 4060)
python convert_dataset.py
python train.py

# 3. 训练 CRNN 字符识别模型 (~25 分钟, RTX 4060 + FP16)
python train_ocr_v2.py
```

训练完成后会得到：
- `yolov3_plate/weights/best.pt` (~6 MB)
- `ocr_model/best_ocr_v2.pt` (~35 MB)

### 方式 3：百度网盘 / 其它

如果 GitHub Release 不可用，可以去 [Releases](../../releases) 评论区或本仓库 Issues 里找替代下载链接。

## 快速开始

### 1. 准备数据集

CCPD2020 绿色车牌数据集放在 `C:\Users\29335\Desktop\CCPD2020\ccpd_green\`，包含：
- `train/` 5769 张
- `val/` 1001 张
- `test/` 5006 张

### 2. 安装依赖

```bash
pip install -r requirements.txt
```

需要：Python 3.12 + PyTorch 2.5 + CUDA 12.1（也支持 CPU 模式但很慢）。

### 3. 训练车牌检测模型（YOLOv8）

```bash
python convert_dataset.py    # 把 CCPD 转成 YOLO 格式
python train.py              # 训练 YOLOv8 (~100 epochs)
```

### 4. 训练字符识别模型（CRNN v2）

```bash
python train_ocr_v2.py       # 训练 CRNN 20 epochs, CUDA + FP16
```

### 5. 端到端识别

```bash
python run_yolo_bestocr.py   # 默认会问选哪个推理模式
```

修改 `run_yolo_bestocr.py` 顶部的 `OCR_PATH` 切换不同版本的 CRNN 模型。

### 6. 生成可视化报告

```bash
python visualize_v2.py       # 在 visualization_v2/ 目录下生成 9 张图
```

## 关键改进（v2 vs v1）

CRNN v1（`best_ocr.pt`）训练时：
- ❌ YOLO 没检出的样本 fallback 用全图训练 → CRNN 学到"看全图猜车牌"的捷径
- ❌ 无数据增强
- ❌ 训练-推理 domain gap 大

CRNN v2（`best_ocr_v2.pt`）改进：
- ✅ 严格 8 位 target (省+字母+字母+5位数字)
- ✅ 删了全图 fallback，只用 YOLO 真检出的样本训练
- ✅ 加数据增强：亮度/对比度/噪点/±5°旋转
- ✅ CUDA + FP16 混合精度训练
- ✅ CosineAnnealingLR 调度

**实测 v1→v2 完全匹配率 48% → 75.7% (+27.7pp)**，后 5 位数字准确率从 56-81% 提升到 85-93%。

## 可视化样例

训练曲线：

![training_curve](visualization_v2/01_training_curve.png)

8 位置准确率：

![position_accuracy](visualization_v2/02_position_accuracy.png)

数字 0-9 混淆矩阵：

![digit_confusion](visualization_v2/03_digit_confusion.png)

更多见 [`visualization_v2/`](visualization_v2/) 目录。

## 环境

- 硬件: NVIDIA RTX 4060 Laptop (8GB VRAM)
- 操作系统: Windows 11
- CUDA: 12.1
- Python: 3.12
- 关键依赖: torch 2.5.1, ultralytics 8.4.60, opencv-python 4.13

## License

MIT

## 致谢

- [CCPD 数据集](https://github.com/detectRecog/CCPD) - 中国车牌数据集
- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) - 检测框架
