"""
检查模型结构
"""
import torch
import torch.nn as nn

# 尝试加载模型看看实际的结构
model_path = r"C:\Users\29335\Desktop\CCPD2020\yolov3_plate_detection\ocr_model\best_ocr_old94.pt"

# 先查看保存的键
checkpoint = torch.load(model_path, map_location='cpu', weights_only=False)
print("Model keys and shapes:")
for key, value in checkpoint.items():
    print(f"  {key}: {value.shape if hasattr(value, 'shape') else type(value)}")

# 统计
print(f"\nTotal keys: {len(checkpoint)}")

# 尝试找出模型结构
cnn_keys = [k for k in checkpoint.keys() if k.startswith('cnn.')]
rnn_keys = [k for k in checkpoint.keys() if k.startswith('rnn.')]
fc_keys = [k for k in checkpoint.keys() if k.startswith('fc.')]

print(f"\nCNN keys: {len(cnn_keys)}")
print(f"RNN keys: {len(rnn_keys)}")
print(f"FC keys: {len(fc_keys)}")

# 找最后一层的形状
for key in sorted(checkpoint.keys()):
    if 'fc' in key or '21' in key:
        print(f"  {key}: {checkpoint[key].shape}")