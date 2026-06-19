"""测试CnOCR的不同模式"""
from cnocr import CnOcr
import os, cv2

# 使用不同的模型
print("尝试不同模型...")
models = [
    ("densenet_lite_136-gru", {}),
    ("densenet_lite_136-gru", {"model_name": "densenet_lite_136-gru"}),
]

out_dir = r"C:\Users\29335\Desktop\CCPD2020\yolov3_plate_detection\cropped_plates"
files = [f for f in os.listdir(out_dir) if f.endswith('.jpg')][:1]

for f in files:
    img = cv2.imread(os.path.join(out_dir, f))
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    large = cv2.resize(gray, (gray.shape[1]*6, gray.shape[0]*6))
    cv2.imwrite("test_img.png", large)
    
    for name, params in models:
        try:
            ocr = CnOcr(**params)
            result = ocr.ocr("test_img.png")
            print(f"模型{name}{params}: {result}")
        except Exception as e:
            print(f"模型{name}{params}错误: {e}")
    
    os.remove("test_img.png")