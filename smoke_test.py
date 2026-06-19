"""5 轮烟雾测试，验证 train_ocr_v2 流程无误"""
import os, sys, time
sys.path.insert(0, r"C:\Users\29335\Desktop\CCPD2020\yolov3_plate_detection")

# patch
import train_ocr_v2 as v2
v2.cfg.EPOCHS = 2
v2.cfg.BATCH_SIZE = 32
# 改小数据集
import builtins
orig_main = v2.main

def patched_main():
    # 复用 main，但限制样本数
    from torch.utils.data import DataLoader
    from ultralytics import YOLO
    import torch
    print("[SMOKE] start")
    yolo = YOLO(v2.cfg.YOLO_PATH)
    train_set = v2.PlateOCRDataset(v2.cfg.TRAIN_DIR, yolo, is_training=True, max_samples=200)
    val_set = v2.PlateOCRDataset(v2.cfg.VAL_DIR, yolo, is_training=False, max_samples=80)
    train_loader = DataLoader(train_set, batch_size=16, shuffle=True, num_workers=0, collate_fn=v2.collate_fn)
    val_loader = DataLoader(val_set, batch_size=16, shuffle=False, num_workers=0, collate_fn=v2.collate_fn)
    model = v2.CRNN(v2.cfg.NUM_CLASSES).to(v2.cfg.DEVICE)
    crit = torch.nn.CTCLoss(zero_infinity=True)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    scaler = torch.amp.GradScaler(enabled=True)
    print(f"[SMOKE] device={v2.cfg.DEVICE}, train_n={len(train_set)}, val_n={len(val_set)}")
    for ep in range(1, 3):
        loss = v2.train_one_epoch(model, train_loader, crit, opt, scaler, v2.cfg.DEVICE)
        em, ca, t, c = v2.evaluate(model, val_loader, v2.cfg.DEVICE)
        print(f"[SMOKE] ep{ep} loss={loss:.4f} val_em={em:.1f}% val_ca={ca:.1f}%")
    print("[SMOKE] OK")

patched_main()
