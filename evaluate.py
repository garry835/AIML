# evaluate.py
import os
import yaml
import torch
import numpy as np
from collections import Counter
from sklearn.metrics import confusion_matrix, classification_report
from train import ViolenceDataset, make_model  # uses your train.py classes
from torchvision import transforms

def load_config(path="config.yaml"):
    with open(path, "r") as f:
        return yaml.safe_load(f)

def build_transforms(frame_size):
    # same as test transform used in training
    return transforms.Compose([
        transforms.Resize(tuple(frame_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]),
    ])

def evaluate_model(model, loader, device):
    model.eval()
    preds = []
    trues = []
    with torch.no_grad():
        for clips, labels in loader:
            clips = clips.to(device)
            outputs = model(clips)
            _, p = torch.max(outputs, 1)
            preds.extend(p.cpu().numpy().tolist())
            trues.extend(labels.numpy().tolist())
    return np.array(trues), np.array(preds)

def main():
    cfg = load_config()
    device = torch.device("cuda" if torch.cuda.is_available() and cfg["training"].get("device","cpu") == "cuda" else "cpu")
    print("Device:", device)

    frame_size = tuple(cfg["input"]["frame_size"])
    clip_len = int(cfg["input"]["clip_len"])
    classes = cfg["dataset"]["classes"]
    test_dir = os.path.join(cfg["dataset"]["frames_root"], cfg["dataset"]["test_split"])

    test_transform = build_transforms(frame_size)
    test_ds = ViolenceDataset(test_dir, classes, clip_len, frame_size, transform=test_transform)
    print("Test clips:", len(test_ds))

    batch_size = max(1, int(cfg["training"].get("batch_size", 2)))
    test_loader = torch.utils.data.DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    model = make_model(cfg.get("model_type","mc3_18"), num_classes=len(classes))
    ckpt = torch.load(os.path.join(cfg["output"]["model_dir"], cfg["output"]["save_best_as"]), map_location=device)
    try:
        model.load_state_dict(ckpt)
    except Exception:
        # try flexible load (strip prefixes)
        new_s = {k.replace("module.",""):v for k,v in ckpt.items()}
        model.load_state_dict(new_s, strict=False)
    model.to(device)

    y_true, y_pred = evaluate_model(model, test_loader, device)

    print("\nClassification report:")
    print(classification_report(y_true, y_pred, target_names=classes, digits=4))

    cm = confusion_matrix(y_true, y_pred)
    print("\nConfusion matrix:")
    print(cm)

    acc = (y_true == y_pred).mean()
    print(f"\nOverall accuracy: {acc*100:.2f}%")

if __name__ == "__main__":
    main()
