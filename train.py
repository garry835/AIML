# train.py
import os
import random
import yaml
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.models.video import r3d_18, mc3_18, r2plus1d_18
# Note: weight enums may be available depending on torchvision version - we'll try to use pretrained weights if available
from collections import Counter
from glob import glob
from PIL import Image
import numpy as np

# -------------------------------
# Dataset
# -------------------------------
class ViolenceDataset(Dataset):
    def __init__(self, root_dir, classes, clip_len, frame_size, transform=None):
        self.root_dir = root_dir
        self.classes = classes
        self.clip_len = clip_len
        self.frame_size = frame_size
        self.transform = transform
        self.samples = []

        stride = max(1, clip_len // 2)  # 50% overlap
        for label_idx, label in enumerate(classes):
            class_dir = os.path.join(root_dir, label)
            if not os.path.isdir(class_dir):
                continue
            for video_dir in os.listdir(class_dir):
                video_path = os.path.join(class_dir, video_dir)
                frame_files = sorted(glob(os.path.join(video_path, "*.jpg")))
                n = len(frame_files)
                if n < clip_len:
                    continue
                for start in range(0, n - clip_len + 1, stride):
                    clip = frame_files[start:start + clip_len]
                    self.samples.append((clip, label_idx))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        frame_paths, label = self.samples[idx]
        frames = []
        for fp in frame_paths:
            img = Image.open(fp).convert("RGB")
            if self.transform:
                img = self.transform(img)
            else:
                from torchvision import transforms as _t
                img = _t.ToTensor()(img)
            frames.append(img)
        clip = torch.stack(frames, dim=1)  # [C, T, H, W]
        return clip, label

# -------------------------------
# Model factory
# -------------------------------
def make_model(model_type: str, num_classes: int, freeze_backbone: bool=False):
    model_type = model_type.lower()
    # choose constructor
    if model_type == "r3d_18":
        try:
            from torchvision.models.video import R3D_18_Weights
            weights = R3D_18_Weights.DEFAULT
            base = r3d_18(weights=weights)
        except Exception:
            base = r3d_18(pretrained=True) if hasattr(r3d_18, "__call__") else r3d_18()
    elif model_type == "mc3_18":
        try:
            from torchvision.models.video import MC3_18_Weights
            weights = MC3_18_Weights.DEFAULT
            base = mc3_18(weights=weights)
        except Exception:
            base = mc3_18(pretrained=True) if hasattr(mc3_18, "__call__") else mc3_18()
    elif model_type == "r2plus1d_18":
        try:
            from torchvision.models.video import R2Plus1D_18_Weights
            weights = R2Plus1D_18_Weights.DEFAULT
            base = r2plus1d_18(weights=weights)
        except Exception:
            base = r2plus1d_18(pretrained=True) if hasattr(r2plus1d_18, "__call__") else r2plus1d_18()
    else:
        raise ValueError(f"Unknown model_type: {model_type}")

    # Optionally freeze backbone params
    if freeze_backbone:
        for p in base.parameters():
            p.requires_grad = False

    # Replace final layer
    in_features = base.fc.in_features
    base.fc = nn.Sequential(
        nn.Dropout(0.4),
        nn.Linear(in_features, num_classes)
    )
    return base

# -------------------------------
# Training / Evaluation helpers
# -------------------------------
def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0
    for i, (clips, labels) in enumerate(loader):
        clips = clips.to(device)
        labels = labels.to(device)
        optimizer.zero_grad()
        outputs = model(clips)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        bs = labels.size(0)
        total_loss += loss.item() * bs
        preds = outputs.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += bs
        # optional small progress print every 50 batches
        if i % 50 == 0:
            print(f"  batch {i} - loss {loss.item():.4f}")
    avg_loss = total_loss / total if total else 0.0
    acc = correct / total if total else 0.0
    return avg_loss, acc

def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for clips, labels in loader:
            clips = clips.to(device)
            labels = labels.to(device)
            outputs = model(clips)
            loss = criterion(outputs, labels)
            bs = labels.size(0)
            total_loss += loss.item() * bs
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += bs
    avg_loss = total_loss / total if total else 0.0
    acc = correct / total if total else 0.0
    return avg_loss, acc

# -------------------------------
# Main
# -------------------------------
def main():
    with open("config.yaml", "r") as f:
        config = yaml.safe_load(f)

    # defensive numeric parsing
    lr = float(config["training"].get("learning_rate", 5e-5))
    weight_decay = float(config["training"].get("weight_decay", 1e-4))
    batch_size = int(config["training"].get("batch_size", 2))
    num_epochs = int(config["training"].get("num_epochs", 10))
    num_workers = int(config["training"].get("num_workers", 0))
    device_pref = config["training"].get("device", "cpu")

    random.seed(int(config["training"].get("seed", 42)))
    np.random.seed(int(config["training"].get("seed", 42)))
    torch.manual_seed(int(config["training"].get("seed", 42)))

    device = torch.device("cuda" if torch.cuda.is_available() and device_pref == "cuda" else "cpu")
    print(f"Using device: {device}")

    # transforms (stronger augmentation for generalization)
    frame_h, frame_w = tuple(config["input"]["frame_size"])
    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(frame_h, scale=(0.5, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.08),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]),
    ])
    test_transform = transforms.Compose([
        transforms.Resize((frame_h, frame_w)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]),
    ])

    # paths & classes
    train_dir = os.path.join(config["dataset"]["frames_root"], config["dataset"]["train_split"])
    test_dir  = os.path.join(config["dataset"]["frames_root"], config["dataset"]["test_split"])
    classes = config["dataset"]["classes"]

    # create datasets
    train_dataset = ViolenceDataset(train_dir, classes, int(config["input"]["clip_len"]), tuple(config["input"]["frame_size"]), transform=train_transform)
    test_dataset  = ViolenceDataset(test_dir,  classes, int(config["input"]["clip_len"]), tuple(config["input"]["frame_size"]), transform=test_transform)

    print("Train clips:", len(train_dataset))
    print("Test clips:", len(test_dataset))

    # optional quick debug limit (comment out for real run)
    if config.get("debug", {}).get("quick_test", False):
        limit_train = int(config["debug"].get("limit_train", 40))
        limit_test  = int(config["debug"].get("limit_test", 10))
        train_dataset.samples = train_dataset.samples[:limit_train]
        test_dataset.samples  = test_dataset.samples[:limit_test]
        print(f"DEBUG quick_test enabled: train={limit_train}, test={limit_test}")

    # DataLoader (Windows safe)
    if os.name == "nt":
        num_workers = 0

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    test_loader  = DataLoader(test_dataset,  batch_size=batch_size, shuffle=False, num_workers=num_workers)

    # model
    model = make_model(config.get("model_type", "mc3_18"), num_classes=len(classes), freeze_backbone=bool(config.get("training", {}).get("freeze_backbone", False)))
    model = model.to(device)

    # class weights (handle class imbalance)
    counts = Counter([lbl for _, lbl in train_dataset.samples])
    total_samples = sum(counts.values()) if counts else 1
    num_cls = len(classes)
    class_weights = [ total_samples / (num_cls * counts.get(i, 1)) for i in range(num_cls) ]
    class_weights_tensor = torch.tensor(class_weights, dtype=torch.float).to(device)

    criterion = nn.CrossEntropyLoss(weight=class_weights_tensor)
    optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=2)

    os.makedirs(config["output"]["model_dir"], exist_ok=True)

    best_acc = 0.0
    for epoch in range(num_epochs):
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        test_loss, test_acc = evaluate(model, test_loader, criterion, device)

        print(f"Epoch {epoch+1}/{num_epochs} | Train Loss: {train_loss:.4f}, Train Acc: {train_acc*100:.2f}% | "
              f"Test Loss: {test_loss:.4f}, Test Acc: {test_acc*100:.2f}%")

        if test_acc > best_acc:
            best_acc = test_acc
            torch.save(model.state_dict(), os.path.join(config["output"]["model_dir"], config["output"]["save_best_as"]))
            print("✅ Saved new best model!")

        if (epoch+1) % int(config["output"].get("save_every_n_epochs", 1)) == 0:
            torch.save(model.state_dict(), os.path.join(config["output"]["model_dir"], config["output"]["save_last_as"]))

        scheduler.step(test_acc)
        current_lr = optimizer.param_groups[0]['lr']
        print(f"🔻 Current learning rate: {current_lr:.6f}")

if __name__ == "__main__":
    main()
