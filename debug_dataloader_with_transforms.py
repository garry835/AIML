# debug_dataloader_with_transforms.py
import yaml, os, torch
from train import ViolenceDataset
from torch.utils.data import DataLoader
from torchvision import transforms

with open("config.yaml","r") as f:
    cfg = yaml.safe_load(f)

frame_h = int(tuple(cfg["input"]["frame_size"])[0])

train_transform = transforms.Compose([
    transforms.RandomResizedCrop(frame_h, scale=(0.7, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]),
])

train_dir = os.path.join(cfg["dataset"]["frames_root"], cfg["dataset"]["train_split"])
classes = cfg["dataset"]["classes"]
clip_len = int(cfg["input"]["clip_len"])
frame_size = tuple(cfg["input"]["frame_size"])

ds = ViolenceDataset(train_dir, classes, clip_len, frame_size, transform=train_transform)
loader = DataLoader(ds, batch_size=2, shuffle=False, num_workers=0)

print("Dataset size:", len(ds))
it = iter(loader)
clips, labels = next(it)
print("Batch clips shape:", clips.shape)   # expected [B, C, T, H, W]
print("Batch labels shape:", labels.shape)
print("Frame HxW:", clips.shape[-2], "x", clips.shape[-1])
