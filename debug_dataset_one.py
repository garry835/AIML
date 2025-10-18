# debug_dataset_one.py
import yaml, torch
from train import ViolenceDataset
import os, time

with open("config.yaml","r") as f:
    cfg = yaml.safe_load(f)

train_dir = os.path.join(cfg["dataset"]["frames_root"], cfg["dataset"]["train_split"])
classes = cfg["dataset"]["classes"]
clip_len = int(cfg["input"]["clip_len"])
frame_size = tuple(cfg["input"]["frame_size"])

ds = ViolenceDataset(train_dir, classes, clip_len, frame_size, transform=None)
print("Dataset length:", len(ds))
if len(ds) == 0:
    raise SystemExit("Dataset is empty")

# show one sample paths and try to load tensors
paths, label = ds.samples[0]
print("First sample label:", label, "num frames:", len(paths))
print("First 5 frame paths:")
for p in paths[:5]:
    print(" ", p)

print("Now trying ds[0] to produce tensor...")
start = time.time()
clip, lab = ds[0]
print("Loaded clip type:", type(clip), "shape:", getattr(clip, "shape", None))
print("Time taken:", time.time()-start)
