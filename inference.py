#!/usr/bin/env python3
"""
inference.py - run inference on a video file or a frames folder.

Usage:
  python inference.py --video dataset/test/violent/V_900.mp4
  python inference.py --video frames/test/violent/V_900

Also exposes run_inference(video_path, stride=None) for importing.
"""
import os
import argparse
import yaml
from glob import glob
from collections import Counter

import cv2
from PIL import Image
import torch
import torch.nn as nn
from torchvision import transforms
from torchvision.models.video import mc3_18, MC3_18_Weights

# ---------------------------
# Defaults (if config.yaml missing)
# ---------------------------
DEFAULTS = {
    "dataset": {"classes": ["violent", "non-violent"]},
    "input": {"clip_len": 16, "frame_size": [112, 112], "frame_rate": 2},
    "model_type": "mc3_18",
    "output": {"model_dir": "models", "save_best_as": "best_model.pth"},
    "training": {"device": "cpu"}
}

# ---------------------------
# Model factory (match train.py)
# ---------------------------
def make_model(model_type: str, num_classes: int):
    model_type = (model_type or "mc3_18").lower()
    if model_type == "mc3_18":
        try:
            base = mc3_18(weights=MC3_18_Weights.DEFAULT)
        except Exception:
            base = mc3_18(pretrained=True)
    else:
        raise ValueError("Only mc3_18 supported in this script (match your train code).")
    in_features = base.fc.in_features
    base.fc = nn.Linear(in_features, num_classes)
    return base

# ---------------------------
# Checkpoint utilities
# ---------------------------
def normalize_checkpoint_keys(sd: dict):
    new = {}
    for k, v in sd.items():
        nk = k
        for p in ("module.", "base_model.", "model.", "features."):
            if nk.startswith(p):
                nk = nk[len(p):]
        new[nk] = v
    return new

def align_state_dict(checkpoint_sd, model_sd):
    ck = normalize_checkpoint_keys(checkpoint_sd)
    model_keys = set(model_sd.keys())
    ck_keys = set(ck.keys())

    if len(model_keys & ck_keys) / max(1, len(model_keys)) > 0.9:
        return {k: ck[k] for k in ck.keys() if k in model_keys}

    ck_prefixed = {"model." + k: v for k, v in ck.items()}
    if len(set(ck_prefixed.keys()) & model_keys) / max(1, len(model_keys)) > 0.9:
        return {k: ck_prefixed[k] for k in ck_prefixed.keys() if k in model_keys}

    stripped_model_keys = {k.split(".", 1)[-1] for k in model_keys}
    if len(set(ck.keys()) & stripped_model_keys) / max(1, len(stripped_model_keys)) > 0.9:
        out = {}
        for mk in model_keys:
            short = mk.split(".", 1)[-1]
            if short in ck:
                out[mk] = ck[short]
        return out

    intersect = model_keys & ck_keys
    out = {k: ck[k] for k in intersect}
    return out

# ---------------------------
# Frames/video -> clips helpers
# ---------------------------
def frames_dir_to_clips(frames_dir, clip_len, frame_size, transform, stride=None):
    exts = ("*.jpg", "*.jpeg", "*.png", "*.bmp")
    files = []
    for e in exts:
        files += sorted(glob(os.path.join(frames_dir, e)))
    files = sorted(files)
    if not files:
        return []
    if stride is None:
        stride = max(1, clip_len // 2)

    frames = []
    for fp in files:
        img = Image.open(fp).convert("RGB")
        img = img.resize((frame_size[1], frame_size[0]))  # PIL expects (W,H)
        if transform:
            t = transform(img)
        else:
            from torchvision import transforms as _t
            t = _t.ToTensor()(img)
        frames.append(t)
    clips = []
    n = len(frames)
    for start in range(0, n - clip_len + 1, stride):
        clip = torch.stack(frames[start:start + clip_len], dim=1)  # [C, T, H, W]
        clips.append((clip, start))
    return clips

def video_to_clips(video_path, clip_len, frame_size, transform, stride=None):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        # don't raise here when called from run_inference; return empty
        return [], None
    fps = cap.get(cv2.CAP_PROP_FPS) or None
    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(rgb)
        pil = pil.resize((frame_size[1], frame_size[0]))
        if transform:
            t = transform(pil)
        else:
            from torchvision import transforms as _t
            t = _t.ToTensor()(pil)
        frames.append(t)
    cap.release()
    if len(frames) < clip_len:
        return [], fps
    if stride is None:
        stride = max(1, clip_len // 2)
    clips = []
    n = len(frames)
    for start in range(0, n - clip_len + 1, stride):
        clip = torch.stack(frames[start:start + clip_len], dim=1)  # [C, T, H, W]
        clips.append((clip, start))
    return clips, fps

# ---------------------------
# predict helper
# ---------------------------
def predict_clips(model, device, clips_with_start, classes):
    model.eval()
    res = []
    soft = nn.Softmax(dim=1)
    with torch.no_grad():
        for clip, start in clips_with_start:
            inp = clip.unsqueeze(0).to(device)  # [1, C, T, H, W]
            out = model(inp)  # [1, num_classes]
            probs = soft(out).cpu().numpy()[0]
            idx = int(probs.argmax())
            conf = float(probs[idx])
            res.append((start, start + clip.shape[1] - 1, idx, conf))
    return res

# ---------------------------
# Setup: load config, model, transforms (run once)
# ---------------------------
_global = {}  # store things for run_inference and CLI

def setup(config_path="config.yaml", model_path_override=None):
    if _global:
        return _global  # already init

    # load config
    if os.path.exists(config_path):
        with open(config_path, "r") as f:
            cfg = yaml.safe_load(f)
    else:
        cfg = DEFAULTS

    classes = cfg["dataset"]["classes"]
    clip_len = int(cfg["input"]["clip_len"])
    frame_size = tuple(cfg["input"]["frame_size"])
    model_type = cfg.get("model_type", "mc3_18")

    device = torch.device("cuda" if torch.cuda.is_available() and cfg["training"].get("device","cpu") == "cuda" else "cpu")
    print("Using device:", device)

    # build model
    model = make_model(model_type, num_classes=len(classes))
    model = model.to(device)

    # load checkpoint
    model_path = model_path_override or os.path.join(cfg["output"].get("model_dir","models"), cfg["output"].get("save_best_as","best_model.pth"))
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")

    ckpt = torch.load(model_path, map_location="cpu")
    if isinstance(ckpt, dict) and ("state_dict" in ckpt or "model_state" in ckpt):
        sd = ckpt.get("state_dict", ckpt.get("model_state", ckpt))
    else:
        sd = ckpt

    model_sd = model.state_dict()
    aligned = align_state_dict(sd, model_sd)
    load_sd = {}
    for k in model_sd.keys():
        if k in aligned:
            load_sd[k] = aligned[k]
    if not load_sd:
        norm = normalize_checkpoint_keys(sd)
        for k in model_sd.keys():
            if k in norm:
                load_sd[k] = norm[k]

    # final load (non-strict)
    model.load_state_dict(load_sd, strict=False)

    # transform
    test_transform = transforms.Compose([
        transforms.Resize(tuple(frame_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]),
    ])

    # save to global
    _global["cfg"] = cfg
    _global["classes"] = classes
    _global["clip_len"] = clip_len
    _global["frame_size"] = frame_size
    _global["device"] = device
    _global["model"] = model
    _global["test_transform"] = test_transform
    return _global

# auto-setup when module imported
setup()

# ---------------------------
# Public function to call from other scripts
# ---------------------------
def run_inference(video_path, stride=None):
    """
    Run inference on `video_path` (video file OR frames directory).
    Returns: (final_label (str), avg_confidence (float), per_clip_results(list))
    per_clip_results: list of tuples (start_frame, end_frame, class_idx, confidence)
    """
    if not _global:
        setup()

    cfg = _global["cfg"]
    classes = _global["classes"]
    clip_len = _global["clip_len"]
    frame_size = _global["frame_size"]
    device = _global["device"]
    model = _global["model"]
    test_transform = _global["test_transform"]

    # decide input type
    if os.path.isdir(video_path):
        clips_with_start = frames_dir_to_clips(video_path, clip_len, frame_size, test_transform, stride=stride)
        fps = cfg["input"].get("frame_rate", 1)
    else:
        clips_with_start, fps = video_to_clips(video_path, clip_len, frame_size, test_transform, stride=stride)

    if not clips_with_start:
        return None, 0.0, []

    preds = predict_clips(model, device, clips_with_start, classes)

    votes = [p[2] for p in preds]
    # majority vote
    final_idx = Counter(votes).most_common(1)[0][0]
    final_label = classes[final_idx]
    avg_conf = sum([p[3] for p in preds]) / len(preds) if preds else 0.0
    return final_label, avg_conf, preds

# ---------------------------
# CLI main (keeps original behavior)
# ---------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", "-v", required=True, help="Path to video file OR folder of frames")
    parser.add_argument("--model", "-m", default=None, help="Path to .pth checkpoint (default: models/best_model.pth)")
    parser.add_argument("--config", "-c", default="config.yaml", help="Path to config.yaml")
    parser.add_argument("--stride", type=int, default=None, help="Stride in frames for sliding window")
    args = parser.parse_args()

    # (re)setup with possible overrides
    setup(config_path=args.config, model_path_override=args.model)

    cfg = _global["cfg"]
    classes = _global["classes"]
    clip_len = _global["clip_len"]
    frame_size = _global["frame_size"]
    device = _global["device"]
    model = _global["model"]
    test_transform = _global["test_transform"]

    inp = args.video
    if os.path.isdir(inp):
        print("Input is frames directory. Converting frames -> clips ...")
        clips_with_start = frames_dir_to_clips(inp, clip_len, frame_size, test_transform, stride=args.stride)
        fps = cfg["input"].get("frame_rate", 1)
    else:
        print("Input is a video file. Extracting frames and converting -> clips ...")
        clips_with_start, fps = video_to_clips(inp, clip_len, frame_size, test_transform, stride=args.stride)

    if not clips_with_start:
        print("No clips could be extracted (video too short or no frames). Exiting.")
        return

    print(f"Extracted {len(clips_with_start)} clips (fps={fps}). Running inference...")

    preds = predict_clips(model, device, clips_with_start, classes)

    votes = []
    for i, (s, e, idx, conf) in enumerate(preds):
        start_time = (s / fps) if fps else s
        end_time = (e / fps) if fps else e
        print(f"Clip {i:03d} | {start_time:.2f}s - {end_time:.2f}s | {classes[idx]} | conf={conf:.3f}")
        votes.append(idx)

    final_idx = Counter(votes).most_common(1)[0][0]
    final_label = classes[final_idx]
    avg_conf = sum([p[3] for p in preds]) / len(preds)
    print("-----")
    print(f"Majority vote -> {final_label}")
    print(f"Average clip confidence -> {avg_conf:.3f}")

if __name__ == "__main__":
    main()
