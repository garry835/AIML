# debug_open_images.py
import os
from glob import glob
from PIL import Image

root = "frames/train"
count = 0
errors = []
for cls in os.listdir(root):
    cls_dir = os.path.join(root, cls)
    if not os.path.isdir(cls_dir):
        continue
    for video in os.listdir(cls_dir):
        video_dir = os.path.join(cls_dir, video)
        imgs = sorted(glob(os.path.join(video_dir, "*.jpg")))
        if not imgs:
            continue
        # try opening first 3 images of this video
        for p in imgs[:3]:
            try:
                im = Image.open(p)
                im.verify()   # verify file integrity
            except Exception as e:
                errors.append((p, repr(e)))
        count += 1
        if count >= 10:
            break
    if count >= 10:
        break

print("Checked up to 10 videos. Bad files found:", len(errors))
if errors:
    for e in errors[:10]:
        print(e)
else:
    print("No immediate corrupted images found in the first 10 videos.")
