import os, csv
from inference import run_inference

dataset_dir = "dataset/test"
out_csv = "inference_results.csv"

with open(out_csv, "w", newline="") as f:
    writer = csv.writer(f, delimiter="\t")
    writer.writerow(["true_label", "filename", "pred_major", "avg_conf"])

    for label in ["non-violent", "violent"]:
        folder = os.path.join(dataset_dir, label)
        if not os.path.exists(folder):
            continue
        for file in sorted(os.listdir(folder)):
            if not file.lower().endswith((".mp4", ".avi", ".mov")):
                continue
            path = os.path.join(folder, file)
            print(f"Running: {path}")
            pred_major, avg_conf, clips = run_inference(path)
            if pred_major is None:
                pred_major = ""
                avg_conf = ""
            writer.writerow([label, file, pred_major, round(avg_conf, 3) if isinstance(avg_conf, float) else avg_conf])

print("Wrote:", out_csv)
