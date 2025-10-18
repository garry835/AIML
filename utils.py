import cv2
import os

def extract_frames(video_path, output_dir, frame_rate=2):
    os.makedirs(output_dir, exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    count = 0
    success, frame = cap.read()
    fps = cap.get(cv2.CAP_PROP_FPS)
    interval = int(fps / frame_rate)

    while success:
        if count % interval == 0:
            frame_filename = os.path.join(output_dir, f'frame_{count}.jpg')
            cv2.imwrite(frame_filename, frame)
        success, frame = cap.read()
        count += 1

    cap.release()
