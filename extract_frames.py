from utils import extract_frames
import os

frame_rate = 2  # Extract 2 frames per second

# Training videos
for label in ['violent', 'non-violent']:
    input_folder = f'dataset/train/{label}/'
    output_base = f'frames/train/{label}/'
    os.makedirs(output_base, exist_ok=True)

    for video_file in os.listdir(input_folder):
        video_path = os.path.join(input_folder, video_file)
        video_name = os.path.splitext(video_file)[0]
        output_dir = os.path.join(output_base, video_name)
        print(f'Extracting frames from {video_file}...')
        extract_frames(video_path, output_dir, frame_rate)

# Test videos
for label in ['violent', 'non-violent']:
    input_folder = f'dataset/test/{label}/'
    output_base = f'frames/test/{label}/'
    os.makedirs(output_base, exist_ok=True)

    for video_file in os.listdir(input_folder):
        video_path = os.path.join(input_folder, video_file)
        video_name = os.path.splitext(video_file)[0]
        output_dir = os.path.join(output_base, video_name)
        print(f'Extracting frames from {video_file}...')
        extract_frames(video_path, output_dir, frame_rate)
