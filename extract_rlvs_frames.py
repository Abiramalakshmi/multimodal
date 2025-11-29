import os
import cv2
from tqdm import tqdm

# -----------------------------
# Paths
# -----------------------------
VIDEO_DIR = "dataset_videos"       # split videos folder (train/val/fight/non_fight)
FRAME_DIR = "dataset_frames"       # output frames for training
FPS = 5                             # frames per second to extract

# -----------------------------
# Function to extract frames
# -----------------------------
def extract_frames(input_dir, output_dir, fps=5):
    for split in ["train", "val"]:
        for cls in ["fight", "non_fight"]:
            cls_in_path = os.path.join(input_dir, split, cls)
            cls_out_path = os.path.join(output_dir, split, cls)
            os.makedirs(cls_out_path, exist_ok=True)

            for video_file in tqdm(os.listdir(cls_in_path), desc=f"Processing {split}/{cls}"):
                if not (video_file.endswith(".mp4") or video_file.endswith(".avi")):
                    continue
                video_path = os.path.join(cls_in_path, video_file)
                cap = cv2.VideoCapture(video_path)
                frame_count = 0

                if not cap.isOpened():
                    print(f"Could not open video: {video_path}")
                    continue

                while True:
                    ret, frame = cap.read()
                    if not ret:
                        break
                    # Save frames every N frames to control fps
                    if int(cap.get(cv2.CAP_PROP_POS_FRAMES)) % max(1, int(cap.get(cv2.CAP_PROP_FPS) // fps)) == 0:
                        frame_name = f"{os.path.splitext(video_file)[0]}_frame{frame_count}.jpg"
                        cv2.imwrite(os.path.join(cls_out_path, frame_name), frame)
                        frame_count += 1

                cap.release()

# -----------------------------
# Run frame extraction
# -----------------------------
extract_frames(VIDEO_DIR, FRAME_DIR, FPS)
print("Frame extraction complete!")
