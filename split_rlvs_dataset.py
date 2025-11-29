import os
import shutil
import random

# Paths
SOURCE_DIR = "dataset_raw"  # your raw videos
TARGET_DIR = "dataset_videos"

# Create folder structure
for split in ["train", "val"]:
    for cls in ["fight", "non_fight"]:
        os.makedirs(os.path.join(TARGET_DIR, split, cls), exist_ok=True)

# Gather files
fight_videos = sorted([f for f in os.listdir(os.path.join(SOURCE_DIR, "fight")) if f.endswith(".mp4")])
nonfight_videos = sorted([f for f in os.listdir(os.path.join(SOURCE_DIR, "non_fight")) if f.endswith(".mp4")])

# Shuffle for randomness
random.shuffle(fight_videos)
random.shuffle(nonfight_videos)

# Split 80% train / 20% val
def split_and_copy(videos, cls_name):
    split_idx = int(0.8 * len(videos))
    train_videos = videos[:split_idx]
    val_videos = videos[split_idx:]

    for v in train_videos:
        shutil.copy(os.path.join(SOURCE_DIR, cls_name, v),
                    os.path.join(TARGET_DIR, "train", cls_name, v))
    for v in val_videos:
        shutil.copy(os.path.join(SOURCE_DIR, cls_name, v),
                    os.path.join(TARGET_DIR, "val", cls_name, v))

    return len(train_videos), len(val_videos)  # return counts

train_fight_count, val_fight_count = split_and_copy(fight_videos, "fight")
train_nonfight_count, val_nonfight_count = split_and_copy(nonfight_videos, "non_fight")

print("Dataset split complete!")
print(f"Train fight: {train_fight_count}, val fight: {val_fight_count}")
print(f"Train non-fight: {train_nonfight_count}, val non-fight: {val_nonfight_count}")
