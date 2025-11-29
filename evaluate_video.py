import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import cv2
import numpy as np
import os

# -----------------------------
# CONFIG
# -----------------------------
MODEL_PATH = "models/resnet18_rlvs.pth"   # your trained model
VIDEO_PATH = r"C:\Users\mabir\Desktop\MSRDS\sample_test.avi"       # the new video to test
FRAME_INTERVAL = 2                  # process every 10th frame (to speed up)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -----------------------------
# MODEL LOADING
# -----------------------------
print("🔹 Loading model...")
model = models.resnet18(weights=None)
num_ftrs = model.fc.in_features
model.fc = nn.Linear(num_ftrs, 2)
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model = model.to(DEVICE)
model.eval()
print("✅ Model loaded successfully.")

# -----------------------------
# PREPROCESSING PIPELINE
# -----------------------------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# -----------------------------
# VIDEO READING + INFERENCE
# -----------------------------
cap = cv2.VideoCapture(VIDEO_PATH)
if not cap.isOpened():
    print(f"❌ Could not open video: {VIDEO_PATH}")
    exit()

predictions = []
frame_count = 0

print("🎥 Running inference on video...")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    if frame_count % FRAME_INTERVAL == 0:
        img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img_pil = Image.fromarray(img)
        input_tensor = transform(img_pil).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        outputs = model(input_tensor)
        probs = torch.softmax(outputs, dim=1)
        conf, pred = torch.max(probs, 1)

        # ⚙️ Confidence-based adjustment
        if conf.item() < 0.6:
            # If confidence is low, assume safe / non-fight
            pred = torch.tensor(1)  # 1 = non-fight

        predictions.append(pred.item())

frame_count += 1


cap.release()

# -----------------------------
# AGGREGATE RESULTS
# -----------------------------
fight_count = predictions.count(0)
nonfight_count = predictions.count(1)
total = len(predictions)

if total == 0:
    print("⚠️ No frames processed.")
else:
    fight_ratio = fight_count / total
    nonfight_ratio = nonfight_count / total

    print(f"🧾 Frames analyzed: {total}")
    print(f"⚔️ Fight frames: {fight_count} ({fight_ratio:.2f})")
    print(f"🕊️ Non-fight frames: {nonfight_count} ({nonfight_ratio:.2f})")

    if fight_ratio > 0.8:
        print("🚨 ALERT: This video is classified as **FIGHT / UNSAFE** ⚠️")
    else:
        print("✅ This video is classified as **NON-FIGHT / SAFE** 🕊️")
