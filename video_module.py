# video_module.py
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import cv2

# ---------------------
# Load video model
# ---------------------
def load_model():
    MODEL_PATH = "models/resnet18_rlvs.pth"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = models.resnet18(weights=None)
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, 2)

    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model = model.to(device)
    model.eval()

    return model, device


# ---------------------
# Frame preprocessing
# ---------------------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])


# ---------------------
# Evaluate video
# ---------------------
def evaluate_video(video_path, model, device, frame_interval=2):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Could not open video: {video_path}")
        return None

    predictions = []
    confidences = []
    frame_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_count % frame_interval == 0:
            img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img_pil = Image.fromarray(img)

            input_tensor = transform(img_pil).unsqueeze(0).to(device)

            with torch.no_grad():
                outputs = model(input_tensor)
                probs = torch.softmax(outputs, dim=1)
                conf, pred = torch.max(probs, 1)

                if conf.item() < 0.6:
                    pred = torch.tensor(1)

                predictions.append(pred.item())
                confidences.append(conf.item())

        frame_count += 1

    cap.release()

    if not predictions:
        return None

    fight_count = predictions.count(0)
    nonfight_count = predictions.count(1)
    total = len(predictions)

    fight_ratio = fight_count / total
    nonfight_ratio = nonfight_count / total

    result = {
        "frames_analyzed": total,
        "fight_count": fight_count,
        "nonfight_count": nonfight_count,
        "fight_ratio": fight_ratio,
        "nonfight_ratio": nonfight_ratio,
        "final_label": "UNSAFE (Fight)" if fight_ratio > 0.8 else "SAFE (Non-fight)",
        "safety_score": round(nonfight_ratio * 100, 2),
    }

    return result
