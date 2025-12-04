import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import cv2
import tempfile
import numpy as np
import os

# ---------------------------------
#  Load model (once)
# ---------------------------------
"""@st.cache_resource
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
"""

# ---------------------------------
# ⚙️ Frame preprocessing
# ---------------------------------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# ---------------------------------
# 🎥 Inference function
# ---------------------------------
"""
def evaluate_video(video_path, model, device, frame_interval=2):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        st.error(f"Could not open video: {video_path}")
        return None

    predictions, confidences = [], []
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
                    pred = torch.tensor(1)  # assume safe / non-fight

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
        "safety_score": round(nonfight_ratio * 100, 2)
    }

    return result
"""
# ---------------------------------
# 🌐 Streamlit UI
# ---------------------------------
st.set_page_config(page_title="Safety Monitoring", layout="centered")

st.markdown("""
    <style>
    .main {
        background-color: #0e1117;
        color: white;
    }
    h1, h2, h3 {
        color: #00B4D8;
    }
    .stButton>button {
        background-color: #007BFF;
        color: white;
        border-radius: 8px;
        font-weight: bold;
    }
    .stButton>button:hover {
        background-color: #0056b3;
        color: white;
    }
    </style>
    """, unsafe_allow_html=True)

st.title("Multimodal Safety Risk Detection System")
st.markdown(
    "<h4 style='color:#16476A;'>Upload a video to detect violence and evaluate safety confidence.</h4>",
    unsafe_allow_html=True
)

model, device = load_model()

uploaded_file = st.file_uploader("Upload Video File", type=["mp4", "avi", "mov", "mkv"])

if uploaded_file is not None:
    st.video(uploaded_file)

    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tfile:
        tfile.write(uploaded_file.read())
        temp_video_path = tfile.name

    if st.button("Run Analysis"):
        with st.spinner("Processing video, please wait..."):
            results = evaluate_video(temp_video_path, model, device)

        if results is None:
            st.error("No frames were processed. Try another video.")
        else:
            # Removed st.balloons()
            st.success("Analysis Complete ")

            st.subheader("Results Summary")
            st.markdown(f"<p style='font-size:18px;'> <b>Frames analyzed:</b> {results['frames_analyzed']}</p>", unsafe_allow_html=True)
            st.markdown(f"<p style='font-size:18px;'> <b>Fight frames:</b> {results['fight_count']} ({results['fight_ratio']*100:.1f}%)</p>", unsafe_allow_html=True)
            st.markdown(f"<p style='font-size:18px;'> <b>Non-fight frames:</b> {results['nonfight_count']} ({results['nonfight_ratio']*100:.1f}%)</p>", unsafe_allow_html=True)

            if "UNSAFE" in results["final_label"]:
                st.markdown(
                    f"<div style='background-color:#FF4B4B;padding:10px;border-radius:10px;text-align:center;font-size:20px;'><b>Final Classification: {results['final_label']}</b></div>",
                    unsafe_allow_html=True
                )
            else:
                st.markdown(
                    f"<div style='background-color:#2ECC71;padding:10px;border-radius:10px;text-align:center;font-size:20px;'><b>Final Classification: {results['final_label']}</b></div>",
                    unsafe_allow_html=True
                )

            st.write(f"Safety Confidence Score: {results['safety_score']}%")
            st.progress(results['safety_score'] / 100)

        try:
            os.remove(temp_video_path)
        except PermissionError:
            pass
