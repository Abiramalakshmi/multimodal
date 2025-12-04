# app.py

import streamlit as st
import tempfile
import os
import cv2

# 🔹 Import the multimodal pipeline
from combined_pipeline import analyze_media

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

uploaded_file = st.file_uploader(
    "Upload Media File (Video/Audio)",
    type=["mp4", "avi", "mov", "mkv", "wav", "mp3"]
)

if uploaded_file is not None:

    # Show video preview only if video type
    if uploaded_file.type.startswith("video"):
        st.video(uploaded_file)
    else:
        st.audio(uploaded_file)

    with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(uploaded_file.name)[1]) as tfile:
        tfile.write(uploaded_file.read())
        temp_media_path = tfile.name

    if st.button("Run Analysis"):
        with st.spinner("Processing media, please wait..."):
            results = analyze_media(temp_media_path)

        st.success("Analysis Complete")

        # 📝 FORMATTED BLOCK
        st.text_area("Multimodal Analysis", results["formatted"], height=450)

        # 🔍 DETAILS SECTIONS
        with st.expander("Video Details"):
            st.json(results["details"]["video"])

        with st.expander("Audio Details"):
            st.json(results["details"]["audio"])

        st.markdown(f"### Overall Status: **{results['overall']}**")
        st.markdown(f"### Confidence: **{results['confidence']*100:.1f}%**")

        # cleanup
        try:
            os.remove(temp_media_path)
        except PermissionError:
            pass
