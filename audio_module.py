# audio_module.py
import os
import tempfile
import subprocess
from typing import List, Dict
import numpy as np
import torch
import librosa
import soundfile as sf
from transformers import AutoTokenizer, AutoModelForSequenceClassification, pipeline

# -------------------------------------------------------------------
# CONFIGURATION
# -------------------------------------------------------------------
SAMPLE_RATE = 16000

TEXT_MODEL_PATH = "models/text_classifier"   # your fine-tuned model
ACOUSTIC_SAMPLE_RATE = 16000


# -------------------------------------------------------------------
# AUDIO EXTRACTION
# -------------------------------------------------------------------
def extract_audio(video_or_audio_path: str, out_wav: str = None, sr: int = SAMPLE_RATE):
    """Extracts audio track from video/audio file using FFmpeg."""
    if out_wav is None:
        fd, out_wav = tempfile.mkstemp(suffix=".wav")
        os.close(fd)

    cmd = [
        "ffmpeg", "-y",
        "-i", video_or_audio_path,
        "-map", "0:a:0",
        "-ac", "1",
        "-ar", str(sr),
        "-vn",
        "-c:a", "pcm_s16le",
        out_wav
    ]

    subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

    if not os.path.exists(out_wav) or os.path.getsize(out_wav) < 1000:
        return None

    return out_wav


# -------------------------------------------------------------------
# TEXT-TOXICITY PIPELINE (YOUR TRAINED MODEL)
# -------------------------------------------------------------------
class TextToxicityModel:
    def __init__(self, model_path=TEXT_MODEL_PATH):
        print("[INFO] Loading toxicity classifier:", model_path)
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_path)
        self.model.eval()
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device)

    def score_text(self, text_list: List[str]) -> List[float]:
        """Return toxicity probability for each text using your trained MiniLM model."""
        if not text_list:
            return [0.0]

        enc = self.tokenizer(
            text_list,
            padding=True,
            truncation=True,
            max_length=128,
            return_tensors="pt"
        ).to(self.device)

        with torch.no_grad():
            logits = self.model(**enc).logits
            probs = torch.softmax(logits, dim=1)
            toxic_probs = probs[:, 1].cpu().numpy().tolist()

        return toxic_probs


# -------------------------------------------------------------------
# ACOUSTIC AGGRESSION (Kept heuristic but effective)
# -------------------------------------------------------------------
def compute_acoustic_aggression(wav_path: str):
    y, sr = librosa.load(wav_path, sr=ACOUSTIC_SAMPLE_RATE, mono=True)
    duration = len(y) / sr
    if duration == 0:
        return {"vocal_aggression_score": 0.0, "duration": 0.0}

    # RMS energy
    rms = librosa.feature.rms(y=y)[0]
    energy_score = float(np.tanh(np.mean(rms) * 10))

    # Pitch variability
    try:
        f0 = librosa.yin(y, fmin=50, fmax=500, sr=sr)
        pitch_var = np.var(f0[np.isfinite(f0)]) if np.any(np.isfinite(f0)) else 0
        pitch_score = float(np.tanh(pitch_var / 1000))
    except:
        pitch_score = 0.0

    vocal_score = 0.65 * energy_score + 0.35 * pitch_score
    vocal_score = float(min(1.0, max(0.0, vocal_score)))

    return {
        "vocal_aggression_score": vocal_score,
        "duration": duration
    }


# -------------------------------------------------------------------
# MAIN AUDIO MODULE
# -------------------------------------------------------------------
class AudioModule:
    def __init__(self):
        self.text_model = TextToxicityModel()

    def analyze(self, input_path: str):
        # Extract audio
        wav = extract_audio(input_path)
        if wav is None:
            return {"audio_active": False}

        # Acoustic aggression
        acoustic = compute_acoustic_aggression(wav)

        # Transcribe audio in chunks using Whisper small model
        transcriber = pipeline(
            "automatic-speech-recognition",
            model="openai/whisper-tiny.en",
            device=0 if torch.cuda.is_available() else -1
        )

        y, sr = librosa.load(wav, sr=SAMPLE_RATE)
        total_sec = len(y) / sr

        segments = []
        start = 0
        chunk_size = 8  # seconds

        while start < total_sec:
            end = min(total_sec, start + chunk_size)

            s = int(start * sr)
            e = int(end * sr)

            tmp_fd, tmp_clip = tempfile.mkstemp(suffix=".wav")
            os.close(tmp_fd)
            sf.write(tmp_clip, y[s:e], sr)

            try:
                out = transcriber(tmp_clip)
                text = out.get("text", "").strip()
            except:
                text = ""

            segments.append({"start": start, "end": end, "text": text})
            os.remove(tmp_clip)

            start = end

        # Toxicity scoring using trained classifier
        texts = [seg["text"] for seg in segments if seg["text"].strip() != ""]
        toxic_probs = self.text_model.score_text(texts)

        # Attach toxicity to each segment
        idx = 0
        for seg in segments:
            if seg["text"].strip() != "":
                seg["toxic_prob"] = toxic_probs[idx]
                idx += 1
            else:
                seg["toxic_prob"] = 0.0

        # FINAL DECISION: Option A → MAX toxicity
        max_toxicity = max([seg["toxic_prob"] for seg in segments], default=0.0)

        return {
            "audio_active": True,
            "duration": acoustic["duration"],
            "text_segments": segments,
            "toxicity_prob": float(max_toxicity),
            "vocal_aggression_score": acoustic["vocal_aggression_score"],
        }
