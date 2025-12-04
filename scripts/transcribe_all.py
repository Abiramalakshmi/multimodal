# scripts/transcribe_all.py
import csv
import os
from transformers import pipeline
import librosa
from tqdm import tqdm

# ---------------------------------------------------------
# CONFIG
# ---------------------------------------------------------
ASR_MODEL = "openai/whisper-tiny.en"
DEVICE = -1                          # CPU
MAX_SAMPLES = 300                    # Transcribe only FIRST 300 samples
MIN_DURATION = 0.5                   # Skip clips shorter than 0.5s
SKIP_SILENT = True
SILENCE_THRESHOLD = 0.002            # RMS threshold


# ---------------------------------------------------------
# LOAD WHISPER MODEL
# ---------------------------------------------------------
print("Loading Whisper tiny...")
asr = pipeline("automatic-speech-recognition", model=ASR_MODEL, device=DEVICE)
print("Whisper loaded.")


# ---------------------------------------------------------
# READ labels.csv
# ---------------------------------------------------------
with open("data/labels.csv", "r", encoding="utf8") as f:
    rows = list(csv.DictReader(f))

print(f"Found {len(rows)} audio samples.")

# Limit to first MAX_SAMPLES
rows = rows[:MAX_SAMPLES]
print(f"Processing first {MAX_SAMPLES} samples.")


out_rows = []


# ---------------------------------------------------------
# PROCESS EACH SAMPLE
# ---------------------------------------------------------
for r in tqdm(rows, desc="Transcribing"):
    wav = r["wav_path"]

    # Check file exists
    if not os.path.exists(wav):
        r["transcript"] = ""
        out_rows.append(r)
        continue

    # Load audio
    try:
        y, sr = librosa.load(wav, sr=16000, mono=True)
    except Exception:
        r["transcript"] = ""
        out_rows.append(r)
        continue

    duration = len(y) / sr

    # Skip short clips
    if duration < MIN_DURATION:
        r["transcript"] = ""
        out_rows.append(r)
        continue

    # Skip silent clips
    if SKIP_SILENT:
        rms = float(librosa.feature.rms(y=y)[0].mean())
        if rms < SILENCE_THRESHOLD:
            r["transcript"] = ""
            out_rows.append(r)
            continue

    # Run ASR safely
    try:
        result = asr(wav)
        text = result.get("text", "").strip()
    except Exception:
        text = ""

    r["transcript"] = text
    out_rows.append(r)


# ---------------------------------------------------------
# WRITE OUTPUT CSV
# ---------------------------------------------------------
output_path = "data/labels_transcribed.csv"
with open(output_path, "w", encoding="utf8", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
    writer.writeheader()
    writer.writerows(out_rows)

print(f"\nDone! Transcription saved to: {output_path}")
