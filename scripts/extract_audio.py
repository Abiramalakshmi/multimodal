# scripts/extract_audio.py
import os, glob, subprocess, tempfile
from pathlib import Path
from pydub import AudioSegment  # pip install pydub
import math

FFMPEG_PATH = r"C:\Users\mabir\Downloads\ffmpeg-8.0.1-full_build\ffmpeg-8.0.1-full_build\bin\ffmpeg.exe"
SR = 16000

def extract_wav(video_path, out_wav):
    cmd = [
        FFMPEG_PATH, "-y", "-i", str(video_path),
        "-map", "0:a:0", "-ac", "1", "-ar", str(SR), "-c:a", "pcm_s16le", str(out_wav)
    ]
    subprocess.run(cmd, check=False)
    return os.path.exists(out_wav) and os.path.getsize(out_wav) > 1000

def segment_wav(wav_path, out_dir, segment_seconds=8):
    os.makedirs(out_dir, exist_ok=True)
    audio = AudioSegment.from_wav(wav_path)
    total_ms = len(audio)
    n = math.ceil(total_ms / (segment_seconds * 1000.0))
    base = Path(wav_path).stem
    paths = []
    for i in range(n):
        start = i * segment_seconds * 1000
        end = min(total_ms, (i+1)*segment_seconds*1000)
        seg = audio[start:end]
        outp = os.path.join(out_dir, f"{base}_seg{i}.wav")
        seg.export(outp, format="wav")
        paths.append(outp)
    return paths

if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--video_dir", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--segment", type=int, default=8, help="seconds per segment")
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    for vid in glob.glob(os.path.join(args.video_dir, "*.mp4")):
        base = Path(vid).stem
        wav_path = os.path.join(args.out_dir, base + ".wav")
        ok = extract_wav(vid, wav_path)
        if not ok:
            print("Failed extract:", vid); continue
        # Optional: segment into fixed-length clips
        seg_dir = os.path.join(args.out_dir, base + "_segs")
        segment_wav(wav_path, seg_dir, segment_seconds=args.segment)
        print("Extracted & segmented:", vid)
