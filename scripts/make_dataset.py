# scripts/make_dataset.py
import os, csv, glob
from pathlib import Path

def gather(audio_root, out_csv):
    rows = []
    for cls_dir in ["fight", "nonfight"]:
        path = os.path.join(audio_root, cls_dir)
        if not os.path.exists(path): continue
        for wav in glob.glob(os.path.join(path, "**", "*.wav"), recursive=True):
            sid = Path(wav).stem
            audio_label = 1 if cls_dir=="fight" else 0   # choose mapping: 1 = aggressive
            # text_label unknown initially: set to -1 (to be annotated later)
            rows.append([sid, wav, audio_label, -1])
    with open(out_csv, "w", newline="", encoding="utf8") as f:
        writer = csv.writer(f)
        writer.writerow(["sample_id","wav_path","audio_label","text_label"])
        writer.writerows(rows)

if __name__ == "__main__":
    gather("data/audio_raw", "data/labels.csv")
    print("labels.csv written")
