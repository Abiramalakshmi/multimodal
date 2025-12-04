import pandas as pd
import numpy as np
import os

# ===============================
# PATHS
# ===============================
transcribed_path = "datasets/transcribed/labels_transcribed.csv"
jigsaw_train_path = "datasets/jigsaw/train.csv"
hate_speech_path = "datasets/hate_speech/hate_speech_raw.csv"

output_path = "output/final_training_text_data.csv"

# ===============================
# 1️⃣ LOAD YOUR TRANSCRIBED DATA
# ===============================
print("Loading transcribed dataset...")
df_trans = pd.read_csv(transcribed_path, encoding="latin1")

# keep only transcript + text_label
df_trans = df_trans[["transcript", "text_label"]]

# rename columns to final format
df_trans = df_trans.rename(columns={
    "transcript": "text",
    "text_label": "text_label"
})

# remove empty transcripts or -1 labels
df_trans = df_trans[df_trans["text"].notna()]
df_trans = df_trans[df_trans["text_label"].isin([0, 1])]

print("Transcribed cleaned:", df_trans.shape)

# ===============================
# 2️⃣ CLEAN JIGSAW DATASET
# ===============================
print("Loading jigsaw dataset...")
df_jig = pd.read_csv(jigsaw_train_path)

# create binary label
df_jig["text_label"] = df_jig[
    ["toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate"]
].sum(axis=1).apply(lambda x: 1 if x > 0 else 0)

# keep only required columns
df_jig = df_jig[["comment_text", "text_label"]]
df_jig = df_jig.rename(columns={"comment_text": "text"})

df_jig = df_jig[df_jig["text"].notna()]

print("Jigsaw cleaned:", df_jig.shape)

# ===============================
# 3️⃣ CLEAN HATE SPEECH DATASET
# ===============================
print("Loading Hate Speech dataset...")
df_hate = pd.read_csv(hate_speech_path)

# convert class → binary
df_hate["text_label"] = df_hate["class"].apply(
    lambda x: 1 if x in [0, 1] else 0
)

# keep only required columns
df_hate = df_hate[["tweet", "text_label"]]
df_hate = df_hate.rename(columns={"tweet": "text"})

df_hate = df_hate[df_hate["text"].notna()]

print("Hate Speech cleaned:", df_hate.shape)

# ===============================
# 4️⃣ MERGE ALL DATASETS
# ===============================
print("Merging all datasets...")

df_final = pd.concat([df_trans, df_jig, df_hate], ignore_index=True)

# drop duplicates
df_final = df_final.drop_duplicates(subset=["text"])

print("Final dataset shape:", df_final.shape)

# ===============================
# 5️⃣ SAVE FINAL CSV
# ===============================
os.makedirs("output", exist_ok=True)
df_final.to_csv(output_path, index=False)

print("\nFINAL CSV SAVED AT:", output_path)
print("Done!")
