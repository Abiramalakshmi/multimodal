# scripts/run_text_classifier.py
print("SCRIPT STARTED")
print("THIS IS THE REAL FILE")

import argparse
import pandas as pd
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
)
import numpy as np
from sklearn.model_selection import train_test_split


def main():
    print("MAIN FUNCTION STARTED")

    # ---------------------------------------------------------
    # ARGUMENTS
    # ---------------------------------------------------------
    p = argparse.ArgumentParser()
    p.add_argument("--csv", required=True)
    p.add_argument("--model_name", default="microsoft/MiniLM-L12-H384-uncased")
    p.add_argument("--output_dir", default="models/text_classifier")
    p.add_argument("--epochs", type=int, default=2)  
    p.add_argument("--batch_size", type=int, default=16)
    args = p.parse_args()

    print("MODEL USING:", args.model_name)
    print("Loading dataset:", args.csv)
    df = pd.read_csv(args.csv)

    df = df.dropna()
    df = df[df["text"].str.strip() != ""]

    # Rename text_label → labels
    if "text_label" in df.columns:
        df = df.rename(columns={"text_label": "labels"})
    df["labels"] = df["labels"].astype(int)

    print("Dataset size BEFORE sampling:", len(df))

    # SAMPLE 20%
    df = df.sample(frac=0.20, random_state=42)
    print("Dataset size AFTER 20% sampling:", len(df))

    # ---------------------------------------------------------
    # TRAIN/TEST SPLIT
    # ---------------------------------------------------------
    train_df, test_df = train_test_split(df, test_size=0.1, random_state=42)

    train_ds = Dataset.from_pandas(train_df)
    test_ds = Dataset.from_pandas(test_df)

    # ---------------------------------------------------------
    # TOKENIZER
    # ---------------------------------------------------------
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)

    def preprocess(batch):
        return tokenizer(
            batch["text"],
            truncation=True,
            padding="max_length",
            max_length=128,
        )

    train_ds = train_ds.map(preprocess, batched=True)
    test_ds = test_ds.map(preprocess, batched=True)

    # ---------------------------------------------------------
    # MODEL (MiniLM — faster)
    # ---------------------------------------------------------
    print("Loading model:", args.model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name,
        num_labels=2
    )

    # FREEZE BACKBONE
    print("Freezing transformer backbone...")
    for name, param in model.named_parameters():
        if "classifier" not in name:
            param.requires_grad = False

    # ---------------------------------------------------------
    # TRAINING ARGS
    # ---------------------------------------------------------
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        learning_rate=2e-5,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        num_train_epochs=args.epochs,
        weight_decay=0.01,
        logging_steps=20,
        load_best_model_at_end=True,
        disable_tqdm=False,
        save_total_limit=2,
    )

    # ---------------------------------------------------------
    # METRICS
    # ---------------------------------------------------------
    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=1)
        acc = (preds == labels).mean()
        return {"accuracy": acc}

    # ---------------------------------------------------------
    # TRAINER
    # ---------------------------------------------------------
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=test_ds,
        tokenizer=tokenizer,
        compute_metrics=compute_metrics
    )

    print("TRAINING STARTED...")
    trainer.train()

    trainer.save_model(args.output_dir)
    print("TRAINING COMPLETE. Model saved at:", args.output_dir)


if __name__ == "__main__":
    main()

print("BOTTOM OF FILE REACHED")
