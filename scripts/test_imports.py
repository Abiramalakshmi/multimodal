print("TEST FILE STARTED")

print("Testing pandas...")
import pandas as pd
print("✓ pandas ok")

print("Testing datasets...")
from datasets import Dataset
print("✓ datasets ok")

print("Testing transformers...")
from transformers import AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer
print("✓ transformers ok")

print("Testing sklearn...")
from sklearn.model_selection import train_test_split
print("✓ sklearn ok")

print("ALL IMPORTS SUCCESSFUL")
