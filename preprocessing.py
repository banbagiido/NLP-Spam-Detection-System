"""
preprocessing.py - Steps 5-7: clean the data, then split 70% train / 10% validation / 20% test.
Run:  python preprocessing.py   (run eda.py first, it downloads the dataset)
"""
import os

import pandas as pd
from sklearn.model_selection import train_test_split

from predict import clean_text  # same cleaning is reused for new emails

os.makedirs("dataset/processed", exist_ok=True)

# 1) Load raw data
print("\n=== 1) Load raw data ===")
RAW_PATH = "dataset/raw/raw.csv"
if not os.path.exists(RAW_PATH):
    raise SystemExit("dataset/raw/raw.csv not found. Run: python eda.py")
df = pd.read_csv(RAW_PATH)
data = df[["text", "label"]].copy()
n_start = len(data)
print("Rows at start:", n_start)

# 2) Remove missing or empty text/labels
print("\n=== 2) Remove missing / empty ===")
data = data.dropna(subset=["text", "label"])
data = data[data["text"].astype(str).str.strip() != ""]
print("Rows left:", len(data))

# 3) Remove HTML tags and extra spaces
print("\n=== 3) Clean HTML and spaces ===")
data["text"] = data["text"].apply(clean_text)
data = data[data["text"] != ""]
data["label"] = data["label"].astype(int)
print("Rows left:", len(data))

# 4) Conflicting labels: same text, different labels -> drop all copies
print("\n=== 4) Conflicting labels ===")
n_labels = data.groupby("text")["label"].nunique()
conflict_texts = n_labels[n_labels > 1].index
print("Texts with conflicting labels:", len(conflict_texts))
data = data[~data["text"].isin(conflict_texts)]

# 5) Remove duplicates BEFORE splitting (so no text is in both train and test)
print("\n=== 5) Remove duplicates ===")
before = len(data)
data = data.drop_duplicates(subset="text").reset_index(drop=True)
print("Duplicates removed:", before - len(data))
print("Rows: start =", n_start, "| clean =", len(data))
print("Class counts after cleaning (0 = ham, 1 = spam):")
print(data["label"].value_counts())
data.to_csv("dataset/processed/cleaned.csv", index=False)

# 6) Split: 70% train, 10% validation, 20% test (stratified)
print("\n=== 6) Split 70 / 10 / 20 ===")
train_full, test_df = train_test_split(
    data, test_size=0.20, random_state=42, stratify=data["label"]
)
# validation = 10% of ALL data = 12.5% of the remaining 80%
train_df, val_df = train_test_split(
    train_full, test_size=0.125, random_state=42, stratify=train_full["label"]
)
total = len(data)
for name, part in [("train", train_df), ("validation", val_df), ("test", test_df)]:
    print(f"{name:10s}: {len(part):6d} rows ({len(part) / total:.1%}) | spam share {part['label'].mean():.3f}")

# 7) Safety check: no text shared between splits
print("\n=== 7) Leakage check ===")
print("Train & test overlap:", len(set(train_df["text"]) & set(test_df["text"])))
print("Train & validation overlap:", len(set(train_df["text"]) & set(val_df["text"])))
print("Validation & test overlap:", len(set(val_df["text"]) & set(test_df["text"])))

train_df.to_csv("dataset/processed/train.csv", index=False)
val_df.to_csv("dataset/processed/val.csv", index=False)
test_df.to_csv("dataset/processed/test.csv", index=False)
print("\nSaved train.csv, val.csv, test.csv in dataset/processed/")
