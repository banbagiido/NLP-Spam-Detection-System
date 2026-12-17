
import os
import re
from collections import Counter

import pandas as pd
import matplotlib
matplotlib.use("Agg")  # save figures to files (no window needed)
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

os.makedirs("dataset/raw", exist_ok=True)
os.makedirs("results/figures", exist_ok=True)

# 1) Load (download once from Hugging Face, then reuse the saved CSV)
print("\n=== 1) Load raw data ===")
RAW_PATH = "dataset/raw/raw.csv"
if not os.path.exists(RAW_PATH):
    from datasets import load_dataset
    hf = load_dataset("SetFit/enron_spam")
    print("Splits found:", list(hf.keys()))
    raw = pd.concat([hf[s].to_pandas() for s in hf.keys()], ignore_index=True)
    raw.to_csv(RAW_PATH, index=False)

df = pd.read_csv(RAW_PATH)
print("Columns:", list(df.columns))
if "text" not in df.columns or "label" not in df.columns:
    raise SystemExit("Expected columns 'text' and 'label'. Check the columns printed above.")
print(df.head(3))

# 2) Basic information
print("\n=== 2) Basic information ===")
print("Rows, columns:", df.shape)
print("Missing text:", df["text"].isna().sum())
print("Missing label:", df["label"].isna().sum())
print("Empty text (after strip):", (df["text"].fillna("").str.strip() == "").sum())
print("Label values:", sorted(df["label"].dropna().unique()))

# 3) Duplicates and conflicting labels
print("\n=== 3) Duplicates and conflicting labels ===")
print("Duplicate texts (extra copies):", df["text"].duplicated().sum())
n_labels = df.dropna(subset=["text"]).groupby("text")["label"].nunique()
print("Texts that appear with more than one label:", (n_labels > 1).sum())

# 4) Class balance
print("\n=== 4) Class balance (0 = ham, 1 = spam) ===")
print(df["label"].value_counts())
print(df["label"].value_counts(normalize=True).round(3))

# 5) Text length
print("\n=== 5) Text length (words) ===")
df["n_words"] = df["text"].fillna("").str.split().str.len()
print(df["n_words"].describe().round(1))
print("Mean / median words by class:")
print(df.groupby("label")["n_words"].agg(["mean", "median"]).round(1))

# 6) Frequent words per class (stopwords removed)
print("\n=== 6) Most frequent words per class ===")
top_words = {}
for label, name in [(0, "ham"), (1, "spam")]:
    counter = Counter()
    for text in df.loc[df["label"] == label, "text"].dropna():
        words = re.findall(r"[a-z']+", text.lower())
        counter.update(w for w in words if w not in ENGLISH_STOP_WORDS and len(w) > 2)
    top_words[name] = counter.most_common(15)
    print(name, "->", top_words[name])

# 7) Leakage risks: words that could leak the label because of how the dataset was built
print("\n=== 7) Leakage risk checks ===")
for word in ["enron", "http", "<html"]:
    has_word = df["text"].fillna("").str.contains(word, case=False, regex=False)
    print(f"Share of emails containing '{word}' by class:")
    print(has_word.groupby(df["label"]).mean().round(3))

# 8) Examples
print("\n=== 8) Examples (first 200 characters) ===")
for label, name in [(0, "ham"), (1, "spam")]:
    for text in df.loc[df["label"] == label, "text"].dropna().head(2):
        print(f"[{name}] {text[:200]!r}")

# 9) Charts
print("\n=== 9) Save charts ===")
counts = df["label"].value_counts().sort_index()
plt.figure(figsize=(4, 3))
plt.bar(["ham", "spam"], counts.values, color=["steelblue", "indianred"])
plt.title("Class balance")
plt.ylabel("Emails")
plt.tight_layout()
plt.savefig("results/figures/class_balance.png", dpi=150)
plt.close()

plt.figure(figsize=(6, 3))
plt.hist(df["n_words"].clip(upper=1000), bins=50, color="gray")
plt.title("Email length in words (clipped at 1000)")
plt.xlabel("Words")
plt.ylabel("Emails")
plt.tight_layout()
plt.savefig("results/figures/text_length.png", dpi=150)
plt.close()

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, name, color in zip(axes, ["ham", "spam"], ["steelblue", "indianred"]):
    words, freq = zip(*top_words[name])
    ax.barh(words[::-1], freq[::-1], color=color)
    ax.set_title(f"Top words: {name}")
plt.tight_layout()
plt.savefig("results/figures/top_words.png", dpi=150)
plt.close()
print("Saved 3 figures in results/figures/")
