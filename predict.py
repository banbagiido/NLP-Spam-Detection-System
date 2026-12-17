"""
predict.py - clean text + predict spam/ham with the saved best model.
Run:  python predict.py "Your email text here"
"""
import re
import sys

import joblib
import numpy as np


def clean_text(text):
    """Same cleaning used for training: remove HTML tags and extra spaces."""
    text = re.sub(r"<[^>]+>", " ", str(text))
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def tokenize(text):
    """Lowercase word tokens (keeps 'not', 'no', 'never')."""
    return re.findall(r"[a-z']+", text.lower())


def doc_vector(tokens, w2v):
    """Average Word2Vec vector of the known words in one email."""
    vectors = [w2v.wv[w] for w in tokens if w in w2v.wv]
    if len(vectors) == 0:
        return np.zeros(w2v.vector_size)
    return np.mean(vectors, axis=0)


def predict_texts(model, texts):
    """model = dict saved by model.py. Returns an array of 0 (ham) / 1 (spam)."""
    texts = [clean_text(t) for t in texts]
    if model["kind"] == "tfidf":
        features = model["vectorizer"].transform(texts)
    else:
        features = np.array([doc_vector(tokenize(t), model["w2v"]) for t in texts])
    return model["clf"].predict(features)


if __name__ == "__main__":
    model = joblib.load("models/best_model.joblib")
    print("Loaded model:", model["name"])
    texts = sys.argv[1:] or ["Win a free prize now! Click here to claim your reward."]
    for text, pred in zip(texts, predict_texts(model, texts)):
        print(f"{'SPAM' if pred == 1 else 'HAM '} <- {text[:100]}")
