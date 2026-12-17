"""
train.py - Steps 8-9, 11: preprocessing comparison, vectorization, training and tuning
of 4 approaches (tuned on the VALIDATION set), best model selection and saving.
Run:  python train.py   (run eda.py and preprocessing.py first)
"""
import os
import warnings

import joblib
import numpy as np
import pandas as pd
from gensim.models import Word2Vec
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

from predict import tokenize, doc_vector

warnings.filterwarnings("ignore", category=UserWarning)  # sklearn stop-word notices
os.makedirs("models", exist_ok=True)
os.makedirs("results", exist_ok=True)

# 1) Load the splits made by preprocessing.py
print("\n=== 1) Load train / validation / test ===")
train_df = pd.read_csv("dataset/processed/train.csv")
val_df = pd.read_csv("dataset/processed/val.csv")
test_df = pd.read_csv("dataset/processed/test.csv")
X_train_text, y_train = train_df["text"].tolist(), train_df["label"].values
X_val_text, y_val = val_df["text"].tolist(), val_df["label"].values
X_test_text = test_df["text"].tolist()  # test labels are NOT used in this script
print("Train:", len(train_df), "| Validation:", len(val_df), "| Test:", len(test_df))

rows = []         # validation scores (one row per approach)
stored = {}       # approach name -> model dict
test_preds = {}   # approach name -> predictions on test texts (scored in evaluate.py)

# 2) Baseline: always predict the most common class of the training set
print("\n=== 2) Baseline (majority class) ===")
baseline = DummyClassifier(strategy="most_frequent").fit(np.zeros((len(y_train), 1)), y_train)
val_f1 = f1_score(y_val, baseline.predict(np.zeros((len(y_val), 1))), pos_label=1, zero_division=0)
rows.append({"Approach": "Baseline: majority class", "Settings": "-", "Val_F1_spam": val_f1})
test_preds["Baseline: majority class"] = baseline.predict(np.zeros((len(X_test_text), 1)))
print("Baseline validation spam F1:", round(val_f1, 4))

# 3) Preprocessing comparison (same split, same model: Logistic Regression C=1)
print("\n=== 3) Preprocessing comparison (validation spam F1) ===")
negations = {"not", "no", "nor", "never", "cannot", "none", "nobody", "nothing", "neither", "without"}
custom_stopwords = sorted(set(ENGLISH_STOP_WORDS) - negations)  # stopwords out, negation kept
configs = {
    "unigrams": dict(ngram_range=(1, 1)),
    "unigrams + bigrams": dict(ngram_range=(1, 2)),
    "unigrams, stopwords removed (negation kept)": dict(ngram_range=(1, 1), stop_words=custom_stopwords),
}
prep_results = {}
for name, params in configs.items():
    vec = TfidfVectorizer(min_df=2, max_features=50000, **params)
    Xtr = vec.fit_transform(X_train_text)          # fit on TRAIN only
    Xva = vec.transform(X_val_text)
    clf = LogisticRegression(C=1.0, max_iter=1000).fit(Xtr, y_train)
    prep_results[name] = f1_score(y_val, clf.predict(Xva), pos_label=1)
    print(f"{name:48s} val F1 = {prep_results[name]:.4f}")
best_prep = max(prep_results, key=prep_results.get)
print("Best preprocessing:", best_prep)
pd.DataFrame({"Preprocessing": list(prep_results), "Val_F1_spam": list(prep_results.values())}) \
    .to_csv("results/preprocessing_comparison.csv", index=False)

# 4) Final TF-IDF features (fit on train only)
print("\n=== 4) TF-IDF features ===")
vectorizer = TfidfVectorizer(min_df=2, max_features=50000, **configs[best_prep])
X_train = vectorizer.fit_transform(X_train_text)
X_val = vectorizer.transform(X_val_text)
X_test = vectorizer.transform(X_test_text)
print("Matrix shape (train):", X_train.shape)

# 5) Approaches A, B, C: try each setting, keep the best on the VALIDATION set
print("\n=== 5) TF-IDF approaches (tuned on validation) ===")


def tune(name, candidates, make_model):
    best_f1, best_setting, best_clf = -1, None, None
    for setting in candidates:
        clf = make_model(setting).fit(X_train, y_train)
        f1 = f1_score(y_val, clf.predict(X_val), pos_label=1)
        print(f"  {name} {setting}: val F1 = {f1:.4f}")
        if f1 > best_f1:
            best_f1, best_setting, best_clf = f1, setting, clf
    rows.append({"Approach": name, "Settings": str(best_setting), "Val_F1_spam": best_f1})
    test_preds[name] = best_clf.predict(X_test)
    stored[name] = {"name": name, "kind": "tfidf", "vectorizer": vectorizer, "clf": best_clf}


tune("A: TF-IDF + Naive Bayes", [{"alpha": a} for a in [0.1, 0.5, 1.0]],
     lambda s: MultinomialNB(**s))
tune("B: TF-IDF + Logistic Regression",
     [{"C": c, "class_weight": w} for c in [0.1, 1, 10] for w in [None, "balanced"]],
     lambda s: LogisticRegression(max_iter=1000, **s))
tune("C: TF-IDF + Linear SVM", [{"C": c} for c in [0.1, 1, 10]],
     lambda s: LinearSVC(max_iter=5000, **s))

# 6) Approach D: average Word2Vec + Random Forest (Word2Vec trained on TRAIN text only)
print("\n=== 6) Word2Vec + Random Forest ===")
train_tokens = [tokenize(t) for t in X_train_text]
w2v = Word2Vec(sentences=train_tokens, vector_size=100, window=5, min_count=2, sg=0, seed=42, workers=1)
print("Word2Vec vocabulary size:", len(w2v.wv))
Xw_train = np.array([doc_vector(t, w2v) for t in train_tokens])
Xw_val = np.array([doc_vector(tokenize(t), w2v) for t in X_val_text])
Xw_test = np.array([doc_vector(tokenize(t), w2v) for t in X_test_text])
rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1).fit(Xw_train, y_train)
val_f1 = f1_score(y_val, rf.predict(Xw_val), pos_label=1)
name = "D: Avg Word2Vec + Random Forest"
rows.append({"Approach": name, "Settings": "100 trees, 100-dim vectors", "Val_F1_spam": val_f1})
test_preds[name] = rf.predict(Xw_test)
stored[name] = {"name": name, "kind": "w2v", "w2v": w2v, "clf": rf}
print("Validation F1:", round(val_f1, 4))

# 7) Select the best model: highest VALIDATION spam F1 (baseline is not eligible)
print("\n=== 7) Validation scores and best model ===")
val_table = pd.DataFrame(rows)
val_table.to_csv("results/validation_scores.csv", index=False)
print(val_table.round(4).to_string(index=False))
eligible = val_table[val_table["Approach"].isin(stored.keys())]
best_name = eligible.loc[eligible["Val_F1_spam"].idxmax(), "Approach"]
print("\nSelection rule: highest spam F1 on the validation set.")
print("Best model:", best_name)

# 8) Save test predictions of every approach (scored in evaluate.py) and ONLY the best model
pd.DataFrame(test_preds).to_csv("results/test_predictions.csv", index=False)
joblib.dump(stored[best_name], "models/best_model.joblib")
print("Saved results/test_predictions.csv and models/best_model.joblib")
