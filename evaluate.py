"""
evaluate.py - Steps 10, 12, 13: test-set evaluation of every approach, error analysis,
important words and sanity checks.
Run:  python evaluate.py   (run train.py first)
"""
import os

import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             confusion_matrix, classification_report, ConfusionMatrixDisplay)

from predict import predict_texts

os.makedirs("results/figures", exist_ok=True)

# 1) Load test data, all test predictions and the saved best model
print("\n=== 1) Load ===")
test_df = pd.read_csv("dataset/processed/test.csv")
preds = pd.read_csv("results/test_predictions.csv")
val_table = pd.read_csv("results/validation_scores.csv")
best_model = joblib.load("models/best_model.joblib")
best_name = best_model["name"]
y_test = test_df["label"].values
assert len(preds) == len(test_df), "test_predictions.csv does not match test.csv. Run train.py again."
print("Test emails:", len(test_df), "| Best model:", best_name)


def get_scores(y_true, y_pred):
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision_spam": precision_score(y_true, y_pred, pos_label=1, zero_division=0),
        "Recall_spam": recall_score(y_true, y_pred, pos_label=1, zero_division=0),
        "F1_spam": f1_score(y_true, y_pred, pos_label=1, zero_division=0),
        "Macro_F1": f1_score(y_true, y_pred, average="macro", zero_division=0),
    }


# 2) Comparison table (every approach on the same test set)
print("\n=== 2) Comparison table (test set) ===")
rows = []
for _, v in val_table.iterrows():
    rows.append({"Approach": v["Approach"], "Settings": v["Settings"],
                 "Val_F1_spam": v["Val_F1_spam"], **get_scores(y_test, preds[v["Approach"]].values)})
table = pd.DataFrame(rows)
table.to_csv("results/model_comparison.csv", index=False)
print(table.round(4).to_string(index=False))
print("\nBest model was selected on VALIDATION spam F1:", best_name)

# 3) Best model: per-class report and confusion matrix
print("\n=== 3) Best model on the test set ===")
best_pred = preds[best_name].values
report = classification_report(y_test, best_pred, target_names=["ham", "spam"], digits=4)
print(report)
cm = confusion_matrix(y_test, best_pred)
print("Confusion matrix (rows = true, cols = predicted; order ham, spam):")
print(cm)
with open("results/best_model_report.txt", "w") as f:
    f.write(f"Best model: {best_name}\n\n{report}\nConfusion matrix:\n{cm}\n")
ConfusionMatrixDisplay(cm, display_labels=["ham", "spam"]).plot(cmap="Blues")
plt.title("Best model: confusion matrix (test)")
plt.tight_layout()
plt.savefig("results/figures/confusion_matrix.png", dpi=150)
plt.close()

# 4) Error analysis
print("\n=== 4) Error analysis (best model, test set) ===")
errors = test_df.copy()
errors["predicted"] = best_pred
errors = errors[errors["label"] != errors["predicted"]].copy()
errors["n_words"] = errors["text"].str.split().str.len()
errors.to_csv("results/errors.csv", index=False)
n_fp = ((errors["label"] == 0) & (errors["predicted"] == 1)).sum()
n_fn = ((errors["label"] == 1) & (errors["predicted"] == 0)).sum()
print(f"Total errors: {len(errors)} | ham predicted as spam: {n_fp} | spam predicted as ham: {n_fn}")
print("Average words: errors =", round(errors["n_words"].mean(), 1),
      "| all test emails =", round(test_df["text"].str.split().str.len().mean(), 1))
for i, (_, row) in enumerate(errors.head(10).iterrows(), start=1):
    true_name = "spam" if row["label"] == 1 else "ham"
    pred_name = "spam" if row["predicted"] == 1 else "ham"
    print(f"\nError {i}: true = {true_name}, predicted = {pred_name}")
    print("  ", row["text"][:300])

# 5) Interpretation: most important words (TF-IDF models only)
print("\n=== 5) Important words ===")
if best_model["kind"] == "tfidf":
    clf = best_model["clf"]
    if hasattr(clf, "coef_"):
        weights = clf.coef_[0]
    else:
        weights = clf.feature_log_prob_[1] - clf.feature_log_prob_[0]
    words = np.array(best_model["vectorizer"].get_feature_names_out())
    order = np.argsort(weights)
    print("Top spam words:", list(words[order[-15:]][::-1]))
    print("Top ham words: ", list(words[order[:15]]))
else:
    print("Word2Vec features are dense vectors, so there are no single-word weights to print.")

# 6) Sanity checks on new texts written by the author
print("\n=== 6) Sanity checks (new texts) ===")
new_texts = [
    "Congratulations! You have been selected to receive a free cruise. Click here now to claim your prize before it expires.",
    "Hi Sarah, can we move tomorrow's project meeting to 3 pm? I will send the updated agenda this afternoon.",
    "Your account will be suspended. Verify your password immediately using the link below to avoid losing access.",
    "This is not a promotion, just a reminder that last month's invoice is attached for your records.",
    "Cheap meds, no prescription needed, order today and save 80 percent!!!",
]
new_preds = predict_texts(best_model, new_texts)
for text, pred in zip(new_texts, new_preds):
    print(f"[{'SPAM' if pred == 1 else 'HAM '}] {text}")
pd.DataFrame({"text": new_texts, "prediction": ["spam" if p == 1 else "ham" for p in new_preds]}) \
    .to_csv("results/sanity_checks.csv", index=False)
