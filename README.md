# Email Spam Detection with TF-IDF and Word2Vec

## Project overview

This project builds an English-language binary text classifier that labels email messages as **spam** (`1`) or **ham** / legitimate email (`0`). It compares four machine-learning approaches and a majority-class baseline. The final model is selected using spam-class F1 on a validation set, not by looking at the test results.

## Dataset

- **Dataset:** [SetFit/enron_spam on Hugging Face](https://huggingface.co/datasets/SetFit/enron_spam)
- **Upstream dataset project:** [MWiechmann/enron_spam_data](https://github.com/MWiechmann/enron_spam_data)
- **License/provenance:** The Hugging Face dataset card does not state a separate license. The upstream CSV repository identifies its project license as **GPL-3.0**. Review the upstream `LICENSE` and the original Enron corpus terms before reuse or redistribution. This repository does not redistribute the email dataset.
- **Raw size:** 33,716 email records (16,545 ham and 17,171 spam).
- **After cleaning:** 30,137 unique emails (15,590 ham and 14,547 spam).
- **Text column:** `text` (email subject and message).
- **Target column:** `label` (`0` = ham, `1` = spam).

The raw dataset is downloaded by `eda.py` the first time the project is run. It is deliberately excluded from this GitHub repository because it contains email content and is not needed to distribute the trained project.

## Data exploration and cleaning

The exploratory analysis checks missing and empty text, duplicate messages, conflicting labels, class balance, message length and frequent words. In the raw data there are 51 missing/empty texts, 3,253 exact duplicate text entries, and no texts with conflicting labels. After normalizing whitespace and removing HTML tags, 3,528 duplicate rows are removed; the cleaned dataset contains 30,137 rows.

The split is stratified and uses `random_state=42`:

| Split | Emails | Share |
|---|---:|---:|
| Training | 21,095 | 70% |
| Validation | 3,014 | 10% |
| Test | 6,028 | 20% |

Duplicates are removed before splitting. A code check confirms there is no text overlap between the three splits. TF-IDF and Word2Vec are fitted using training text only.

## Preprocessing comparison

Logistic Regression (`C=1`) was evaluated with three TF-IDF configurations on the same validation set. Negation words such as `not`, `no` and `never` are preserved when stopwords are removed.

| Preprocessing | Validation spam F1 |
|---|---:|
| Unigrams | 0.9834 |
| **Unigrams + bigrams** | **0.9867** |
| Unigrams, stopwords removed (negation kept) | 0.9837 |

Unigrams plus bigrams produced the highest validation spam F1 and was used for the final TF-IDF approaches.

## Models compared

All approaches use the same train/validation/test split.

| Approach | Text representation | Classifier |
|---|---|---|
| Baseline | None | Majority-class prediction |
| A | TF-IDF | Multinomial Naive Bayes |
| B | TF-IDF | Logistic Regression |
| C | TF-IDF | Linear Support Vector Machine |
| D | Average Word2Vec vectors (100 dimensions) | Random Forest (100 trees) |

Naive Bayes, Logistic Regression and Linear SVM settings were selected using validation spam F1. The Random Forest was run with 100 trees and was not hyperparameter-tuned. The baseline is included as a reference and is not eligible to become the selected model.

## Test results

| Approach | Validation spam F1 | Accuracy | Spam precision | Spam recall | Spam F1 | Macro F1 |
|---|---:|---:|---:|---:|---:|---:|
| Majority-class baseline | 0.0000 | 0.5173 | 0.0000 | 0.0000 | 0.0000 | 0.3409 |
| TF-IDF + Naive Bayes | 0.9863 | 0.9862 | 0.9876 | 0.9838 | 0.9857 | 0.9862 |
| TF-IDF + Logistic Regression | 0.9901 | 0.9914 | 0.9877 | 0.9945 | 0.9911 | 0.9914 |
| **TF-IDF + Linear SVM** | **0.9911** | **0.9914** | **0.9884** | **0.9938** | **0.9911** | **0.9914** |
| Average Word2Vec + Random Forest | 0.9751 | 0.9778 | 0.9731 | 0.9811 | 0.9771 | 0.9777 |

**Selected model: TF-IDF + Linear SVM (`C=1`).** It achieved the highest validation spam F1 (0.9911). Logistic Regression is effectively tied on the test set when the results are rounded to four decimal places. The model was not changed after test evaluation.

The selected model's test confusion matrix (true labels by rows; predicted labels by columns; order: ham, spam) is:

```text
[[3084   34]
 [  18 2892]]
```

It correctly classified 3,084 ham and 2,892 spam messages. It incorrectly marked 34 ham messages as spam and missed 18 spam messages.

## Error analysis and sanity checks

The selected model made 52 errors among 6,028 test emails: 34 false positives and 18 false negatives. Ten misclassified examples were inspected. The errors included legitimate newsletters containing promotional language, business emails mentioning prices or sales, very short legitimate messages, spam containing unusual/random text, and spam-like automated group notices. The average length of the misclassified emails was 406.8 words, compared with 316.0 words for all test emails; the long-message average is influenced by a small number of very long messages.

Five manually composed example messages were passed to the saved model:

| New text | Prediction |
|---|---|
| Congratulations! You have been selected to receive a free cruise. Click here now to claim your prize before it expires. | **SPAM** |\n| Hi Sarah, can we move tomorrow's project meeting to 3 pm? I will send the updated agenda this afternoon. | **HAM** |\n| Your account will be suspended. Verify your password immediately using the link below to avoid losing access. | **SPAM** |\n| This is not a promotion, just a reminder that last month's invoice is attached for your records. | **HAM** |\n| Cheap meds, no prescription needed, order today and save 80 percent!!! | **SPAM** |\n\nThe same predictions are recorded in `results/sanity_checks.csv`. These are illustrative checks, not a substitute for evaluation on a large independent dataset.\n
## Repository structure

```text
.
├── app.py
├── client/
│   └── index.html
├── dataset/
│   ├── raw/                 # downloaded locally; not committed
│   └── processed/           # generated locally; not committed
├── eda.py
├── evaluate.py
├── models/
│   └── best_model.joblib
├── predict.py
├── preprocessing.py
├── project_paper.md
├── README.md
├── requirements.txt
├── results/
│   ├── best_model_report.txt
│   ├── error_analysis_summary.csv
│   ├── figures/
│   ├── model_comparison.csv
│   ├── preprocessing_comparison.csv
│   ├── sanity_checks.csv
│   └── validation_scores.csv
└── train.py
```

## Setup and run

Use Python 3.13 and the package versions in `requirements.txt`. Run these commands from the project root in Windows PowerShell:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt

python eda.py
python preprocessing.py
python train.py
python evaluate.py
python predict.py "Free prize, click now!"
```

On macOS/Linux, create and activate the environment with:

```bash
python3.13 -m venv .venv
source .venv/bin/activate
```

The `eda.py` step downloads the dataset. The next three scripts create the cleaned splits, train and select the best model, and evaluate all approaches on the held-out test set. Training can take several minutes depending on the computer.

### Optional web interface

After running the training pipeline (or when the included best model is available), start the local app:

```powershell
python app.py
```

Open `http://127.0.0.1:5000` in a browser, enter an email, and click **Check**. The app is for local demonstration only; it is not a production email security service.

## Limitations

- The dataset is historical and associated with Enron-era email. Modern phishing, current spam campaigns and image-based spam may behave differently.
- The model uses message text only; it does not inspect sender reputation, email headers, URLs, attachments or images.
- Dataset-specific clues may inflate the measured score. For example, the word `enron` appears in about 45.9% of ham messages and almost none of the spam messages. The model may learn these corpus artifacts.
- The evaluation uses one stratified random split. Results should be checked on newer, independent email data before real-world use.
- The five sanity checks are illustrative examples, not evidence of general performance.

## References

1. Metsis, V., Androutsopoulos, I., & Paliouras, G. (2006). *Spam Filtering with Naive Bayes – Which Naive Bayes?* Third Conference on Email and Anti-Spam (CEAS 2006). [Paper](https://nlp.cs.aueb.gr/pubs/ceas2006_paper.pdf).
2. Mikolov, T., Chen, K., Corrado, G., & Dean, J. (2013). *Efficient Estimation of Word Representations in Vector Space.* [arXiv:1301.3781](https://arxiv.org/abs/1301.3781).
3. Pedregosa, F., et al. (2011). Scikit-learn: Machine Learning in Python. *Journal of Machine Learning Research, 12*, 2825–2830. [Paper](https://www.jmlr.org/papers/v12/pedregosa11a.html).
4. Řehůřek, R., & Sojka, P. (2010). *Software Framework for Topic Modelling with Large Corpora.* LREC 2010 Workshop on New Challenges for NLP Frameworks. [Paper record](https://www.muni.cz/en/research/publications/884893).
5. SetFit. *enron_spam* dataset. [Hugging Face dataset page](https://huggingface.co/datasets/SetFit/enron_spam).
6. Wiechmann, M. *Enron-Spam dataset preprocessed in a single, clean CSV file.* [Upstream repository](https://github.com/MWiechmann/enron_spam_data).
