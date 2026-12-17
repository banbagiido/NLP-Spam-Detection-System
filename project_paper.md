# Email Spam Detection with TF-IDF and Word2Vec: A Comparison of Four Approaches

## 1. Problem statement and motivation

Unwanted email is a practical problem because it consumes users' time and can expose them to fraudulent offers, credential theft and malicious links. This project investigates whether traditional natural language processing (NLP) and machine-learning methods can classify an email message as spam or ham (legitimate email) using its text. A spam filter could help an individual or an organization prioritize suspicious messages, although a model's prediction should not be treated as a guarantee that an email is safe.

The task is binary text classification. The target label is `1` for spam and `0` for ham. Both types of mistakes matter. A false negative allows spam to pass as legitimate, while a false positive may hide an important normal email. For that reason, the project compares precision, recall and F1 for the spam class instead of relying on accuracy alone. The model-selection rule is to choose the approach with the highest spam-class F1 on the validation set.

## 2. Dataset and preprocessing

### Dataset source and exploration

The project uses the `SetFit/enron_spam` dataset hosted on Hugging Face. It is a version of the Enron Spam Email Dataset and contains email subject-and-message text with a spam/ham label. The upstream CSV project is `MWiechmann/enron_spam_data`. The Hugging Face dataset card does not specify a separate license; the upstream CSV repository identifies its project license as GPL-3.0. The dataset files are not included in this project repository. Anyone reusing the data should review the upstream license and the original corpus terms.

The raw dataset contains 33,716 records: 17,171 spam messages and 16,545 ham messages. There are 51 missing or empty text values and no missing labels. The raw data contains 3,253 duplicate text entries and no text that appears with conflicting labels. The mean message length is 310.6 words and the median is 153 words. Ham messages are longer on average (361.8 words; median 175) than spam messages (261.3 words; median 137).

Exploratory analysis also showed differences in frequent vocabulary. Common ham terms include Enron-related names and business terms, while common spam terms include words such as “http,” “email,” “money,” “free” and “price.” The token `enron` occurs in approximately 45.9% of ham messages and almost none of the spam messages. This is an important dataset artifact: a model may learn to recognize the source of the email rather than only general spam characteristics.

### Cleaning and data split

The cleaning steps are implemented in `preprocessing.py`, rather than being performed only in the written report:

1. Rows with missing or empty text or missing labels are removed.
2. HTML tags and repeated whitespace are normalized using regular expressions.
3. Labels are converted to integers (`0` for ham and `1` for spam).
4. Texts associated with conflicting labels are removed. The exploration found no such conflicts.
5. Exact duplicate texts are removed before splitting.

After text normalization, 3,528 duplicate rows are removed and 30,137 unique messages remain: 15,590 ham and 14,547 spam. The duplicate count after cleaning is slightly higher than the raw duplicate count because whitespace normalization can make additional messages identical.

The cleaned data is split with stratification into 70% training (21,095 messages), 10% validation (3,014 messages) and 20% test (6,028 messages), using `random_state=42`. The scripts check that no text is shared between the splits. TF-IDF vectorizers and Word2Vec are fitted using training data only; validation and test text are transformed using the already-fitted representations. This prevents the vectorizer vocabulary and IDF values from being learned from the held-out data.

### Preprocessing comparison

Three TF-IDF configurations were compared using Logistic Regression with `C=1` on the same validation split. The stopword-removal configuration deliberately preserves negation terms such as “not,” “no,” “nor,” “never” and “without,” because removing them can reverse the meaning of a message.

| Preprocessing | Validation spam F1 |
|---|---:|
| Unigrams | 0.9834 |
| **Unigrams + bigrams** | **0.9867** |
| Unigrams, stopwords removed (negation kept) | 0.9837 |

Unigrams plus bigrams achieved the highest validation spam F1 (0.9867), so that configuration was selected for the final TF-IDF models. The difference is modest, but the comparison was performed on the same validation set.

## 3. Approaches

A majority-class baseline is included for reference. It always predicts the most common training label, which is ham. Four distinct machine-learning approaches are then trained and evaluated using the same data split.

**A. TF-IDF + Multinomial Naive Bayes.** TF-IDF represents each message using weighted token features. Multinomial Naive Bayes estimates how likely the features are under each class and applies the Bayes rule to classify a message. It is a common and computationally efficient baseline for text classification. The smoothing parameter `alpha` was selected from 0.1, 0.5 and 1.0 using validation spam F1.

**B. TF-IDF + Logistic Regression.** Logistic Regression learns a linear decision function over the TF-IDF features. Its regularization parameter `C` and the use of balanced class weights were selected on the validation set. Candidate values were `C = 0.1`, `1` and `10`, with class weighting either disabled or balanced.

**C. TF-IDF + Linear Support Vector Machine.** A linear SVM finds a separating boundary with a large margin between the classes. Linear models are effective for sparse, high-dimensional text representations. The regularization parameter `C` was selected from 0.1, 1 and 10 using validation spam F1. This approach was included as an independently researched model.

**D. Average Word2Vec + Random Forest.** Word2Vec learns dense 100-dimensional word vectors from the training messages using the CBOW architecture. Each email is represented by the average of the vectors for the words it contains. A Random Forest with 100 trees then predicts the class. This approach tests a dense word-embedding representation against the sparse TF-IDF representation. The Random Forest was run with 100 trees and was not hyperparameter-tuned.

For each model, the validation set is used to select settings and identify the best approach. The test set is reserved for the final comparison. The baseline is not eligible to be selected as the final model.

## 4. Results and discussion

The selected model is the approach with the highest validation spam F1. Linear SVM achieved 0.9911, narrowly ahead of Logistic Regression at 0.9901. The saved model is therefore TF-IDF + Linear SVM with `C=1`.

### Test-set comparison

| Approach | Validation spam F1 | Accuracy | Spam precision | Spam recall | Spam F1 | Macro F1 |
|---|---:|---:|---:|---:|---:|---:|
| Majority-class baseline | 0.0000 | 0.5173 | 0.0000 | 0.0000 | 0.0000 | 0.3409 |
| TF-IDF + Naive Bayes | 0.9863 | 0.9862 | 0.9876 | 0.9838 | 0.9857 | 0.9862 |
| TF-IDF + Logistic Regression | 0.9901 | 0.9914 | 0.9877 | 0.9945 | 0.9911 | 0.9914 |
| **TF-IDF + Linear SVM** | **0.9911** | **0.9914** | **0.9884** | **0.9938** | **0.9911** | **0.9914** |
| Average Word2Vec + Random Forest | 0.9751 | 0.9778 | 0.9731 | 0.9811 | 0.9771 | 0.9777 |

All four trained models outperform the majority-class baseline. TF-IDF + Linear SVM and TF-IDF + Logistic Regression perform almost identically on the test set: both display 0.9911 spam F1 and 0.9914 accuracy when rounded to four decimal places. Logistic Regression has a negligibly higher unrounded test F1, but the model was not reselected using test results. Linear SVM remains the selected model because it achieved the highest validation spam F1, as defined before test evaluation.

The TF-IDF models outperform average Word2Vec + Random Forest in this experiment. One possible explanation is that TF-IDF preserves strong individual token and phrase signals, while averaging word vectors can lose specific word and word-order information. This is an interpretation of the observed comparison, not a separately tested causal explanation.

### Selected model report

The selected Linear SVM achieved 99.14% test accuracy. Its per-class results are:

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Ham | 0.9942 | 0.9891 | 0.9916 | 3,118 |
| Spam | 0.9884 | 0.9938 | 0.9911 | 2,910 |

The confusion matrix, with true labels as rows and predicted labels as columns in the order ham then spam, is:

```text
[[3084   34]
 [  18 2892]]
```

The model correctly identifies 2,892 of 2,910 spam emails and 3,084 of 3,118 ham emails. It misses 18 spam messages and incorrectly flags 34 legitimate messages. These results show strong performance on this particular held-out split, but they do not establish equivalent performance on modern or unrelated email.

## 5. Error analysis and examples

The selected model makes 52 errors out of 6,028 test messages. There are 34 false positives (ham classified as spam) and 18 false negatives (spam classified as ham). Ten misclassified examples were inspected. The average length of all error messages is 406.8 words, compared with 316.0 words for the complete test set. This average is affected by a few unusually long emails, so message length alone does not explain the mistakes.

Five representative error types from the inspected examples are:

1. **Automated group notice (false negative):** a spam-labelled message that says the sender is not subscribed to a mailing list was predicted as ham. Its administrative wording resembles a legitimate system notification.
2. **Business correspondence (false positive):** a normal email discussing a software licence and a delayed reply was predicted as spam. Commercial vocabulary may overlap with promotional language.
3. **Short financial newsletter subject (false positive):** a short subject line about routes to retirement was predicted as spam. With very little context, the classifier has limited evidence.
4. **Spam containing code (false negative):** a spam message advertising free software and a bonus while including JavaScript was predicted as ham. The unusual formatting and code may not match the most common spam patterns.
5. **Personal sale correspondence (false positive):** legitimate replies about the details of a boat sale were predicted as spam, likely because words about price, products and sales resemble marketing content.

Other inspected errors included very short forwarded messages, legitimate newsletters with “click here” and “unsubscribe” language, and spam messages with unusual or random text. These examples show that words associated with advertising are not exclusive to spam, and that unusual spam can lack the vocabulary learned from the training set. The anonymized error categories are saved in `results/error_analysis_summary.csv`; the raw email bodies are intentionally not distributed.

### Sanity checks on new text

The saved model was also tested on five manually composed example messages that are separate from the test set:

| New text | Prediction |
|---|---|
| Congratulations! You have been selected to receive a free cruise. Click here now to claim your prize before it expires. | **Spam** |\n| Hi Sarah, can we move tomorrow's project meeting to 3 pm? I will send the updated agenda this afternoon. | **Ham** |\n| Your account will be suspended. Verify your password immediately using the link below to avoid losing access. | **Spam** |\n| This is not a promotion, just a reminder that last month's invoice is attached for your records. | **Ham** |\n| Cheap meds, no prescription needed, order today and save 80 percent!!! | **Spam** |\n\nThe predictions are recorded in `results/sanity_checks.csv`. These examples demonstrate how to call the prediction function, but five examples are not a large enough sample to measure generalization.\n
## 6. Limitations and lessons learned

The main limitation is the dataset's age and source. The emails are associated with the Enron corpus and mostly represent communication from the late 1990s and early 2000s. Current phishing tactics, modern email services, short mobile messages and image-based spam may have different patterns. In addition, the word `enron` occurs in approximately 45.9% of ham messages and almost none of the spam messages. The model may therefore use dataset-specific clues that would not exist in a different organization. This project identifies that risk but does not quantify its effect by removing those clues and retraining.

The classifier uses text only. It does not inspect sender addresses, authentication results, headers, URLs, attachments or images. It also uses one stratified random split and one random seed; an independent, newer dataset and repeated validation would provide stronger evidence. The Word2Vec + Random Forest approach was not tuned, so its score may not represent its best possible configuration. Finally, the five sanity-check messages are illustrative rather than a comprehensive real-world test.

A useful next step would be to evaluate the saved pipeline on a separate, recent email dataset, remove or mask Enron-specific names and dates, and compare the results. Additional work could tune the Random Forest and examine the cost of false positives versus false negatives for a real email-filtering use case.

## References

1. Metsis, V., Androutsopoulos, I., & Paliouras, G. (2006). *Spam Filtering with Naive Bayes – Which Naive Bayes?* Third Conference on Email and Anti-Spam (CEAS 2006). https://nlp.cs.aueb.gr/pubs/ceas2006_paper.pdf
2. Mikolov, T., Chen, K., Corrado, G., & Dean, J. (2013). *Efficient Estimation of Word Representations in Vector Space.* https://arxiv.org/abs/1301.3781
3. Pedregosa, F., et al. (2011). Scikit-learn: Machine Learning in Python. *Journal of Machine Learning Research, 12*, 2825–2830. https://www.jmlr.org/papers/v12/pedregosa11a.html
4. Řehůřek, R., & Sojka, P. (2010). *Software Framework for Topic Modelling with Large Corpora.* LREC 2010 Workshop on New Challenges for NLP Frameworks. https://www.muni.cz/en/research/publications/884893
5. SetFit. *enron_spam* dataset. https://huggingface.co/datasets/SetFit/enron_spam
6. Wiechmann, M. *Enron-Spam dataset preprocessed in a single, clean CSV file.* https://github.com/MWiechmann/enron_spam_data
