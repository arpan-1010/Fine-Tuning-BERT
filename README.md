# 🛡️ BERT Phishing Site Classifier

Fine-tunes a **BERT** model to classify URLs/text as ✅ **Safe** or ❌ **Not Safe** using the [`shawhin/phishing-site-classification`](https://huggingface.co/datasets/shawhin/phishing-site-classification) dataset.

## 🧠 Model

Built on [`google-bert/bert-base-uncased`](https://huggingface.co/google-bert/bert-base-uncased) with a binary classification head. Base model parameters are frozen except for the pooling layers, keeping training lightweight and efficient.

## 📊 Evaluation

Performance is measured using **Accuracy** and **AUC (ROC)** on the validation split.
