from datasets import DatasetDict, Dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer
import evaluate
import numpy as np
from transformers import DataCollatorWithPadding

from datasets import load_dataset

ds = load_dataset("shawhin/phishing-site-classification")

# pre-trained model
model_path = "google-bert/bert-base-uncased"

#load model tokenizer
tokenizer = AutoTokenizer.from_pretrained(model_path)

#load model with binary classification
idtolabel = {0 : "Safe", 1 : "Not Safe"}
labeltoid = {"Safe" : 0, "Not Safe" : 1}

model = AutoModelForSequenceClassification.from_pretrained(model_path, num_labels = 2, id2label = idtolabel, label2id = labeltoid)

# freeze base model params
for name, param in model.base_model.named_parameters() :
  param.requires_grad = False

# unfreeze base model pooling layers
for name, param in model.base_model.named_parameters() :
  if "pooler" in name :
    param.requires_grad = True

# preprocessing
def preprocessing(examples) :
  return tokenizer(examples["text"], truncation = True)

tokenized_data = ds.map(preprocessing, batched = True)

# data collator
data_collator = DataCollatorWithPadding(tokenizer = tokenizer)

# eval metrices
accuracy = evaluate.load("accuracy")
auc_score = evaluate.load("roc_auc")

def compute_metrics(eval_pred) :
  predictions, labels = eval_pred

  prob = np.exp(predictions) / np.exp(predictions).sum(-1, keepdims = True)

  pos_prob = prob[:, 1]

  auc = np.round(auc_score.compute(prediction_scores = pos_prob, references = labels)['roc_auc'], 3)

  pred_class = np.argmax(predictions, axis = 1)

  acc = np.round(accuracy.compute(predictions = pred_class, references = labels)['accuracy'], 3)

  return {"Accuracy" : acc, "AUC" : auc}

# hyperparameters
lr = 2e-4
batch_size = 8
num_epochs = 10

training_args = TrainingArguments(
    output_dir = "bert-phising-classifier_teacher",
    learning_rate = lr,
    per_device_train_batch_size = batch_size,
    per_device_eval_batch_size = batch_size,
    num_train_epochs = num_epochs,
    logging_strategy = "epoch",
    eval_strategy = "epoch",
    save_strategy = "epoch",
    load_best_model_at_end = True
)

# fine tune model
trainer = Trainer(
    model = model,
    args = training_args,
    train_dataset = tokenized_data["train"],
    eval_dataset = tokenized_data["test"],
    processing_class = tokenizer,
    data_collator = data_collator,
    compute_metrics = compute_metrics
)

trainer.train()

# validation
predictions = trainer.predict(tokenized_data["validation"])

logits = predictions.predictions
labels = predictions.label_ids

metrices = compute_metrics((logits, labels))
print(metrices)