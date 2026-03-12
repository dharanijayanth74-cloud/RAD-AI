# icd_improve.py - Improve ICD Precision: Fine-tune ClinicalBERT on MIMIC-CXR, top-k thresholding, rule-based checks, hybrid with CV

import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments
from sklearn.metrics import accuracy_score, precision_score
import numpy as np

# Assume MIMIC-CXR data downloaded: reports and ICD codes
# Download from https://physionet.org/content/mimic-cxr/2.0.0/
# Assume CSV: mimic_cxr_reports.csv with 'report' and 'icd_codes' (multi-label)
df = pd.read_csv('/data/mimic_cxr_reports.csv')

# ICD codes to predict (top common)
icd_labels = ['J18.9', 'A15.0', 'C34.90', 'R60.9', 'J98.1', 'J91.8']  # Matching our list
icd_to_id = {l: i for i, l in enumerate(icd_labels)}

# Multi-label: assume 'icd_codes' is comma-separated
df['icd_list'] = df['icd_codes'].str.split(',')
df['labels'] = df['icd_list'].apply(lambda x: [1 if icd in x else 0 for icd in icd_labels])

# Sample small subset
df = df.sample(n=5000, random_state=42)

# Dataset
class ICDDataset(Dataset):
    def __init__(self, df, tokenizer):
        self.df = df
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        text = row['report']
        labels = torch.tensor(row['labels'], dtype=torch.float)
        encoding = self.tokenizer(text, truncation=True, padding='max_length', max_length=512, return_tensors='pt')
        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels': labels
        }

# Model
model_name = 'emilyalsentzer/Bio_ClinicalBERT'
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=len(icd_labels), problem_type='multi_label_classification')

# Split
train_df, val_df = train_test_split(df, test_size=0.2, random_state=42)
train_dataset = ICDDataset(train_df, tokenizer)
val_dataset = ICDDataset(val_df, tokenizer)

# Training
training_args = TrainingArguments(
    output_dir='/data/icd_model',
    num_train_epochs=3,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    evaluation_strategy='epoch',
    save_strategy='epoch',
    logging_dir='/data/logs',
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
)

trainer.train()

# Evaluate
predictions = trainer.predict(val_dataset)
preds = (torch.sigmoid(torch.tensor(predictions.predictions)) > 0.5).int().numpy()
trues = predictions.label_ids

precision = precision_score(trues, preds, average='micro', zero_division=0)
print(f"ICD Precision: {precision:.4f}")

# Top-k thresholding
def predict_topk(text, k=3):
    inputs = tokenizer(text, return_tensors='pt', truncation=True, max_length=512)
    outputs = model(**inputs)
    probs = torch.sigmoid(outputs.logits).squeeze()
    topk = torch.topk(probs, k)
    return [icd_labels[i] for i in topk.indices.tolist()]

# Rule-based: if 'pulmonary' not in report, skip pulmonary codes
def rule_based_filter(report, codes):
    filtered = []
    for code in codes:
        if code in ['A15.0', 'J18.9', 'J98.1', 'J91.8']:  # Pulmonary
            if 'pulmonary' in report.lower():
                filtered.append(code)
        else:
            filtered.append(code)
    return filtered

# Hybrid with CV: assume CV findings as input
def hybrid_icd(report, cv_findings):
    codes = predict_topk(report)
    codes = rule_based_filter(report, codes)
    # Add CV-based: if 'Pneumonia' in cv_findings, prioritize J18.9
    if 'Pneumonia' in cv_findings:
        if 'J18.9' not in codes:
            codes.append('J18.9')
    return codes[:5]  # Top 5

# Sample precise ICD
sample_report = "The chest X-ray shows pneumonia in the left lung."
cv_findings = "Pneumonia"
icd_sample = hybrid_icd(sample_report, cv_findings)
print(f"Sample ICD: {icd_sample}")

# Save model
model.save_pretrained('/data/icd_model')
tokenizer.save_pretrained('/data/icd_model')
