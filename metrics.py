# metrics.py - Upgrade Evaluation Metrics: Compute precision/recall/F1/AUC-ROC/confusion/sensitivity, plots

import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import ViTForImageClassification, ViTImageProcessor
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix, roc_auc_score, roc_curve
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# Load model and processor
model = ViTForImageClassification.from_pretrained('/data/vit_finetuned')
processor = ViTImageProcessor.from_pretrained('/data/vit_finetuned')
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model.to(device)

# Load calibration
calib = torch.load('/data/calibration_temp.pth')
temperature = calib['temperature']

# Load val data
val_df = pd.read_csv('/data/val_cleaned.csv')
key_labels = ['No Finding', 'Pneumonia', 'Tuberculosis', 'Lung Cancer', 'Edema', 'Consolidation', 'Pleural Effusion']
label_to_id = {l: i for i, l in enumerate(key_labels)}

class ChestXrayDataset(torch.utils.data.Dataset):
    def __init__(self, df, processor, images_dir):
        self.df = df
        self.processor = processor
        self.images_dir = images_dir

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = os.path.join(self.images_dir, row['Image Index'])
        image = Image.open(img_path).convert('RGB')
        label = label_to_id[row['single_label']]
        encoding = self.processor(image, return_tensors='pt')
        return {
            'pixel_values': encoding['pixel_values'].flatten(),
            'labels': torch.tensor(label, dtype=torch.long)
        }

val_dataset = ChestXrayDataset(val_df, processor, '/data/chest_xray/images/')
val_loader = DataLoader(val_dataset, batch_size=8, shuffle=False)

# Collect preds and trues
model.eval()
preds = []
trues = []
probs = []

with torch.no_grad():
    for batch in val_loader:
        pixel_values = batch['pixel_values'].to(device)
        labels = batch['labels'].to(device)
        outputs = model(pixel_values=pixel_values)
        logits = outputs.logits / temperature  # calibrated
        prob = torch.softmax(logits, dim=1)
        pred = prob.argmax(dim=1)
        preds.extend(pred.cpu().numpy())
        trues.extend(labels.cpu().numpy())
        probs.extend(prob.cpu().numpy())

# Metrics
precision = precision_score(trues, preds, average='weighted', zero_division=0)
recall = recall_score(trues, preds, average='weighted', zero_division=0)
f1 = f1_score(trues, preds, average='weighted', zero_division=0)
conf_matrix = confusion_matrix(trues, preds)

print("Metrics Table:")
print(f"Precision: {precision:.4f}")
print(f"Recall: {recall:.4f}")
print(f"F1: {f1:.4f}")

# Sensitivity for TB (recall for positive class)
tb_idx = label_to_id['Tuberculosis']
tp = conf_matrix[tb_idx, tb_idx]
fn = conf_matrix[tb_idx, :].sum() - tp
sensitivity_tb = tp / (tp + fn) if (tp + fn) > 0 else 0
print(f"Sensitivity (TB): {sensitivity_tb:.4f}")

# Confusion matrix plot
plt.figure(figsize=(8, 6))
sns.heatmap(conf_matrix, annot=True, fmt='d', xticklabels=key_labels, yticklabels=key_labels)
plt.title('Confusion Matrix')
plt.savefig('/data/confusion_matrix.png')
print("Confusion matrix saved to /data/confusion_matrix.png")

# ROC AUC
probs = np.array(probs)
trues_bin = np.eye(len(key_labels))[trues]  # one-hot
auc_scores = []
for i in range(len(key_labels)):
    if trues_bin[:, i].sum() > 0:
        auc_score = roc_auc_score(trues_bin[:, i], probs[:, i])
        auc_scores.append(auc_score)
        print(f"AUC for {key_labels[i]}: {auc_score:.4f}")
    else:
        auc_scores.append(0)

# ROC plot for TB
fpr, tpr, _ = roc_curve(trues_bin[:, tb_idx], probs[:, tb_idx])
plt.figure()
plt.plot(fpr, tpr, label=f'TB ROC (AUC = {auc_scores[tb_idx]:.2f})')
plt.plot([0, 1], [0, 1], 'k--')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve for Tuberculosis')
plt.legend()
plt.savefig('/data/roc_tb.png')
print("ROC plot saved to /data/roc_tb.png")
