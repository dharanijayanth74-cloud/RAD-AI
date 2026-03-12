# calibration.py - Add Probability Calibration: Temperature scaling, compute ECE, tune thresholds

import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import ViTForImageClassification, ViTImageProcessor
from sklearn.metrics import roc_curve, auc
import numpy as np
import matplotlib.pyplot as plt

# Load model and processor
model = ViTForImageClassification.from_pretrained('/data/vit_finetuned')
processor = ViTImageProcessor.from_pretrained('/data/vit_finetuned')
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model.to(device)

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

# Collect logits and labels
model.eval()
logits_list = []
labels_list = []
with torch.no_grad():
    for batch in val_loader:
        pixel_values = batch['pixel_values'].to(device)
        labels = batch['labels'].to(device)
        outputs = model(pixel_values=pixel_values)
        logits_list.append(outputs.logits.cpu())
        labels_list.append(labels.cpu())

logits = torch.cat(logits_list)
labels = torch.cat(labels_list)

# Temperature scaling
class TemperatureScaling(nn.Module):
    def __init__(self, model):
        super(TemperatureScaling, self).__init__()
        self.model = model
        self.temperature = nn.Parameter(torch.ones(1))

    def forward(self, input):
        return self.model(input) / self.temperature

# Optimize temperature on val
temp_model = TemperatureScaling(model)
optimizer = torch.optim.LBFGS([temp_model.temperature], lr=0.01, max_iter=50)

def eval_temp():
    temp_model.eval()
    loss = 0
    with torch.no_grad():
        for batch in val_loader:
            pixel_values = batch['pixel_values'].to(device)
            labels = batch['labels'].to(device)
            outputs = temp_model(pixel_values)
            loss += nn.CrossEntropyLoss()(outputs, labels)
    return loss

optimizer.step(eval_temp)

print(f"Optimal temperature: {temp_model.temperature.item()}")

# Calibrated probs
calibrated_logits = logits / temp_model.temperature.item()
calibrated_probs = torch.softmax(calibrated_logits, dim=1)

# Compute ECE (Expected Calibration Error)
def ece(probs, labels, bins=10):
    confidences, predictions = probs.max(dim=1)
    accuracies = (predictions == labels).float()
    bin_boundaries = torch.linspace(0, 1, bins + 1)
    ece = 0
    for i in range(bins):
        mask = (confidences >= bin_boundaries[i]) & (confidences < bin_boundaries[i+1])
        if mask.sum() > 0:
            acc = accuracies[mask].mean()
            conf = confidences[mask].mean()
            ece += (acc - conf).abs() * mask.sum() / len(confidences)
    return ece.item()

ece_val = ece(calibrated_probs, labels)
print(f"ECE: {ece_val:.4f}")

# Tune thresholds via ROC (for TB)
tb_idx = label_to_id['Tuberculosis']
tb_probs = calibrated_probs[:, tb_idx]
tb_labels = (labels == tb_idx).float()

fpr, tpr, thresholds = roc_curve(tb_labels.numpy(), tb_probs.numpy())
roc_auc = auc(fpr, tpr)
print(f"TB ROC AUC: {roc_auc:.4f}")

# Choose threshold to maximize F1 or something
from sklearn.metrics import f1_score
best_f1 = 0
best_thresh = 0.5
for thresh in thresholds:
    preds = (tb_probs >= thresh).float()
    f1 = f1_score(tb_labels.numpy(), preds.numpy())
    if f1 > best_f1:
        best_f1 = f1
        best_thresh = thresh

print(f"Best TB threshold: {best_thresh:.2f}, F1: {best_f1:.4f}")

# Sample calibrated prob (fix uncalibrated 0.44 TB)
sample_idx = 0  # first sample
original_prob = torch.softmax(logits[sample_idx], dim=0)[tb_idx].item()
calibrated_prob = calibrated_probs[sample_idx, tb_idx].item()
print(f"Sample TB prob: Original {original_prob:.2f}, Calibrated {calibrated_prob:.2f}")

# Save calibrated model (just temperature)
torch.save({'temperature': temp_model.temperature.item()}, '/data/calibration_temp.pth')
