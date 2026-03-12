# hard_neg.py - Hard Negative Mining: Collect misclassified, re-train with weight

import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from transformers import ViTForImageClassification, ViTImageProcessor
from torch.optim import AdamW
import numpy as np

# Load model and processor
model = ViTForImageClassification.from_pretrained('/data/vit_finetuned')
processor = ViTImageProcessor.from_pretrained('/data/vit_finetuned')
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model.to(device)

# Load data
train_df = pd.read_csv('/data/train_cleaned.csv')
val_df = pd.read_csv('/data/val_cleaned.csv')

key_labels = ['No Finding', 'Pneumonia', 'Tuberculosis', 'Lung Cancer', 'Edema', 'Consolidation', 'Pleural Effusion']
label_to_id = {l: i for i, l in enumerate(key_labels)}

class ChestXrayDataset(Dataset):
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

# Collect misclassified (hard negatives)
model.eval()
hard_negatives = []
with torch.no_grad():
    for batch in val_loader:
        pixel_values = batch['pixel_values'].to(device)
        labels = batch['labels'].to(device)
        outputs = model(pixel_values=pixel_values)
        preds = outputs.logits.argmax(dim=1)
        for i in range(len(labels)):
            if preds[i] != labels[i]:
                # Misclassified, add as hard negative
                hard_negatives.append({
                    'Image Index': val_df.iloc[i]['Image Index'],
                    'single_label': key_labels[labels[i].item()]
                })

hard_neg_df = pd.DataFrame(hard_negatives)
print(f"Collected {len(hard_neg_df)} hard negatives")

# Add to train with 2x weight
train_hard = pd.concat([train_df, hard_neg_df, hard_neg_df])  # Duplicate for 2x
train_hard = train_hard.reset_index(drop=True)

# Weighted sampler for hard negatives (higher weight)
weights = [2.0 if idx >= len(train_df) else 1.0 for idx in range(len(train_hard))]
sampler = WeightedRandomSampler(weights, num_samples=len(train_hard), replacement=True)

train_dataset = ChestXrayDataset(train_hard, processor, '/data/chest_xray/images/')
train_loader = DataLoader(train_dataset, batch_size=8, sampler=sampler)

# Retrain
optimizer = AdamW(model.parameters(), lr=1e-5)
criterion = torch.nn.CrossEntropyLoss()

epochs = 2  # Short
for epoch in range(epochs):
    model.train()
    total_loss = 0
    for batch in train_loader:
        pixel_values = batch['pixel_values'].to(device)
        labels = batch['labels'].to(device)
        outputs = model(pixel_values=pixel_values)
        loss = criterion(outputs.logits, labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    
    print(f"Epoch {epoch+1}, Loss: {total_loss / len(train_loader):.4f}")

# Evaluate before/after
# Assume before metrics from metrics.py, here after
model.eval()
preds = []
trues = []
with torch.no_grad():
    for batch in val_loader:
        pixel_values = batch['pixel_values'].to(device)
        labels = batch['labels'].to(device)
        outputs = model(pixel_values=pixel_values)
        pred = outputs.logits.argmax(dim=1)
        preds.extend(pred.cpu().numpy())
        trues.extend(labels.cpu().numpy())

from sklearn.metrics import accuracy_score, f1_score
acc_after = accuracy_score(trues, preds)
f1_after = f1_score(trues, preds, average='weighted')
print(f"After hard negatives - Accuracy: {acc_after:.4f}, F1: {f1_after:.4f}")

# Save updated model
model.save_pretrained('/data/vit_hard_neg')
processor.save_pretrained('/data/vit_hard_neg')
