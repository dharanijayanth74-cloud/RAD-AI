# train.py - Improve Model Strategy & Training with Fixes: Upgrade to ViT, FocalLoss, class weights, Grad-CAM, fine-tune

import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import ViTForImageClassification, ViTImageProcessor
from torch.optim import AdamW
from sklearn.metrics import accuracy_score
import os
from PIL import Image
import numpy as np
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from pytorch_grad_cam.utils.image import show_cam_on_image
import cv2

# Focal Loss implementation
class FocalLoss(nn.Module):
    def __init__(self, alpha=1, gamma=2, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        ce_loss = nn.CrossEntropyLoss(reduction='none')(inputs, targets)
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss

# Load cleaned data
train_df = pd.read_csv('/data/train_cleaned.csv')
val_df = pd.read_csv('/data/val_cleaned.csv')

key_labels = ['No Finding', 'Pneumonia', 'Tuberculosis', 'Lung Cancer', 'Edema', 'Consolidation', 'Pleural Effusion']
label_to_id = {l: i for i, l in enumerate(key_labels)}
id_to_label = {i: l for l, i in label_to_id.items()}

# Dataset class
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

# Processor and model
processor = ViTImageProcessor.from_pretrained('google/vit-base-patch16-224')
model = ViTForImageClassification.from_pretrained(
    'google/vit-base-patch16-224',
    num_labels=len(key_labels),
    id2label=id_to_label,
    label2id=label_to_id,
    ignore_mismatched_sizes=True
)

# Class weights (inverse frequency)
label_counts = train_df['single_label'].value_counts()
weights = torch.tensor([1.0 / label_counts[l] for l in key_labels], dtype=torch.float)
weights /= weights.sum()  # normalize

# Loss
criterion = FocalLoss(alpha=weights)

# Optimizer
optimizer = AdamW(model.parameters(), lr=1e-5)

# Datasets and loaders
train_dataset = ChestXrayDataset(train_df, processor, '/data/chest_xray/images/')
val_dataset = ChestXrayDataset(val_df, processor, '/data/chest_xray/images/')
train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=8, shuffle=False)

# Grad-CAM setup
target_layers = [model.vit.encoder.layer[-1].layernorm_before]  # Last layer
cam = GradCAM(model=model, target_layers=target_layers)

# Training
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model.to(device)

epochs = 5  # Short for demo
for epoch in range(epochs):
    model.train()
    total_loss = 0
    for batch in train_loader:
        pixel_values = batch['pixel_values'].to(device)
        labels = batch['labels'].to(device)
        outputs = model(pixel_values=pixel_values, labels=labels)
        loss = criterion(outputs.logits, labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    
    avg_loss = total_loss / len(train_loader)
    print(f"Epoch {epoch+1}, Loss: {avg_loss:.4f}")
    
    # Validation
    model.eval()
    preds = []
    trues = []
    with torch.no_grad():
        for batch in val_loader:
            pixel_values = batch['pixel_values'].to(device)
            labels = batch['labels'].to(device)
            outputs = model(pixel_values=pixel_values)
            preds.extend(outputs.logits.argmax(dim=1).cpu().numpy())
            trues.extend(labels.cpu().numpy())
    
    acc = accuracy_score(trues, preds)
    print(f"Val Accuracy: {acc:.4f}")

# Save model
model.save_pretrained('/data/vit_finetuned')
processor.save_pretrained('/data/vit_finetuned')

# Sample Grad-CAM
sample_row = val_df.sample(1).iloc[0]
img_path = os.path.join('/data/chest_xray/images/', sample_row['Image Index'])
image = Image.open(img_path).convert('RGB')
input_tensor = processor(image, return_tensors='pt')['pixel_values'].to(device)
label = label_to_id[sample_row['single_label']]

targets = [ClassifierOutputTarget(label)]
grayscale_cam = cam(input_tensor=input_tensor, targets=targets)
grayscale_cam = grayscale_cam[0, :]
image_np = np.array(image.resize((224, 224))) / 255.0
visualization = show_cam_on_image(image_np, grayscale_cam, use_rgb=True)
cv2.imwrite('/data/grad_cam_sample.png', visualization)
print("Sample Grad-CAM saved to /data/grad_cam_sample.png")
