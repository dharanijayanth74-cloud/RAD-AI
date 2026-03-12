# fp_reduce.py - Reduce False TB Overcalls: Add lung segmentation, auxiliary prediction, multi-task loss, retrain

import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import ViTForImageClassification, ViTImageProcessor
import segmentation_models_pytorch as smp
from torch.optim import AdamW
from sklearn.metrics import confusion_matrix
import os
from PIL import Image
import numpy as np

# Load cleaned data
train_df = pd.read_csv('/data/train_cleaned.csv')
val_df = pd.read_csv('/data/val_cleaned.csv')

key_labels = ['No Finding', 'Pneumonia', 'Tuberculosis', 'Lung Cancer', 'Edema', 'Consolidation', 'Pleural Effusion']
label_to_id = {l: i for i, l in enumerate(key_labels)}

# Multi-task model: ViT + Segmentation + Auxiliary (upper-lobe for TB)
class MultiTaskModel(nn.Module):
    def __init__(self, vit_model, num_classes):
        super(MultiTaskModel, self).__init__()
        self.vit = vit_model.vit  # Use ViT backbone
        self.classifier = nn.Linear(768, num_classes)  # Classification head
        self.segmentation = smp.DeepLabV3('resnet50', classes=2, encoder_weights='imagenet')  # Lung mask
        self.aux_classifier = nn.Linear(768, 2)  # Upper-lobe (0/1)

    def forward(self, pixel_values):
        vit_outputs = self.vit(pixel_values)
        cls_token = vit_outputs.last_hidden_state[:, 0]  # CLS token
        class_logits = self.classifier(cls_token)
        aux_logits = self.aux_classifier(cls_token)
        seg_logits = self.segmentation(pixel_values)  # Segmentation
        return class_logits, aux_logits, seg_logits

# Load pre-trained ViT
vit_model = ViTForImageClassification.from_pretrained('google/vit-base-patch16-224', num_labels=len(key_labels))
model = MultiTaskModel(vit_model, len(key_labels))

processor = ViTImageProcessor.from_pretrained('google/vit-base-patch16-224')

# Dataset with segmentation masks (assume dummy masks for demo, in real use lung masks)
class MultiTaskDataset(Dataset):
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
        # Dummy mask: assume upper half for upper-lobe if TB
        mask = np.zeros((224, 224), dtype=np.int64)
        if row['single_label'] == 'Tuberculosis':
            mask[:112, :] = 1  # Upper lobe
        return {
            'pixel_values': encoding['pixel_values'].flatten(),
            'labels': torch.tensor(label, dtype=torch.long),
            'aux_labels': torch.tensor(1 if row['single_label'] == 'Tuberculosis' else 0, dtype=torch.long),
            'masks': torch.tensor(mask, dtype=torch.long)
        }

train_dataset = MultiTaskDataset(train_df, processor, '/data/chest_xray/images/')
val_dataset = MultiTaskDataset(val_df, processor, '/data/chest_xray/images/')
train_loader = DataLoader(train_dataset, batch_size=4, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=4, shuffle=False)

# Losses
class_loss = nn.CrossEntropyLoss()
seg_loss = smp.losses.DiceLoss('multiclass')
aux_loss = nn.CrossEntropyLoss()

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model.to(device)
optimizer = AdamW(model.parameters(), lr=1e-5)

# Training
epochs = 3  # Short
for epoch in range(epochs):
    model.train()
    total_loss = 0
    for batch in train_loader:
        pixel_values = batch['pixel_values'].to(device)
        labels = batch['labels'].to(device)
        aux_labels = batch['aux_labels'].to(device)
        masks = batch['masks'].to(device)
        
        class_logits, aux_logits, seg_logits = model(pixel_values)
        loss_cls = class_loss(class_logits, labels)
        loss_aux = aux_loss(aux_logits, aux_labels)
        loss_seg = seg_loss(seg_logits, masks.unsqueeze(1))
        loss = loss_cls + 0.5 * loss_aux + 0.5 * loss_seg
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    
    print(f"Epoch {epoch+1}, Loss: {total_loss / len(train_loader):.4f}")

# Evaluate reduced FP
model.eval()
preds = []
trues = []
with torch.no_grad():
    for batch in val_loader:
        pixel_values = batch['pixel_values'].to(device)
        labels = batch['labels'].to(device)
        class_logits, _, _ = model(pixel_values)
        pred = class_logits.argmax(dim=1)
        preds.extend(pred.cpu().numpy())
        trues.extend(labels.cpu().numpy())

conf_matrix = confusion_matrix(trues, preds)
print("Confusion Matrix after FP reduction:")
print(conf_matrix)

# Sample segmented image
sample_row = val_df.sample(1).iloc[0]
img_path = os.path.join('/data/chest_xray/images/', sample_row['Image Index'])
image = Image.open(img_path).convert('RGB').resize((224, 224))
image_tensor = processor(image, return_tensors='pt')['pixel_values'].to(device)
_, _, seg_logits = model(image_tensor)
seg_pred = seg_logits.argmax(dim=1).squeeze().cpu().numpy()
seg_image = Image.fromarray((seg_pred * 255).astype(np.uint8))
seg_image.save('/data/sample_segmented.png')
print("Sample segmented image saved to /data/sample_segmented.png")

# Save model
torch.save(model.state_dict(), '/data/multitask_model.pth')
