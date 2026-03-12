# multimodal.py - Multimodal Fusion: Add text input, fuse ViT + text embeds

import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import ViTModel, ViTImageProcessor, AutoTokenizer, AutoModel
from torch.optim import AdamW
import numpy as np

# Multimodal model: ViT + ClinicalBERT fusion
class MultimodalModel(nn.Module):
    def __init__(self, vit_model, bert_model, num_classes):
        super(MultimodalModel, self).__init__()
        self.vit = vit_model
        self.bert = bert_model
        self.fusion = nn.Linear(768 + 768, 512)  # Concat ViT CLS + BERT CLS
        self.classifier = nn.Linear(512, num_classes)

    def forward(self, pixel_values, input_ids, attention_mask):
        vit_out = self.vit(pixel_values).last_hidden_state[:, 0]  # CLS
        bert_out = self.bert(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state[:, 0]
        fused = torch.cat([vit_out, bert_out], dim=1)
        fused = self.fusion(fused)
        logits = self.classifier(fused)
        return logits

# Load models
vit_model = ViTModel.from_pretrained('google/vit-base-patch16-224')
bert_model = AutoModel.from_pretrained('emilyalsentzer/Bio_ClinicalBERT')
processor = ViTImageProcessor.from_pretrained('google/vit-base-patch16-224')
tokenizer = AutoTokenizer.from_pretrained('emilyalsentzer/Bio_ClinicalBERT')

key_labels = ['No Finding', 'Pneumonia', 'Tuberculosis', 'Lung Cancer', 'Edema', 'Consolidation', 'Pleural Effusion']
model = MultimodalModel(vit_model, bert_model, len(key_labels))

# Dataset with text (assume add dummy text for demo)
class MultimodalDataset(Dataset):
    def __init__(self, df, processor, tokenizer, images_dir):
        self.df = df
        self.processor = processor
        self.tokenizer = tokenizer
        self.images_dir = images_dir

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = os.path.join(self.images_dir, row['Image Index'])
        image = Image.open(img_path).convert('RGB')
        label = label_to_id[row['single_label']]
        img_encoding = self.processor(image, return_tensors='pt')
        # Dummy text: age and symptoms
        text = f"Patient age 50, symptoms: cough, fever."  # Dummy
        text_encoding = self.tokenizer(text, truncation=True, padding='max_length', max_length=128, return_tensors='pt')
        return {
            'pixel_values': img_encoding['pixel_values'].flatten(),
            'input_ids': text_encoding['input_ids'].flatten(),
            'attention_mask': text_encoding['attention_mask'].flatten(),
            'labels': torch.tensor(label, dtype=torch.long)
        }

train_df = pd.read_csv('/data/train_cleaned.csv')
val_df = pd.read_csv('/data/val_cleaned.csv')
label_to_id = {l: i for i, l in enumerate(key_labels)}

train_dataset = MultimodalDataset(train_df, processor, tokenizer, '/data/chest_xray/images/')
val_dataset = MultimodalDataset(val_df, processor, tokenizer, '/data/chest_xray/images/')
train_loader = DataLoader(train_dataset, batch_size=4, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=4, shuffle=False)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model.to(device)
optimizer = AdamW(model.parameters(), lr=1e-5)
criterion = nn.CrossEntropyLoss()

# Training
epochs = 2
for epoch in range(epochs):
    model.train()
    total_loss = 0
    for batch in train_loader:
        pixel_values = batch['pixel_values'].to(device)
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['labels'].to(device)
        
        logits = model(pixel_values, input_ids, attention_mask)
        loss = criterion(logits, labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    
    print(f"Epoch {epoch+1}, Loss: {total_loss / len(train_loader):.4f}")

# Evaluate
model.eval()
preds = []
trues = []
with torch.no_grad():
    for batch in val_loader:
        pixel_values = batch['pixel_values'].to(device)
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['labels'].to(device)
        
        logits = model(pixel_values, input_ids, attention_mask)
        pred = logits.argmax(dim=1)
        preds.extend(pred.cpu().numpy())
        trues.extend(labels.cpu().numpy())

from sklearn.metrics import accuracy_score
acc = accuracy_score(trues, preds)
print(f"Multimodal Accuracy: {acc:.4f}")

# Save model
torch.save(model.state_dict(), '/data/multimodal_model.pth')
