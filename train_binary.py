# Train binary classifier for chest X-ray vs non-medical
import torch
import torch.nn as nn
from torchvision import models, transforms, datasets
from torch.utils.data import DataLoader, Dataset
from PIL import Image
import os
import urllib.request
from io import BytesIO

# Data collection
def download_data():
    """Download sample images if folders are empty."""
    os.makedirs('./data/chest_xray', exist_ok=True)
    os.makedirs('./data/non_medical', exist_ok=True)

    # Sample chest X-ray URLs (public samples from NIH ChestX-ray14)
    chest_urls = [
        "https://nihcc.box.com/shared/static/vfk49mr15by5bd8p2n96p5d5qmjl6165.png",  # Sample
        "https://nihcc.box.com/shared/static/2h3b5n7r5w4d2y3p4r5t6y7u8i9o0p1.png",  # Placeholder, replace with real
        # Add more real URLs
    ]

    # Non-medical (posters/landscapes)
    non_urls = [
        "https://upload.wikimedia.org/wikipedia/commons/thumb/4/4f/Poster_for_The_Matrix.jpg/320px-Poster_for_The_Matrix.jpg",
        "https://upload.wikimedia.org/wikipedia/commons/thumb/0/0e/College_poster.jpg/320px-College_poster.jpg",
        # Add more
    ]

    for i, url in enumerate(chest_urls):
        try:
            with urllib.request.urlopen(url, timeout=10) as response:
                img_data = response.read()
            img = Image.open(BytesIO(img_data)).convert('RGB')
            img.save(f'./data/chest_xray/sample_{i}.png')
        except:
            pass  # Skip if fails

    for i, url in enumerate(non_urls):
        try:
            with urllib.request.urlopen(url, timeout=10) as response:
                img_data = response.read()
            img = Image.open(BytesIO(img_data)).convert('RGB')
            img.save(f'./data/non_medical/sample_{i}.png')
        except:
            pass

# Dataset: Assume you have folders: /data/chest_xray/ and /data/non_medical/
class BinaryDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.transform = transform
        self.images = []
        self.labels = []
        # Chest X-ray images (label 1)
        chest_dir = os.path.join(root_dir, 'chest_xray')
        for fname in os.listdir(chest_dir):
            if fname.lower().endswith(('.png', '.jpg', '.jpeg')):
                self.images.append(os.path.join(chest_dir, fname))
                self.labels.append(1)
        # Non-medical images (label 0)
        non_med_dir = os.path.join(root_dir, 'non_medical')
        for fname in os.listdir(non_med_dir):
            if fname.lower().endswith(('.png', '.jpg', '.jpeg')):
                self.images.append(os.path.join(non_med_dir, fname))
                self.labels.append(0)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img = Image.open(self.images[idx]).convert('RGB')
        label = self.labels[idx]
        if self.transform:
            img = self.transform(img)
        return img, torch.tensor(label, dtype=torch.long)

def train_binary_classifier():
    """Train EfficientNet-B0 for binary classification."""
    download_data()  # Download if needed

    # Model
    model = models.efficientnet_b0(weights='IMAGENET1K_V1')
    model.classifier[1] = nn.Linear(1280, 2)  # Binary output

    # Transforms
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # Dataset
    dataset = BinaryDataset('./data', transform=transform)
    if len(dataset) == 0:
        print("No data found. Please add images to ./data/chest_xray/ and ./data/non_medical/")
        return

    dataloader = DataLoader(dataset, batch_size=4, shuffle=True)  # Small batch

    # Training
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    criterion = nn.CrossEntropyLoss()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)

    for epoch in range(5):
        model.train()
        total_loss = 0
        for images, labels in dataloader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f"Epoch {epoch+1}, Loss: {total_loss / len(dataloader):.4f}")

    # Save model
    torch.save(model.state_dict(), './data/efficientnet_binary.pth')
    print("Binary classifier trained and saved.")

if __name__ == "__main__":
    train_binary_classifier()
