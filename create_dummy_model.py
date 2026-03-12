# Create a dummy binary classifier model for demo purposes
import torch
import torch.nn as nn
from torchvision import models

# Create EfficientNet-B0 model with binary output
model = models.efficientnet_b0(pretrained=True)
model.classifier[1] = nn.Linear(1280, 5)

# Save dummy weights
torch.save(model.state_dict(), './data/efficientnet_binary.pth')
print("Dummy model saved to ./data/efficientnet_binary.pth")
