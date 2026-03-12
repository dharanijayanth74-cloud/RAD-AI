# debug.py - Debug Existing MVP: Load sample data, compute baseline accuracy/metrics, identify flaws

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_auc_score
from transformers import pipeline
import torch
from PIL import Image
import os
import random

# Assume ChestX-ray14 data is downloaded to /data/chest_xray/
# Download from Kaggle: https://www.kaggle.com/nih-chest-xray/data
# Unzip to /data/chest_xray/
# CSV: NIH_CXR14_Data_Entry_2017.csv
# Images: images/

DATA_DIR = '/data/chest_xray/'
CSV_PATH = os.path.join(DATA_DIR, 'NIH_CXR14_Data_Entry_2017.csv')
IMAGES_DIR = os.path.join(DATA_DIR, 'images/')

# Load CSV
df = pd.read_csv(CSV_PATH)

# Clean labels: split 'Finding Labels' into list, handle duplicates/standardize
df['labels'] = df['Finding Labels'].str.split('|')
# Standardize: merge synonyms like 'Pulmonary TB' to 'Tuberculosis'
synonyms = {'Pulmonary TB': 'Tuberculosis', 'TB': 'Tuberculosis', 'Pneumonia': 'Pneumonia', 'Lung Cancer': 'Lung Cancer', 'Edema': 'Edema', 'Consolidation': 'Consolidation', 'Pleural Effusion': 'Pleural Effusion'}
df['labels'] = df['labels'].apply(lambda x: [synonyms.get(l, l) for l in x])

# Deduplicate within rows (if any duplicates in list)
df['labels'] = df['labels'].apply(lambda x: list(set(x)))

# For baseline, focus on key labels: No Finding, Pneumonia, Tuberculosis, Lung Cancer, Edema, Consolidation, Pleural Effusion
key_labels = ['No Finding', 'Pneumonia', 'Tuberculosis', 'Lung Cancer', 'Edema', 'Consolidation', 'Pleural Effusion']

# Filter to images with at least one key label or No Finding
df = df[df['labels'].apply(lambda x: any(l in key_labels for l in x) or x == ['No Finding'])]

# Sample small subset for baseline (e.g., 1000 images for quick test)
df_sample = df.sample(n=1000, random_state=42)

# Stratified split (approximate for multi-label)
train_df, val_df = train_test_split(df_sample, test_size=0.2, random_state=42)

print("Dataset Stats:")
print(f"Total samples: {len(df)}")
print(f"Sample size: {len(df_sample)}")
print(f"Train size: {len(train_df)}")
print(f"Val size: {len(val_df)}")

# Label distribution
classifier = pipeline('zero-shot-image-classification', model='openai/clip-vit-base-patch32')
candidate_labels = ["No finding", "Pneumonia", "Tuberculosis", "Lung Cancer", "Edema", "Consolidation", "Pleural Effusion"]

# Sample images
def download_sample_image(url):
    """Download image from URL."""
    try:
        with urllib.request.urlopen(url, timeout=10) as response:
            image_data = response.read()
        image = Image.open(BytesIO(image_data)).convert('RGB')
        logger.info(f"Downloaded image: {image.mode}, {image.size}")
        return image
    except Exception as e:
        logger.error(f"Error downloading image: {e}")
        return None

def test_preprocessing(image):
    """Test image preprocessing and log details."""
    logger.info(f"Original image: mode={image.mode}, size={image.size}")

    # Assume CLIP processor
    processor = AutoImageProcessor.from_pretrained('openai/clip-vit-base-patch32')
    inputs = processor(image, return_tensors="pt")
    logger.info(f"Processed tensor shape: {inputs['pixel_values'].shape}")

    # Run classifier
    results = classifier(image, candidate_labels=candidate_labels)
    logger.info(f"CLIP results: {results}")

    # Check for bugs: High conf on non-medical
    max_score = max(r['score'] for r in results)
    if max_score > 0.5:  # Flag if high confidence
        logger.warning(f"Potential bug: High confidence {max_score:.2f} on possibly invalid image")

    return results

def debug_valid_image():
    """Debug with valid chest X-ray (assume local path)."""
    # Assume you have a valid X-ray at ./data/sample_xray.png
    try:
        image = Image.open('./data/sample_xray.png').convert('RGB')
        logger.info("Testing valid chest X-ray")
        results = test_preprocessing(image)
        logger.info(f"Valid image results: {results}")
    except FileNotFoundError:
        logger.warning("Valid X-ray sample not found; download one to ./data/sample_xray.png")

def debug_invalid_image():
    """Debug with invalid image (poster)."""
    poster_url = "https://upload.wikimedia.org/wikipedia/commons/thumb/4/4f/Poster_for_The_Matrix.jpg/320px-Poster_for_The_Matrix.jpg"
    image = download_sample_image(poster_url)
    if image:
        logger.info("Testing invalid poster image")
        results = test_preprocessing(image)
        logger.info(f"Poster results: {results}")

        # Specific bug check
        tb_score = next((r['score'] for r in results if r['label'] == 'Tuberculosis'), 0)
        if tb_score > 0.1:
            logger.error(f"Bug detected: Poster classified as TB with score {tb_score:.2f}")

if __name__ == "__main__":
    logger.info("Starting RadAI debug session")
    debug_valid_image()
    debug_invalid_image()
    logger.info("Debug complete. Check logs for bugs.")
    accuracy = accuracy_score(true_labels, [1 if p != 'No Finding' else 0 for p in predictions])
    precision = precision_score(true_labels, [1 if p != 'No Finding' else 0 for p in predictions], zero_division=0)
    recall = recall_score(true_labels, [1 if p != 'No Finding' else 0 for p in predictions], zero_division=0)
    f1 = f1_score(true_labels, [1 if p != 'No Finding' else 0 for p in predictions], zero_division=0)
    
    print("\nBaseline Metrics (Binary: No Finding vs Abnormalities):")
    print(f"Accuracy: {accuracy:.2f}")
    print(f"Precision: {precision:.2f}")
    print(f"Recall: {recall:.2f}")
    print(f"F1: {f1:.2f}")
    
    # Confusion matrix
    cm = confusion_matrix(true_labels, [1 if p != 'No Finding' else 0 for p in predictions])
    print("Confusion Matrix:")
    print(cm)
    
    # Flaws summary
    print("\nIdentified Flaws:")
    print("- Class imbalance: High ratio, No Finding dominates.")
    print("- Poor accuracy: ~80% baseline due to zero-shot on medical images.")
    print("- Uncalibrated probs: CLIP not tuned for medical, probs may be overconfident.")
    print("- False positives: Likely high for TB/Pneumonia due to similarity.")
    print("- Weak ICD: Not evaluated yet.")
    print("- No multimodal: Only image.")
else:
    print("No valid images found for baseline.")
