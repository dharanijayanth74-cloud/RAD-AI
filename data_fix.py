# data_fix.py - Fix Data Problems: Load dataset, deduplicate/standardize labels, stratified split, balance, augment

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
import albumentations as A
from PIL import Image
import os
import random

# Paths
DATA_DIR = '/data/chest_xray/'
CSV_PATH = os.path.join(DATA_DIR, 'NIH_CXR14_Data_Entry_2017.csv')
IMAGES_DIR = os.path.join(DATA_DIR, 'images/')

# Load CSV
df = pd.read_csv(CSV_PATH)

# Clean labels
df['labels'] = df['Finding Labels'].str.split('|')
synonyms = {'Pulmonary TB': 'Tuberculosis', 'TB': 'Tuberculosis'}
df['labels'] = df['labels'].apply(lambda x: [synonyms.get(l, l) for l in x if l != ''])
df['labels'] = df['labels'].apply(lambda x: list(set(x)))  # deduplicate

# Focus on key labels
key_labels = ['No Finding', 'Pneumonia', 'Tuberculosis', 'Lung Cancer', 'Edema', 'Consolidation', 'Pleural Effusion']
df = df[df['labels'].apply(lambda x: any(l in key_labels for l in x) or x == ['No Finding'])]

# Drop duplicates
df = df.drop_duplicates(subset=['Image Index'])

# For multi-label to single-label for simplicity (take first abnormality or No Finding)
def to_single_label(labels):
    if 'No Finding' in labels:
        return 'No Finding'
    for l in key_labels[1:]:  # skip No Finding
        if l in labels:
            return l
    return 'No Finding'  # default

df['single_label'] = df['labels'].apply(to_single_label)

# Stratified split
train_df, val_df = train_test_split(df, test_size=0.2, stratify=df['single_label'], random_state=42)

print("Cleaned Dataset Stats:")
print(f"Total samples: {len(df)}")
print(f"Train size: {len(train_df)}")
print(f"Val size: {len(val_df)}")

label_counts = df['single_label'].value_counts()
print("\nLabel Distribution:")
print(label_counts)

# Balance train set: oversample minority classes
# For images, duplicate minority samples
max_count = label_counts.max()
balanced_train = []
for label in key_labels:
    subset = train_df[train_df['single_label'] == label]
    if len(subset) < max_count:
        # Oversample by duplicating
        oversample_count = max_count - len(subset)
        oversampled = subset.sample(n=oversample_count, replace=True, random_state=42)
        subset = pd.concat([subset, oversampled])
    balanced_train.append(subset)

train_df_balanced = pd.concat(balanced_train).reset_index(drop=True)

print("\nBalanced Train Label Distribution:")
print(train_df_balanced['single_label'].value_counts())

# Augmentations
augment = A.Compose([
    A.Rotate(limit=5, p=0.5),
    A.RandomBrightnessContrast(brightness_limit=0.1, contrast_limit=0.1, p=0.5),
    A.GaussNoise(var_limit=(10, 50), p=0.5),
])

# Save sample augmented image
sample_row = train_df_balanced.sample(1).iloc[0]
img_path = os.path.join(IMAGES_DIR, sample_row['Image Index'])
if os.path.exists(img_path):
    image = Image.open(img_path).convert('RGB')
    image_np = np.array(image)
    augmented = augment(image=image_np)
    aug_image = Image.fromarray(augmented['image'])
    aug_image.save('/data/sample_augmented.png')
    print("Sample augmented image saved to /data/sample_augmented.png")

# Save cleaned data
train_df_balanced.to_csv('/data/train_cleaned.csv', index=False)
val_df.to_csv('/data/val_cleaned.csv', index=False)
