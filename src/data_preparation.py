
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

# =====================================
# 1. Load Dataset
# =====================================

digits = load_digits()

images = digits.images
labels = digits.target

# Preserve original row index
case_ids = np.arange(len(labels))

# =====================================
# 2. Normalize Images
# =====================================

normalized_images = images / 16.0

# Flatten 8x8 images into 64 features
X = normalized_images.reshape(len(images), 64)

# =====================================
# 3. Stratified Data Splitting
# =====================================

# First: Separate 20% test data
train_val_ids, test_ids = train_test_split(
    case_ids,
    test_size=0.20,
    random_state=42,
    stratify=labels
)

# Second: Separate 25% validation from remaining 80%
train_ids, val_ids = train_test_split(
    train_val_ids,
    test_size=0.25,
    random_state=42,
    stratify=labels[train_val_ids]
)

# Sort original case IDs
train_ids = np.sort(train_ids)
val_ids = np.sort(val_ids)
test_ids = np.sort(test_ids)

# Create datasets
X_train, y_train = X[train_ids], labels[train_ids]
X_val, y_val = X[val_ids], labels[val_ids]
X_test, y_test = X[test_ids], labels[test_ids]

# =====================================
# 4. Display Results
# =====================================

print("========== DATASET INFORMATION ==========")

print("Total samples:", len(images))
print("Image shape:", images.shape)
print("Feature shape:", X.shape)
print("Labels shape:", labels.shape)

print("\nOriginal pixel range:", images.min(), "to", images.max())
print("Normalized pixel range:",
      normalized_images.min(), "to", normalized_images.max())

print("\n========== DATA SPLIT ==========")

print("Training samples:", len(train_ids))
print("Validation samples:", len(val_ids))
print("Testing samples:", len(test_ids))

print("\nTraining shape:", X_train.shape)
print("Validation shape:", X_val.shape)
print("Testing shape:", X_test.shape)

print("\nFirst 10 Training IDs:", train_ids[:10])
print("First 10 Validation IDs:", val_ids[:10])
print("First 10 Testing IDs:", test_ids[:10])
