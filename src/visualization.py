import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from pathlib import Path

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix

from data_preparation import X_train, y_train, X_val, y_val


# Create results directory
RESULT_DIR = Path("results")
RESULT_DIR.mkdir(exist_ok=True)


# Train baseline model
model = LogisticRegression(max_iter=1000, random_state=42)
model.fit(X_train, y_train)


# Generate noisy validation data
rng = np.random.default_rng(42)
noise = rng.normal(0, 0.20, X_val.shape)
X_val_noisy = np.clip(X_val + noise, 0, 1)


# Predictions
clean_predictions = model.predict(X_val)
noisy_predictions = model.predict(X_val_noisy)


# Calculate accuracy
clean_accuracy = accuracy_score(y_val, clean_predictions)
noisy_accuracy = accuracy_score(y_val, noisy_predictions)


# =====================================
# 1. Accuracy Comparison
# =====================================

plt.figure(figsize=(8, 5))

labels = ["Clean Data", "Noisy Data"]
accuracies = [clean_accuracy * 100, noisy_accuracy * 100]

plt.bar(labels, accuracies)

plt.ylabel("Accuracy (%)")
plt.title("Baseline Model: Clean vs Noisy Accuracy")
plt.ylim(0, 100)

for index, value in enumerate(accuracies):
    plt.text(index, value + 1, f"{value:.2f}%", ha="center")

plt.tight_layout()

plt.savefig(RESULT_DIR / "accuracy_comparison.png", dpi=300)
plt.close()


# =====================================
# 2. Clean Confusion Matrix
# =====================================

clean_matrix = confusion_matrix(y_val, clean_predictions)

plt.figure(figsize=(9, 7))

sns.heatmap(
    clean_matrix,
    annot=True,
    fmt="d",
    cmap="Blues"
)

plt.title("Confusion Matrix - Clean Data")
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")

plt.tight_layout()

plt.savefig(RESULT_DIR / "clean_confusion_matrix.png", dpi=300)
plt.close()


# =====================================
# 3. Noisy Confusion Matrix
# =====================================

noisy_matrix = confusion_matrix(y_val, noisy_predictions)

plt.figure(figsize=(9, 7))

sns.heatmap(
    noisy_matrix,
    annot=True,
    fmt="d",
    cmap="Reds"
)

plt.title("Confusion Matrix - Noisy Data")
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")

plt.tight_layout()

plt.savefig(RESULT_DIR / "noisy_confusion_matrix.png", dpi=300)
plt.close()


print("\nVisualization completed!")

print("Saved files:")
print("- accuracy_comparison.png")
print("- clean_confusion_matrix.png")
print("- noisy_confusion_matrix.png")