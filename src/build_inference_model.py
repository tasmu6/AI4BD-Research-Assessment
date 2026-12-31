import numpy as np
import joblib

from pathlib import Path
from sklearn.linear_model import LogisticRegression

from data_preparation import (
    X_train,
    y_train,
    X_val,
    y_val
)


# =====================================
# 1. Configuration
# =====================================

MODEL_DIR = Path("models")
MODEL_DIR.mkdir(exist_ok=True)

MODEL_PATH = MODEL_DIR / "inference_model.joblib"

NOISE_LEVEL = 0.20
TARGET_ACCURACY = 0.98


# =====================================
# 2. Prepare Augmented Training Data
# =====================================

rng = np.random.default_rng(42)

training_noise = rng.normal(
    0,
    NOISE_LEVEL,
    X_train.shape
)

X_train_noisy = np.clip(
    X_train + training_noise,
    0,
    1
)

X_augmented = np.concatenate(
    [X_train, X_train_noisy],
    axis=0
)

y_augmented = np.concatenate(
    [y_train, y_train],
    axis=0
)


# =====================================
# 3. Train Improved Model
# =====================================

print("Training inference model...")

model = LogisticRegression(
    max_iter=1000,
    random_state=42
)

model.fit(
    X_augmented,
    y_augmented
)

print("Training completed!")


# =====================================
# 4. Select Threshold Using Validation
# =====================================

val_rng = np.random.default_rng(42)

validation_noise = val_rng.normal(
    0,
    1,
    X_val.shape
)

X_val_noisy = np.clip(
    X_val + validation_noise * NOISE_LEVEL,
    0,
    1
)

probabilities = model.predict_proba(
    X_val_noisy
)

predictions = np.argmax(
    probabilities,
    axis=1
)

confidence = np.max(
    probabilities,
    axis=1
)

threshold = 1.01
best_coverage = 0

for candidate in np.sort(np.unique(confidence)):

    accepted = confidence >= candidate

    if not np.any(accepted):
        continue

    accuracy = np.mean(
        predictions[accepted] == y_val[accepted]
    )

    coverage = np.mean(accepted)

    if (
        accuracy >= TARGET_ACCURACY
        and coverage > best_coverage
    ):

        threshold = candidate
        best_coverage = coverage


# =====================================
# 5. Save Model and Threshold
# =====================================

artifact = {
    "model": model,
    "threshold": threshold
}

joblib.dump(
    artifact,
    MODEL_PATH
)


# =====================================
# 6. Display Results
# =====================================

accepted = confidence >= threshold

review_count = np.sum(~accepted)

accepted_errors = np.sum(
    (predictions != y_val) & accepted
)

print("\n========== INFERENCE MODEL ==========")

print("Selected threshold:", round(threshold, 4))

print("Validation coverage:",
      round(best_coverage * 100, 2), "%")

print("Accepted samples:", np.sum(accepted))

print("Review samples:", review_count)

print("Incorrect accepted predictions:", accepted_errors)

print("\nModel saved successfully!")
print("Location:", MODEL_PATH)
