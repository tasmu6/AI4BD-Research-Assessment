import numpy as np
from pathlib import Path

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

from data_preparation import (
    X_train,
    y_train,
    X_val,
    y_val,
    val_ids
)


# Project result directory
RESULT_DIR = Path("results")
RESULT_DIR.mkdir(exist_ok=True)


# =====================================
# 1. Initialize Baseline Model
# =====================================

model = LogisticRegression(
    max_iter=1000,
    random_state=42
)


# =====================================
# 2. Train Model
# =====================================

print("\nTraining Logistic Regression Model...")

model.fit(X_train, y_train)

print("Training completed successfully!")


# =====================================
# 3. Generate Noisy Validation Data
# =====================================

rng = np.random.default_rng(42)

noise = rng.normal(
    0,
    0.20,
    X_val.shape
)

X_val_noisy = np.clip(
    X_val + noise,
    0,
    1
)


# =====================================
# 4. Make Predictions
# =====================================

clean_predictions = model.predict(X_val)

noisy_predictions = model.predict(X_val_noisy)


# =====================================
# 5. Evaluate Model
# =====================================

clean_accuracy = accuracy_score(
    y_val,
    clean_predictions
)

noisy_accuracy = accuracy_score(
    y_val,
    noisy_predictions
)


print("\n========== BASELINE RESULTS ==========")

print(f"Clean Accuracy: {clean_accuracy:.4f}")
print(f"Noisy Accuracy: {noisy_accuracy:.4f}")


print("\n--- Clean Data Classification Report ---")

clean_report = classification_report(
    y_val,
    clean_predictions,
    zero_division=0
)

print(clean_report)


print("\n--- Noisy Data Classification Report ---")

noisy_report = classification_report(
    y_val,
    noisy_predictions,
    zero_division=0
)

print(noisy_report)


# =====================================
# 6. Confusion Matrix
# =====================================

clean_matrix = confusion_matrix(
    y_val,
    clean_predictions
)

noisy_matrix = confusion_matrix(
    y_val,
    noisy_predictions
)

print("\nClean Confusion Matrix:")
print(clean_matrix)

print("\nNoisy Confusion Matrix:")
print(noisy_matrix)


# =====================================
# 7. Save Evaluation Results
# =====================================

np.savetxt(
    RESULT_DIR / "clean_confusion_matrix.csv",
    clean_matrix,
    delimiter=",",
    fmt="%d"
)

np.savetxt(
    RESULT_DIR / "noisy_confusion_matrix.csv",
    noisy_matrix,
    delimiter=",",
    fmt="%d"
)

with open(RESULT_DIR / "baseline_results.txt", "w") as file:

    file.write("BASELINE MODEL RESULTS\n\n")

    file.write(f"Clean Accuracy: {clean_accuracy:.4f}\n")
    file.write(f"Noisy Accuracy: {noisy_accuracy:.4f}\n")

    file.write("\nCLEAN DATA REPORT\n")
    file.write(clean_report)

    file.write("\nNOISY DATA REPORT\n")
    file.write(noisy_report)


# =====================================
# 8. Inspect Validation Cases
# =====================================

error_indices = np.where(
    (clean_predictions != y_val) |
    (noisy_predictions != y_val)
)[0]

selected_cases = error_indices[:3]

if len(selected_cases) < 3:

    correct_indices = np.where(
        (clean_predictions == y_val) &
        (noisy_predictions == y_val)
    )[0]

    selected_cases = np.concatenate([
        selected_cases,
        correct_indices[:3 - len(selected_cases)]
    ])


print("\n========== VALIDATION CASE ANALYSIS ==========")

for index in selected_cases:

    clean_confidence = model.predict_proba(
        X_val[index].reshape(1, -1)
    ).max()

    noisy_confidence = model.predict_proba(
        X_val_noisy[index].reshape(1, -1)
    ).max()

    print(f"\nCase ID: {val_ids[index]}")

    print(f"Actual Digit: {y_val[index]}")

    print(f"Clean Prediction: {clean_predictions[index]}")

    print(f"Clean Confidence: {clean_confidence:.4f}")

    print(f"Noisy Prediction: {noisy_predictions[index]}")

    print(f"Noisy Confidence: {noisy_confidence:.4f}")


print("\nBaseline evaluation completed!")
print("Results saved in:", RESULT_DIR)
