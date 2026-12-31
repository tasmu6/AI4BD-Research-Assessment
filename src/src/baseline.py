import numpy as np

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix

from dataset import (
    X_train,
    y_train,
    X_val,
    y_val,
    val_ids
)


# ==========================================
# 1. Create Baseline Model
# ==========================================

model = LogisticRegression(
    max_iter=1000,
    random_state=42
)


# ==========================================
# 2. Train Model
# ==========================================

model.fit(X_train, y_train)

print("Baseline Model Training Completed!")


# ==========================================
# 3. Generate Noisy Validation Images
# ==========================================

rng = np.random.default_rng(42)

noise = rng.normal(
    loc=0,
    scale=0.20,
    size=X_val.shape
)

X_val_noisy = np.clip(
    X_val + noise,
    0,
    1
)


# ==========================================
# 4. Predictions
# ==========================================

pred_clean = model.predict(X_val)

pred_noisy = model.predict(X_val_noisy)


# ==========================================
# 5. Accuracy Evaluation
# ==========================================

clean_accuracy = accuracy_score(
    y_val,
    pred_clean
)

noisy_accuracy = accuracy_score(
    y_val,
    pred_noisy
)


print("\n========== BASELINE RESULTS ==========")

print(f"Clean Accuracy: {clean_accuracy:.4f}")

print(f"Noisy Accuracy: {noisy_accuracy:.4f}")


# ==========================================
# 6. Confusion Matrix
# ==========================================

print("\nClean Confusion Matrix:")

print(confusion_matrix(y_val, pred_clean))


print("\nNoisy Confusion Matrix:")

print(confusion_matrix(y_val, pred_noisy))


# ==========================================
# 7. Inspect Three Validation Cases
# ==========================================

error_indices = np.where(
    (pred_clean != y_val) |
    (pred_noisy != y_val)
)[0]


if len(error_indices) >= 3:

    selected_cases = error_indices[:3]

else:

    correct_indices = np.where(
        (pred_clean == y_val) &
        (pred_noisy == y_val)
    )[0]

    selected_cases = np.concatenate([
        error_indices,
        correct_indices[:3 - len(error_indices)]
    ])


print("\n========== VALIDATION CASE ANALYSIS ==========")


for index in selected_cases:

    clean_confidence = model.predict_proba(
        X_val[index].reshape(1, -1)
    ).max()

    noisy_confidence = model.predict_proba(
        X_val_noisy[index].reshape(1, -1)
    ).max()

    print("\nCase ID:", val_ids[index])

    print("Actual Digit:", y_val[index])

    print(
        "Clean Prediction:",
        pred_clean[index]
    )

    print(
        "Clean Confidence:",
        round(clean_confidence, 4)
    )

    print(
        "Noisy Prediction:",
        pred_noisy[index]
    )

    print(
        "Noisy Confidence:",
        round(noisy_confidence, 4)
    )

    print(
        "Clean Result:",
        "CORRECT" if pred_clean[index] == y_val[index]
        else "WRONG"
    )

    print(
        "Noisy Result:",
        "CORRECT" if pred_noisy[index] == y_val[index]
        else "WRONG"
    )