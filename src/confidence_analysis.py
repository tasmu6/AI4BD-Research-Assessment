import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.linear_model import LogisticRegression

from data_preparation import (
    X_train,
    y_train,
    X_val,
    y_val,
    X_test,
    y_test
)


# Create results directory
RESULT_DIR = Path("results")
RESULT_DIR.mkdir(exist_ok=True)

TARGET_ACCURACY = 0.98
CALIBRATION_NOISE = 0.20

noise_levels = [
    0.00, 0.05, 0.10, 0.15,
    0.20, 0.25, 0.30
]


# =====================================
# 1. Train Improved Model
# =====================================

print("\nTraining improved model...")

rng = np.random.default_rng(42)

training_noise = rng.normal(
    0,
    0.20,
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

model = LogisticRegression(
    max_iter=1000,
    random_state=42
)

model.fit(X_augmented, y_augmented)

print("Model training completed!")


# =====================================
# 2. Select Threshold Using Validation
# =====================================

print("\nSelecting confidence threshold...")

val_rng = np.random.default_rng(12345)

val_noise = val_rng.normal(
    0,
    1,
    X_val.shape
)

X_val_noisy = np.clip(
    X_val + val_noise * CALIBRATION_NOISE,
    0,
    1
)

val_probabilities = model.predict_proba(
    X_val_noisy
)

val_predictions = np.argmax(
    val_probabilities,
    axis=1
)

val_confidence = np.max(
    val_probabilities,
    axis=1
)

threshold = 1.01
best_coverage = 0

for candidate in np.sort(np.unique(val_confidence)):

    accepted = val_confidence >= candidate

    if not np.any(accepted):
        continue

    selective_accuracy = np.mean(
        val_predictions[accepted] == y_val[accepted]
    )

    coverage = np.mean(accepted)

    if (
        selective_accuracy >= TARGET_ACCURACY
        and coverage > best_coverage
    ):

        threshold = candidate
        best_coverage = coverage


print("\n========== THRESHOLD SELECTION ==========")

print("Target accuracy:", TARGET_ACCURACY * 100, "%")
print("Selected threshold:", round(threshold, 4))
print("Validation coverage:", round(best_coverage * 100, 2), "%")


# =====================================
# 3. Generate Shared Test Noise
# =====================================

test_rng = np.random.default_rng(12345)

test_noise = test_rng.normal(
    0,
    1,
    X_test.shape
)


# =====================================
# 4. Evaluate Confidence
# =====================================

records = []

print("\n========== CONFIDENCE EVALUATION ==========")

print(
    f"{'Noise':<10}"
    f"{'Accuracy':<12}"
    f"{'Coverage':<12}"
    f"{'Accepted':<12}"
    f"{'Review':<10}"
    f"{'Selective Acc.':<15}"
)

for level in noise_levels:

    X_noisy = np.clip(
        X_test + test_noise * level,
        0,
        1
    )

    probabilities = model.predict_proba(
        X_noisy
    )

    predictions = np.argmax(
        probabilities,
        axis=1
    )

    confidence = np.max(
        probabilities,
        axis=1
    )

    accepted = confidence >= threshold

    correct = predictions == y_test

    total_accuracy = np.mean(correct)

    coverage = np.mean(accepted)

    accepted_count = np.sum(accepted)

    review_count = len(y_test) - accepted_count

    if accepted_count > 0:

        selective_accuracy = np.mean(
            correct[accepted]
        )

    else:

        selective_accuracy = 0.0

    records.append({

        "Noise_Level": level,

        "Overall_Accuracy": total_accuracy,

        "Coverage": coverage,

        "Accepted_Samples": accepted_count,

        "Review_Samples": review_count,

        "Selective_Accuracy": selective_accuracy

    })

    print(
        f"{level:<10.2f}"
        f"{total_accuracy * 100:<12.2f}"
        f"{coverage * 100:<12.2f}"
        f"{accepted_count:<12}"
        f"{review_count:<10}"
        f"{selective_accuracy * 100:<15.2f}"
    )


# =====================================
# 5. Save Results
# =====================================

df = pd.DataFrame(records)

df.to_csv(
    RESULT_DIR / "confidence_results.csv",
    index=False
)


# =====================================
# 6. Plot Confidence Performance
# =====================================

plt.figure(figsize=(9, 5))

plt.plot(
    df["Noise_Level"],
    df["Coverage"] * 100,
    marker="o",
    linewidth=2,
    label="Coverage"
)

plt.plot(
    df["Noise_Level"],
    df["Selective_Accuracy"] * 100,
    marker="s",
    linewidth=2,
    label="Selective Accuracy"
)

plt.xlabel("Gaussian Noise Level")
plt.ylabel("Percentage (%)")

plt.title("Confidence-Based Prediction Performance")

plt.xticks(noise_levels)

plt.ylim(0, 105)

plt.grid(alpha=0.3)

plt.legend()

plt.tight_layout()

plt.savefig(
    RESULT_DIR / "confidence_performance.png",
    dpi=300
)

plt.close()


# =====================================
# 7. Completion
# =====================================

print("\n========== EXPERIMENT COMPLETED ==========")

print("Selected threshold:", round(threshold, 4))

print("Results saved:")
print("- confidence_results.csv")
print("- confidence_performance.png")

print("\nConfidence analysis completed!")
