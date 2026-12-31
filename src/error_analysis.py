import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.linear_model import LogisticRegression

from data_preparation import (
    X_train,
    y_train,
    X_test,
    y_test
)


# Create results directory
RESULT_DIR = Path("results")
RESULT_DIR.mkdir(exist_ok=True)


# =====================================
# 1. Train Baseline Model
# =====================================

print("\nTraining baseline model...")

baseline_model = LogisticRegression(
    max_iter=1000,
    random_state=42
)

baseline_model.fit(X_train, y_train)


# =====================================
# 2. Train Improved Model
# =====================================

print("Training improved model...")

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

improved_model = LogisticRegression(
    max_iter=1000,
    random_state=42
)

improved_model.fit(
    X_augmented,
    y_augmented
)


# =====================================
# 3. Generate Noisy Test Data
# =====================================

test_rng = np.random.default_rng(12345)

noise_level = 0.20

test_noise = test_rng.normal(
    0,
    1,
    X_test.shape
)

X_test_noisy = np.clip(
    X_test + test_noise * noise_level,
    0,
    1
)


# =====================================
# 4. Make Predictions
# =====================================

baseline_predictions = baseline_model.predict(
    X_test_noisy
)

improved_predictions = improved_model.predict(
    X_test_noisy
)


# =====================================
# 5. Find Misclassified Samples
# =====================================

baseline_errors = np.where(
    baseline_predictions != y_test
)[0]

improved_errors = np.where(
    improved_predictions != y_test
)[0]

print("\n========== ERROR ANALYSIS ==========")

print("Total test samples:", len(y_test))

print("Baseline errors:", len(baseline_errors))

print("Improved model errors:", len(improved_errors))


# =====================================
# 6. Save Error Information
# =====================================

records = []

for index in range(len(y_test)):

    records.append({

        "Sample_Index": index,

        "Actual_Label": y_test[index],

        "Baseline_Prediction":
            baseline_predictions[index],

        "Improved_Prediction":
            improved_predictions[index],

        "Baseline_Correct":
            baseline_predictions[index] == y_test[index],

        "Improved_Correct":
            improved_predictions[index] == y_test[index]

    })


df = pd.DataFrame(records)

df.to_csv(
    RESULT_DIR / "error_analysis.csv",
    index=False
)


# =====================================
# 7. Visualize Misclassified Images
# =====================================

selected_errors = baseline_errors[:12]

if len(selected_errors) > 0:

    fig, axes = plt.subplots(
        3,
        4,
        figsize=(10, 8)
    )

    axes = axes.flatten()

    for i, index in enumerate(selected_errors):

        image = X_test_noisy[index].reshape(8, 8)

        axes[i].imshow(
            image,
            cmap="gray_r"
        )

        axes[i].set_title(
            f"Actual: {y_test[index]}\n"
            f"Baseline: {baseline_predictions[index]}\n"
            f"Improved: {improved_predictions[index]}"
        )

        axes[i].axis("off")

    for i in range(len(selected_errors), 12):
        axes[i].axis("off")

    plt.suptitle(
        "Baseline Model Misclassified Samples"
    )

    plt.tight_layout()

    plt.savefig(
        RESULT_DIR / "error_analysis.png",
        dpi=300
    )

    plt.close()


# =====================================
# 8. Final Summary
# =====================================

print("\n========== ERROR ANALYSIS SUMMARY ==========")

print(
    "Baseline Error Rate:",
    f"{len(baseline_errors) / len(y_test) * 100:.2f}%"
)

print(
    "Improved Error Rate:",
    f"{len(improved_errors) / len(y_test) * 100:.2f}%"
)

print("\nResults saved:")

print("- error_analysis.csv")
print("- error_analysis.png")

print("\nError analysis completed!")
