import numpy as np
import pandas as pd

from pathlib import Path

import matplotlib.pyplot as plt

from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

from data_preparation import (
    X_train,
    y_train,
    X_test,
    y_test
)


# =====================================
# 1. Setup
# =====================================

RESULT_DIR = Path("results")
RESULT_DIR.mkdir(exist_ok=True)

noise_levels = [
    0.00,
    0.05,
    0.10,
    0.15,
    0.20,
    0.25,
    0.30
]

print("\n========== FINAL TEST EVALUATION ==========")

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))


# =====================================
# 2. Train Baseline Model
# =====================================

print("\nTraining Baseline Model...")

baseline_model = LogisticRegression(
    max_iter=1000,
    random_state=42
)

baseline_model.fit(X_train, y_train)

print("Baseline training completed!")


# =====================================
# 3. Train Improved Model
# =====================================

print("\nTraining Improved Model...")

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

X_train_augmented = np.concatenate(
    [X_train, X_train_noisy],
    axis=0
)

y_train_augmented = np.concatenate(
    [y_train, y_train],
    axis=0
)

improved_model = LogisticRegression(
    max_iter=1000,
    random_state=42
)

improved_model.fit(
    X_train_augmented,
    y_train_augmented
)

print("Improved training completed!")


# =====================================
# 4. Generate Shared Test Noise
# =====================================

test_rng = np.random.default_rng(12345)

test_noise = test_rng.normal(
    0,
    1,
    X_test.shape
)


# =====================================
# 5. Evaluate Both Models
# =====================================

baseline_results = []
improved_results = []

print("\n========== TEST ACCURACY COMPARISON ==========")

print(
    f"{'Noise':<12}"
    f"{'Baseline':<15}"
    f"{'Improved':<15}"
)

for level in noise_levels:

    X_test_noisy = np.clip(
        X_test + test_noise * level,
        0,
        1
    )

    # Baseline prediction
    baseline_pred = baseline_model.predict(
        X_test_noisy
    )

    baseline_acc = accuracy_score(
        y_test,
        baseline_pred
    )

    # Improved prediction
    improved_pred = improved_model.predict(
        X_test_noisy
    )

    improved_acc = accuracy_score(
        y_test,
        improved_pred
    )

    baseline_results.append(baseline_acc)
    improved_results.append(improved_acc)

    print(
        f"{level:<12.2f}"
        f"{baseline_acc * 100:<15.2f}"
        f"{improved_acc * 100:<15.2f}"
    )


# =====================================
# 6. Save Accuracy Results
# =====================================

comparison = pd.DataFrame({
    "Noise_Level": noise_levels,
    "Baseline_Accuracy": baseline_results,
    "Improved_Accuracy": improved_results
})

comparison.to_csv(
    RESULT_DIR / "final_test_results.csv",
    index=False
)


# =====================================
# 7. Clean Test Classification Reports
# =====================================

baseline_clean_pred = baseline_model.predict(X_test)

improved_clean_pred = improved_model.predict(X_test)

baseline_report = classification_report(
    y_test,
    baseline_clean_pred,
    zero_division=0
)

improved_report = classification_report(
    y_test,
    improved_clean_pred,
    zero_division=0
)

print("\n========== BASELINE CLASSIFICATION REPORT ==========")

print(baseline_report)

print("\n========== IMPROVED CLASSIFICATION REPORT ==========")

print(improved_report)


# Save reports
with open(
    RESULT_DIR / "final_classification_reports.txt",
    "w"
) as file:

    file.write("BASELINE MODEL\n\n")
    file.write(baseline_report)

    file.write("\n\nIMPROVED MODEL\n\n")
    file.write(improved_report)


# =====================================
# 8. Save Confusion Matrices
# =====================================

baseline_cm = confusion_matrix(
    y_test,
    baseline_clean_pred
)

improved_cm = confusion_matrix(
    y_test,
    improved_clean_pred
)

np.savetxt(
    RESULT_DIR / "final_baseline_confusion_matrix.csv",
    baseline_cm,
    delimiter=",",
    fmt="%d"
)

np.savetxt(
    RESULT_DIR / "final_improved_confusion_matrix.csv",
    improved_cm,
    delimiter=",",
    fmt="%d"
)


# =====================================
# 9. Plot Comparison
# =====================================

plt.figure(figsize=(10, 6))

plt.plot(
    noise_levels,
    np.array(baseline_results) * 100,
    marker="o",
    linewidth=2,
    label="Baseline Model"
)

plt.plot(
    noise_levels,
    np.array(improved_results) * 100,
    marker="s",
    linewidth=2,
    label="Noise Augmented Model"
)

plt.xlabel("Gaussian Noise Level (Sigma)")
plt.ylabel("Test Accuracy (%)")

plt.title("Final Test Performance Comparison")

plt.xticks(noise_levels)

plt.ylim(75, 100)

plt.grid(alpha=0.3)

plt.legend()

plt.tight_layout()

plt.savefig(
    RESULT_DIR / "final_test_comparison.png",
    dpi=300
)

plt.close()


# =====================================
# 10. Completion
# =====================================

print("\n========== FINAL EVALUATION COMPLETED ==========")

print("Results saved in:", RESULT_DIR)

print("- final_test_results.csv")
print("- final_classification_reports.txt")
print("- final_baseline_confusion_matrix.csv")
print("- final_improved_confusion_matrix.csv")
print("- final_test_comparison.png")
