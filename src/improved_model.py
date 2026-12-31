import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

from data_preparation import (
    X_train,
    y_train,
    X_val,
    y_val
)


# Create results directory
RESULT_DIR = Path("results")
RESULT_DIR.mkdir(exist_ok=True)


# =====================================
# 1. Create Noisy Training Data
# =====================================

rng = np.random.default_rng(42)

noise_level = 0.20

training_noise = rng.normal(
    0,
    noise_level,
    X_train.shape
)

X_train_noisy = np.clip(
    X_train + training_noise,
    0,
    1
)


# =====================================
# 2. Combine Clean and Noisy Data
# =====================================

X_train_augmented = np.concatenate(
    [X_train, X_train_noisy],
    axis=0
)

y_train_augmented = np.concatenate(
    [y_train, y_train],
    axis=0
)

print("Original training samples:", len(X_train))
print("Augmented training samples:", len(X_train_augmented))


# =====================================
# 3. Train Improved Model
# =====================================

model = LogisticRegression(
    max_iter=1000,
    random_state=42
)

model.fit(
    X_train_augmented,
    y_train_augmented
)

print("\nImproved model training completed!")


# =====================================
# 4. Generate Noisy Validation Data
# =====================================

validation_rng = np.random.default_rng(12345)

validation_noise = validation_rng.normal(
    0,
    1,
    X_val.shape
)


# =====================================
# 5. Evaluate Different Noise Levels
# =====================================

noise_levels = [
    0.00,
    0.05,
    0.10,
    0.15,
    0.20,
    0.25,
    0.30
]

accuracies = []

print("\n========== IMPROVED MODEL RESULTS ==========")

for level in noise_levels:

    noisy_validation = np.clip(
        X_val + validation_noise * level,
        0,
        1
    )

    predictions = model.predict(noisy_validation)

    accuracy = accuracy_score(
        y_val,
        predictions
    )

    accuracies.append(accuracy)

    print(
        f"Noise Level: {level:.2f} | "
        f"Accuracy: {accuracy * 100:.2f}%"
    )


# =====================================
# 6. Save Results
# =====================================

results = np.column_stack([
    noise_levels,
    accuracies
])

np.savetxt(
    RESULT_DIR / "improved_model_results.csv",
    results,
    delimiter=",",
    header="Noise_Level,Accuracy",
    comments="",
    fmt="%.4f"
)


# =====================================
# 7. Plot Improved Model Performance
# =====================================

plt.figure(figsize=(9, 5))

plt.plot(
    noise_levels,
    np.array(accuracies) * 100,
    marker="o",
    linewidth=2,
    label="Noise Augmented Model"
)

plt.xlabel("Gaussian Noise Level")
plt.ylabel("Accuracy (%)")

plt.title("Improved Model Noise Robustness")

plt.xticks(noise_levels)
plt.ylim(0, 100)

plt.grid(alpha=0.3)
plt.legend()

plt.tight_layout()

plt.savefig(
    RESULT_DIR / "improved_model_robustness.png",
    dpi=300
)

plt.close()


print("\nImproved model evaluation completed!")
print("Results saved successfully.")
