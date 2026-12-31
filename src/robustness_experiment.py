import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

from data_preparation import X_train, y_train, X_val, y_val


# Create results directory
RESULT_DIR = Path("results")
RESULT_DIR.mkdir(exist_ok=True)


# Train the baseline model
print("\nTraining baseline model...")

model = LogisticRegression(
    max_iter=1000,
    random_state=42
)

model.fit(X_train, y_train)

print("Model training completed!")


# Define noise levels
noise_levels = [
    0.00,
    0.05,
    0.10,
    0.15,
    0.20,
    0.25,
    0.30
]


# Generate reproducible noise
validation_rng = np.random.default_rng(12345)

random_noise = validation_rng.normal(
    0,
    1,
    X_val.shape
)


# Store accuracy results
accuracies = []


print("\n========== NOISE ROBUSTNESS RESULTS ==========")

for noise_level in noise_levels:

    noisy_images = np.clip(
        X_val + (random_noise * noise_level),
        0,
        1
    )

    predictions = model.predict(noisy_images)

    accuracy = accuracy_score(
        y_val,
        predictions
    )

    accuracies.append(accuracy)

    print(
        f"Noise Level: {noise_level:.2f} | "
        f"Accuracy: {accuracy * 100:.2f}%"
    )


# Save results
results = np.column_stack([
    noise_levels,
    accuracies
])

np.savetxt(
    RESULT_DIR / "robustness_results.csv",
    results,
    delimiter=",",
    header="Noise_Level,Accuracy",
    comments="",
    fmt="%.4f"
)


# Visualize robustness performance
plt.figure(figsize=(9, 5))

plt.plot(
    noise_levels,
    np.array(accuracies) * 100,
    marker="o",
    linewidth=2
)

plt.xlabel("Gaussian Noise Level (Sigma)")
plt.ylabel("Accuracy (%)")

plt.title("Baseline Model Noise Robustness")

plt.xticks(noise_levels)
plt.ylim(0, 100)

plt.grid(True, alpha=0.3)

plt.tight_layout()

plt.savefig(
    RESULT_DIR / "robustness_curve.png",
    dpi=300
)

plt.close()


print("\nRobustness experiment completed!")
print("Results saved successfully.")
