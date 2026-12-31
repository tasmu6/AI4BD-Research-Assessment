import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path


# Results directory
RESULT_DIR = Path("results")


# Load baseline results
baseline_data = np.loadtxt(
    RESULT_DIR / "robustness_results.csv",
    delimiter=",",
    skiprows=1
)


# Load improved model results
improved_data = np.loadtxt(
    RESULT_DIR / "improved_model_results.csv",
    delimiter=",",
    skiprows=1
)


# Separate noise levels and accuracy
noise_levels = baseline_data[:, 0]

baseline_accuracy = baseline_data[:, 1] * 100

improved_accuracy = improved_data[:, 1] * 100


# =====================================
# 1. Display Comparison
# =====================================

print("\n========== MODEL COMPARISON ==========")

print(
    f"{'Noise':<12}"
    f"{'Baseline':<15}"
    f"{'Improved':<15}"
    f"{'Difference':<15}"
)

for i in range(len(noise_levels)):

    difference = improved_accuracy[i] - baseline_accuracy[i]

    print(
        f"{noise_levels[i]:<12.2f}"
        f"{baseline_accuracy[i]:<15.2f}"
        f"{improved_accuracy[i]:<15.2f}"
        f"{difference:+.2f}"
    )


# =====================================
# 2. Create Comparison Graph
# =====================================

plt.figure(figsize=(10, 6))

plt.plot(
    noise_levels,
    baseline_accuracy,
    marker="o",
    linewidth=2,
    label="Baseline Model"
)

plt.plot(
    noise_levels,
    improved_accuracy,
    marker="s",
    linewidth=2,
    label="Noise Augmented Model"
)

plt.xlabel("Gaussian Noise Level (Sigma)")

plt.ylabel("Accuracy (%)")

plt.title("Baseline vs Noise Augmented Model")

plt.xticks(noise_levels)

plt.ylim(75, 100)

plt.grid(alpha=0.3)

plt.legend()

plt.tight_layout()


# Save graph
plt.savefig(
    RESULT_DIR / "model_comparison.png",
    dpi=300
)

plt.close()


print("\nComparison graph saved successfully!")
