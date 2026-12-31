# Noise Robustness Analysis of Machine Learning Models

## 1. Project Overview

This project investigates the robustness of Machine Learning models against Gaussian noise using the Scikit-learn Digits dataset.

The main objective is to evaluate whether noise-based data augmentation can improve model performance and reliability under different noise conditions.

Two Logistic Regression models are compared:
- Baseline Model
- Noise-Augmented Model

Additional experiments include robustness evaluation, error analysis, and confidence-based prediction.

## 2. Dataset

Dataset: Scikit-learn Digits Dataset

| Property | Value |
|---|---|
| Total Samples | 1797 |
| Image Size | 8 × 8 |
| Features | 64 |
| Classes | 10 |
| Training Samples | 1077 |
| Validation Samples | 360 |
| Testing Samples | 360 |

Pixel values are normalized to the range [0, 1].

## 3. Methodology

### Baseline Model
A Logistic Regression classifier is trained using the original training dataset.

### Improved Model
Gaussian noise augmentation is applied to the original training data.

- Original samples: 1077
- Augmented samples: 1077
- Total training samples: 2154
- Gaussian noise standard deviation: 0.20

### Robustness Experiment
Both models are evaluated under different Gaussian noise levels:

0.00, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30.

### Error Analysis
Misclassified test samples are analyzed to compare the performance of both models.

### Confidence Analysis
A confidence threshold is selected using validation data to identify uncertain predictions for manual review.

Selected threshold: 0.7121.

## 4. Experimental Results

### Clean Test Accuracy

| Model | Accuracy |
|---|---:|
| Baseline | 95.56% |
| Improved | 95.56% |

### Robustness Comparison

| Noise Level | Baseline | Improved |
|---|---:|---:|
| 0.00 | 95.56% | 95.56% |
| 0.05 | 95.28% | 95.00% |
| 0.10 | 95.28% | 95.56% |
| 0.15 | 93.61% | 94.72% |
| 0.20 | 91.67% | 93.06% |
| 0.25 | 88.89% | 88.33% |
| 0.30 | 85.28% | 83.61% |

### Error Analysis

| Metric | Baseline | Improved |
|---|---:|---:|
| Misclassified Samples | 30 | 25 |
| Error Rate | 8.33% | 6.94% |

### Confidence Analysis

On clean test data:

- Overall accuracy: 95.56%
- Coverage: 91.39%
- Selective accuracy: 99.70%
- Confidence threshold: 0.7121

## 5. Key Findings

- Both models achieved the same accuracy on clean test data.
- The improved model performed better at moderate noise levels.
- The baseline model performed better at higher noise levels.
- The improved model produced fewer classification errors.
- Confidence-based filtering achieved high selective accuracy.

These results indicate that noise augmentation can improve robustness under certain conditions, but it does not guarantee better performance at every noise level.

## 6. Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn

## 7. Project Structure

```text
AI4BD-Research-Assessment/
├── src/
│   ├── data_preparation.py
│   ├── baseline.py
│   ├── visualization.py
│   ├── robustness_experiment.py
│   ├── improved_model.py
│   ├── model_comparison.py
│   ├── final_evaluation.py
│   ├── error_analysis.py
│   └── confidence_analysis.py
├── results/
├── requirements.txt
├── .gitignore
└── README.md
```

## 8. Installation and Usage

Clone the repository:

```bash
git clone https://github.com/tasmu6/AI4BD-Research-Assessment.git
cd AI4BD-Research-Assessment
```

Create a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run experiments:

```bash
python src/baseline.py
python src/visualization.py
python src/robustness_experiment.py
python src/improved_model.py
python src/model_comparison.py
python src/final_evaluation.py
python src/error_analysis.py
python src/confidence_analysis.py
```

## 9. Limitations and Future Work

- The experiments use a relatively small handwritten digit dataset.
- Gaussian noise is the primary corruption method.
- Noise augmentation does not improve performance consistently across all noise levels.
- Future work may explore different augmentation strategies, noise distributions, and machine learning architectures.

## 10. Conclusion

This project evaluates the impact of Gaussian noise augmentation on Logistic Regression model robustness.

The results demonstrate that noise augmentation can improve performance under moderate noise conditions and reduce classification errors. However, its effectiveness depends on the noise level.

Confidence-based prediction filtering also demonstrates the potential of selective prediction for improving model reliability.
