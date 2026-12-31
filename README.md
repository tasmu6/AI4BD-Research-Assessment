# Noise Robustness Analysis of Machine Learning Models

## Project Overview
This project investigates the robustness of machine learning models against Gaussian noise using the Scikit-learn Digits dataset.

Two Logistic Regression models are evaluated:
- Baseline Model
- Noise Augmented Model

## Dataset
- Dataset: Scikit-learn Digits
- Total Samples: 1797
- Image Size: 8 × 8
- Number of Classes: 10
- Training Samples: 1077
- Validation Samples: 360
- Testing Samples: 360

## Methodology
1. Dataset loading and preprocessing.
2. Training a baseline Logistic Regression model.
3. Applying Gaussian noise augmentation to training data.
4. Comparing model performance under different noise levels.
5. Performing error analysis.
6. Evaluating prediction confidence using a confidence threshold.

## Experimental Results

The baseline model achieved approximately 95.56% accuracy on clean test data.

The noise-augmented model achieved approximately 95.56% accuracy on clean test data.

At Gaussian noise level 0.20:
- Baseline Accuracy: 91.67%
- Improved Model Accuracy: 93.06%

The confidence-based experiment achieved 99.70% selective accuracy on clean test data with 91.39% coverage.

## Technologies
- Python
- NumPy
- Pandas
- Matplotlib
- Scikit-learn

## Limitations
The noise-augmented model did not outperform the baseline model at every noise level. Further experiments are needed to evaluate generalization and robustness.

## Project Structure
- src/: Python source files
- results/: Experimental results and visualizations
- notebooks/: Jupyter notebooks
- requirements.txt: Dependencies

## Reproducibility
Install dependencies:

    pip install -r requirements.txt

Run experiments from the project root:

    python src/final_evaluation.py
    python src/error_analysis.py
    python src/confidence_analysis.py
