# Robust Handwritten Digit Recognition Under Noisy Conditions

**AI4BD Research Lab — Student Research Intern Assessment**

## 1. Project Overview

This project investigates how a lightweight machine learning model can maintain reliable handwritten digit recognition when input images contain noise.

The goal is to build a small, reusable digit recognition component that can:

- Recognize handwritten digits from 8×8 grayscale images.
- Handle noisy input more reliably.
- Estimate prediction confidence.
- Accept reliable predictions and flag uncertain predictions for review.
- Perform inference efficiently on a CPU.

This project focuses on one component of a document-reading system, not a complete OCR application.

## 2. Research Question

**How can a lightweight AI model remain reliable when handwritten digit images become noisy?**

### Hypothesis

Training a model with additional noisy examples may improve its robustness to noisy input compared with training only on clean images.

However, this improvement may involve trade-offs in clean-data performance and may vary across noise levels.

## 3. Research Reference

**Paper:** Training with Noise is Equivalent to Tikhonov Regularization

**Author:** Christopher M. Bishop

**Year:** 1995

**Journal:** Neural Computation, 7(1), 108–116.

**DOI:** 10.1162/neco.1995.7.1.108

### Connection to This Project

The paper discusses the relationship between training with noise and regularization.

This provides theoretical motivation for investigating noise-based training as a way to improve model robustness.

The paper focuses on neural networks, while this project experimentally evaluates Logistic Regression. Therefore, its findings are used as motivation rather than direct evidence for the proposed model.

## 4. Dataset

The project uses the built-in handwritten digits dataset from Scikit-learn.

| Property | Description |
|---|---|
| Total samples | 1,797 |
| Image dimensions | 8 × 8 |
| Number of classes | 10 (digits 0–9) |
| Original pixel range | 0–16 |
| Normalized pixel range | 0–1 |
| Features per image | 64 |

### Preprocessing

- Pixel values are normalized by dividing by 16.
- Each 8×8 image is flattened into 64 features.
- Original dataset row indices are retained as case IDs.

### Dataset Split

A stratified split is used:

| Split | Samples | Percentage |
|---|---:|---:|
| Training | 1,077 | 60% |
| Validation | 360 | 20% |
| Testing | 360 | 20% |

Random seed: `42`

The test set is kept separate from model training and threshold selection.

## 5. Methodology

### 5.1 Baseline Model

The baseline model is Logistic Regression.

Configuration:

```python
LogisticRegression(
    max_iter=1000,
    random_state=42
)
```

The model is trained only on the original clean training data.

### 5.2 Proposed Model: Noise-Augmented Training

The proposed model uses the same Logistic Regression algorithm.

The training dataset is expanded by generating one noisy copy of each training image.

Gaussian noise configuration:

- Mean: 0
- Standard deviation: 0.20
- Random seed: 42
- Pixel values are clipped to [0, 1].

The original clean training images and their noisy copies are combined for training.

This allows the model to learn from both clean and noisy examples without introducing a more computationally expensive architecture.

### 5.3 Robustness Experiment

Both models are evaluated using the same noise levels:

`0.00, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30`

Gaussian noise is generated using a fixed random seed.

The same noisy images are used when comparing the models.

### 5.4 Confidence-Based Prediction

A confidence-based decision mechanism is implemented using the predicted class probability.

The threshold is selected using noisy validation data at noise level 0.20.

Target selective accuracy: 98%.

Selected threshold:

`0.6916`

Decision rule:

- Confidence ≥ 0.6916 → ACCEPT
- Confidence < 0.6916 → REVIEW

The threshold is selected using validation data and is not adjusted using test results.

## 6. Experimental Results

### 6.0 Overall Performance Comparison

The following table summarizes the performance of both models.

| Method | Validation Clean | Validation Noisy | Test Clean | Test Noisy | Mean Latency (ms/image) |
|---|---:|---:|---:|---:|---:|
| Baseline Logistic Regression | 97.22% | 91.39% | 95.56% | 92.22% | Not measured |
| Proposed Logistic Regression | 97.50% | 93.33% | 95.56% | 93.33% | 0.1552 |

**Note:**
- Both models were evaluated on the same clean and noisy samples.
- Gaussian noise standard deviation: 0.20.
- Latency was measured only for the proposed inference pipeline.
- Baseline latency was not separately measured.

### 6.1 Validation Performance

Accuracy comparison at noise level 0.20:

| Model | Clean Validation Accuracy | Noisy Validation Accuracy |
|---|---:|---:|
| Baseline | 97.22% | 91.39% |
| Proposed | 97.50% | 93.33% |

The proposed model improves noisy validation accuracy by approximately 1.94 percentage points.

Clean validation performance remains similar.

### 6.2 Validation Robustness Comparison

| Noise Level | Baseline | Proposed |
|---|---:|---:|
| 0.00 | 97.22% | 97.50% |
| 0.05 | 97.22% | 97.22% |
| 0.10 | 96.11% | 96.11% |
| 0.15 | 94.72% | 94.72% |
| 0.20 | 91.39% | 93.33% |
| 0.25 | 88.89% | 88.61% |
| 0.30 | 84.44% | 85.83% |

The proposed model does not outperform the baseline at every noise level.

This suggests that noise augmentation provides a modest and noise-dependent benefit rather than a consistent improvement across all conditions.

### 6.3 Final Test Performance

The following results are obtained from the held-out test set.

| Noise Level | Baseline | Proposed |
|---|---:|---:|
| 0.00 | 95.56% | 95.56% |
| 0.05 | 95.28% | 95.00% |
| 0.10 | 94.72% | 95.00% |
| 0.15 | 93.89% | 93.89% |
| 0.20 | 92.22% | 93.33% |
| 0.25 | 89.72% | 90.00% |
| 0.30 | 86.67% | 86.94% |

At noise level 0.20, the proposed model improves test accuracy by approximately 1.11 percentage points.

Both models achieve the same clean test accuracy.

### 6.4 Confidence-Based Evaluation

The selected confidence threshold is 0.6916.

Validation results at noise level 0.20:

| Metric | Result |
|---|---:|
| Total validation samples | 360 |
| Accepted samples | 295 |
| Review samples | 65 |
| Validation coverage | 81.94% |
| Incorrect accepted predictions | 5 |
| Accuracy among accepted samples | 98.31% |

The system can reject uncertain predictions instead of automatically treating every prediction as reliable.

On the test set at noise level 0.20:

| Metric | Result |
|---|---:|
| Overall accuracy | 93.33% |
| Accepted samples | 312 |
| Review samples | 48 |
| Coverage | 86.67% |
| Selective accuracy | 96.79% |

The test selective accuracy is below the 98% target. This indicates that the validation-selected threshold does not guarantee the same accuracy on unseen data.

### 6.5 Error Analysis

Three validation cases were inspected:

| Case ID | Actual | Clean Prediction | Noisy Prediction |
|---|---:|---:|---:|
| 17 | 7 | 7 | 4 |
| 77 | 2 | 1 | 7 |
| 275 | 9 | 9 | 7 |

These examples show how noise can change model predictions.

Some predictions also have relatively low confidence, even when the clean prediction is correct.

This supports the use of a REVIEW mechanism for uncertain cases.

## 7. Reusable Inference Component

A separate inference module is implemented in:

`src/inference.py`

The trained model and confidence threshold are saved in:

`models/inference_model.joblib`

The inference component:

1. Loads the saved model.
2. Accepts a normalized 8×8 image.
3. Validates the input shape and pixel values.
4. Converts the image into 64 features.
5. Predicts the digit and confidence.
6. Returns an ACCEPT or REVIEW decision.

The model is not retrained for individual predictions.

### Example Output

```python
{
    "predicted_digit": 1,
    "confidence": 0.9928,
    "decision": "ACCEPT"
}
```

### Inference Testing

The implementation was tested with:

- A normal prediction.
- An uncertain prediction.
- Invalid image dimensions.

Observed validation examples:

**ACCEPT case**

- Case ID: 1
- Actual digit: 1
- Predicted digit: 1
- Confidence: 0.9928
- Decision: ACCEPT

**REVIEW case**

- Case ID: 17
- Actual digit: 7
- Predicted digit: 7
- Confidence: 0.4671
- Decision: REVIEW

**Invalid input**

A 5×5 image was correctly rejected with a validation error.

### CPU Inference Latency

The inference component was benchmarked using the first 20 clean validation images, one at a time, after one warm-up prediction.

| Metric | Result |
|---|---:|
| Warm-up predictions | 1 |
| Timed predictions | 20 |
| Mean latency | 0.1552 ms/image |

This is the measured latency of the proposed inference component on the local CPU. A separate baseline latency benchmark was not recorded.

## 8. Project Structure

```text
AI4BD-Research-Assessment/
│
├── models/
│   └── inference_model.joblib
│
├── results/
│   ├── accuracy_comparison.png
│   ├── baseline_results.txt
│   ├── confidence_performance.png
│   ├── confidence_results.csv
│   ├── error_analysis.csv
│   ├── error_analysis.png
│   ├── final_test_results.csv
│   ├── final_test_comparison.png
│   ├── improved_model_results.csv
│   ├── improved_model_robustness.png
│   ├── model_comparison.png
│   ├── robustness_curve.png
│   └── ...
│
├── src/
│   ├── data_preparation.py
│   ├── visualization.py
│   ├── baseline.py
│   ├── robustness_experiment.py
│   ├── improved_model.py
│   ├── model_comparison.py
│   ├── final_evaluation.py
│   ├── error_analysis.py
│   ├── confidence_analysis.py
│   ├── build_inference_model.py
│   ├── inference.py
│   └── test_inference.py
│
├── requirements.txt
├── .gitignore
└── README.md
```

## 9. Installation and Usage

### Requirements

- Python 3
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- Joblib

### Setup

Clone the repository:

```bash
git clone https://github.com/tasmu6/AI4BD-Research-Assessment.git

cd AI4BD-Research-Assessment
```

Create a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

### Run Experiments

Prepare the dataset:

```bash
python src/data_preparation.py
```

Train and evaluate the baseline:

```bash
python src/baseline.py
```

Run the baseline robustness experiment:

```bash
python src/robustness_experiment.py
```

Train the proposed model:

```bash
python src/improved_model.py
```

Compare model performance:

```bash
python src/model_comparison.py
```

Run final test evaluation:

```bash
python src/final_evaluation.py
```

Run error analysis:

```bash
python src/error_analysis.py
```

Run confidence analysis:

```bash
python src/confidence_analysis.py
```

Build the saved inference model:

```bash
python src/build_inference_model.py
```

Test the inference component:

```bash
python src/test_inference.py
```

To use the inference component in another Python script:

```python
from src.inference import predict_digit

result = predict_digit(normalized_8x8_image)

print(result)
```

The inference module expects a numeric 8×8 image normalized to the range [0, 1].

## 10. Limitations and Future Work

### Limitations

- The dataset contains small 8×8 images and does not represent the full complexity of real-world document images.
- Gaussian noise is only one type of image corruption.
- The proposed model provides modest improvements rather than consistently outperforming the baseline.
- Confidence scores are not guaranteed to represent calibrated probabilities.
- The confidence threshold is selected on validation data, so its performance may change on unseen data.
- The system does not perform complete OCR or document understanding.
- Latency measurements are specific to the local CPU environment.

### Future Work

- Evaluate additional noise types, such as blur and contrast variation.
- Investigate more effective data augmentation strategies.
- Explore confidence calibration methods.
- Test on larger and more diverse handwritten digit datasets.
- Evaluate additional lightweight classification models.

## 11. AI Assistance Disclosure

AI assistance was used for code development support, debugging, implementation guidance, and documentation refinement.

Dataset preparation, model training, experimental evaluation, and reported measurements were executed locally in the project environment.

## 12. Conclusion

This project investigates the robustness of lightweight handwritten digit recognition under Gaussian noise.

Noise-augmented training provides a modest improvement over the baseline at several noisy test conditions, particularly at noise level 0.20, while maintaining the same clean test accuracy.

A reusable inference component was also developed with confidence-based ACCEPT and REVIEW decisions.

The results demonstrate that lightweight models can be useful for digit recognition, but their reliability depends on input quality, training strategy, and uncertainty handling.
