import numpy as np
import joblib

from pathlib import Path


# Load the saved model and confidence threshold
PROJECT_DIR = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_DIR / "models" / "inference_model.joblib"

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Trained model not found: {MODEL_PATH}\n"
        "Run: python src/build_inference_model.py"
    )

saved_artifact = joblib.load(MODEL_PATH)

model = saved_artifact["model"]
confidence_threshold = saved_artifact["threshold"]


def predict_digit(image):
    """
    Predict a handwritten digit from a normalized 8x8 image.

    Parameters:
        image: An 8x8 numeric array with pixel values between 0 and 1.

    Returns:
        A dictionary containing:
        - predicted_digit
        - confidence
        - decision (ACCEPT or REVIEW)
    """

    image = np.asarray(image)

    # Check image dimensions
    if image.shape != (8, 8):
        raise ValueError(
            "Invalid image shape. Expected an 8x8 image."
        )

    # Check numeric values
    if not np.issubdtype(image.dtype, np.number):
        raise ValueError("Image must contain numeric values.")

    # Convert to floating-point values
    image = image.astype(float)

    # Reject NaN or infinite values
    if not np.all(np.isfinite(image)):
        raise ValueError("Image contains invalid numeric values.")

    # Check normalization
    if np.any(image < 0) or np.any(image > 1):
        raise ValueError(
            "Pixel values must be normalized between 0 and 1."
        )

    # Convert 8x8 image into 64 features
    features = image.reshape(1, 64)

    # Get prediction probabilities
    probabilities = model.predict_proba(features)[0]

    predicted_digit = int(np.argmax(probabilities))
    confidence = float(np.max(probabilities))

    # Decide whether to accept or review
    if confidence >= confidence_threshold:
        decision = "ACCEPT"
    else:
        decision = "REVIEW"

    return {
        "predicted_digit": predicted_digit,
        "confidence": confidence,
        "decision": decision
    }


if __name__ == "__main__":
    print("Inference component loaded successfully.")
    print("Confidence threshold:", round(confidence_threshold, 4))
    print("Model is ready for prediction.")
