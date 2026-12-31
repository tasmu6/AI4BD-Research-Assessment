import time
import numpy as np

from inference import predict_digit
from data_preparation import X_val, y_val, val_ids


def main():

    print("\n========== INFERENCE TESTING ==========")

    # Generate the same noisy validation data
    rng = np.random.default_rng(42)
    noise = rng.normal(0, 1, X_val.shape) * 0.20
    X_val_noisy = np.clip(X_val + noise, 0, 1)

    accepted_case = None
    review_case = None

    # Find one ACCEPT case and one REVIEW case
    for i in range(len(X_val)):

        result = predict_digit(X_val_noisy[i].reshape(8, 8))

        if result["decision"] == "ACCEPT" and accepted_case is None:
            accepted_case = i

        elif result["decision"] == "REVIEW" and review_case is None:
            review_case = i

        if accepted_case is not None and review_case is not None:
            break

    # Test 1: Normal prediction
    print("\n--- TEST 1: ACCEPT CASE ---")

    if accepted_case is not None:

        result = predict_digit(
            X_val_noisy[accepted_case].reshape(8, 8)
        )

        print("Case ID:", val_ids[accepted_case])
        print("Actual digit:", y_val[accepted_case])
        print("Predicted digit:", result["predicted_digit"])
        print("Confidence:", round(result["confidence"], 4))
        print("Decision:", result["decision"])

    else:
        print("No ACCEPT case found.")

    # Test 2: Uncertain prediction
    print("\n--- TEST 2: REVIEW CASE ---")

    if review_case is not None:

        result = predict_digit(
            X_val_noisy[review_case].reshape(8, 8)
        )

        print("Case ID:", val_ids[review_case])
        print("Actual digit:", y_val[review_case])
        print("Predicted digit:", result["predicted_digit"])
        print("Confidence:", round(result["confidence"], 4))
        print("Decision:", result["decision"])

    else:
        print("No REVIEW case found.")

    # Test 3: Invalid input
    print("\n--- TEST 3: INVALID INPUT ---")

    try:
        predict_digit(np.zeros((5, 5)))
    except ValueError as error:
        print("Invalid input handled successfully.")
        print("Error:", error)

    # Test 4: CPU inference latency
    print("\n--- TEST 4: INFERENCE LATENCY ---")

    # Warm-up
    predict_digit(X_val[0].reshape(8, 8))

    total_time = 0

    for i in range(20):

        image = X_val[i].reshape(8, 8)

        start_time = time.perf_counter()
        predict_digit(image)
        end_time = time.perf_counter()

        total_time += end_time - start_time

    mean_latency = (total_time / 20) * 1000

    print("Images tested:", 20)
    print("Warm-up images: 1")
    print("Mean latency:", round(mean_latency, 4), "ms/image")

    print("\n========== TESTING COMPLETED ==========")


if __name__ == "__main__":
    main()
