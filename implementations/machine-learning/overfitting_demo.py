"""Overfitting demo: training error vs validation error as model complexity grows.

Idea from Domingos (2012): what matters is error on unseen data, not on data the
model has already seen. We pick the model on VALIDATION data and use TEST data once.
"""
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

SEED = 42
NOISE_STD = 0.3          # noise we add to the true curve
N_TRAIN, N_VAL, N_TEST = 20, 100, 100
MAX_DEGREE = 10


def make_data(n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """True signal is sin(2*pi*x); we only ever see it with noise added."""
    x = rng.uniform(0, 1, n)
    y = np.sin(2 * np.pi * x) + rng.normal(0, NOISE_STD, n)
    return x, y


def mse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean squared error: our evaluation function (the 'loss')."""
    return float(np.mean((y_true - y_pred) ** 2))


def main() -> None:
    rng = np.random.default_rng(SEED)
    x_train, y_train = make_data(N_TRAIN, rng)
    x_val, y_val = make_data(N_VAL, rng)
    x_test, y_test = make_data(N_TEST, rng)

    degrees = list(range(1, MAX_DEGREE + 1))
    train_errors, val_errors = [], []

    for degree in degrees:
        coeffs = np.polyfit(x_train, y_train, degree)   # fit on TRAIN only
        train_errors.append(mse(y_train, np.polyval(coeffs, x_train)))
        val_errors.append(mse(y_val, np.polyval(coeffs, x_val)))

    best_degree = degrees[int(np.argmin(val_errors))]   # chosen using VALIDATION

    coeffs = np.polyfit(x_train, y_train, best_degree)
    test_error = mse(y_test, np.polyval(coeffs, x_test))  # TEST used exactly once

    print(f"{'degree':>6} {'train MSE':>10} {'val MSE':>10}")
    for d, tr, va in zip(degrees, train_errors, val_errors):
        print(f"{d:>6} {tr:>10.4f} {va:>10.4f}")
    print(f"\nBest degree by validation: {best_degree}")
    print(f"Test MSE (touched once):   {test_error:.4f}")
    print(f"Noise floor (best possible MSE): {NOISE_STD ** 2:.4f}")

    out_dir = Path(__file__).resolve().parents[2] / "experiments" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(6, 4))
    plt.plot(degrees, train_errors, marker="o", label="Training error")
    plt.plot(degrees, val_errors, marker="o", label="Validation error")
    plt.axvline(best_degree, linestyle="--", color="gray", label="Chosen degree")
    plt.xlabel("Polynomial degree (model complexity)")
    plt.ylabel("MSE")
    plt.title("Overfitting: training vs validation error")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "overfitting_polynomial.png", dpi=150)
    print(f"Plot saved to {out_dir / 'overfitting_polynomial.png'}")


if __name__ == "__main__":
    main()