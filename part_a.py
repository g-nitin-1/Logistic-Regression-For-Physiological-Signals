#!/usr/bin/env python3
"""COL774 Assignment 1.2, Part (a): softmax-regression optimizers."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


N_FEATURES = 78
N_CLASSES = 3
SEED = 774
EPSILON = 1e-8

METHOD_CONFIG = {
    "full_batch": {"epochs": 500, "learning_rate": 0.3, "batch_size": None},
    "mini_batch": {"epochs": 200, "learning_rate": 0.03, "batch_size": 32},
    "sgd": {"epochs": 30, "learning_rate": 0.001, "batch_size": 1},
    "adagrad": {"epochs": 200, "learning_rate": 0.3, "batch_size": 32},
}


def stable_softmax(logits: np.ndarray) -> np.ndarray:
    """Compute the handout's exact stabilized softmax in float64."""
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    shifted = np.clip(shifted, -60.0, 0.0)
    exponentials = np.exp(shifted)
    return exponentials / np.sum(exponentials, axis=1, keepdims=True)


def cross_entropy(
    x: np.ndarray, labels: np.ndarray, weights: np.ndarray, bias: np.ndarray
) -> float:
    probabilities = stable_softmax(x @ weights + bias)
    true_probabilities = probabilities[np.arange(labels.size), labels]
    return float(-np.mean(np.log(true_probabilities)))


def load_data(
    train_path: Path, test_path: Path
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Read the CSVs and standardize using training statistics only."""
    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)

    if "label" not in train.columns:
        raise ValueError("Training CSV must contain a 'label' column.")

    feature_names = [
        column for column in train.columns if column not in {"release_id", "label"}
    ]
    if len(feature_names) != N_FEATURES:
        raise ValueError(
            f"Expected {N_FEATURES} feature columns, found {len(feature_names)}."
        )

    missing = [column for column in feature_names if column not in test.columns]
    if missing:
        raise ValueError(f"Test CSV is missing feature columns: {missing}")

    x_train = train.loc[:, feature_names].to_numpy(dtype=np.float64, copy=True)
    x_test = test.loc[:, feature_names].to_numpy(dtype=np.float64, copy=True)
    if not np.all(np.isfinite(x_train)) or not np.all(np.isfinite(x_test)):
        raise ValueError("Part (a) feature matrices must contain only finite values.")

    raw_labels = train["label"].to_numpy()
    labels = raw_labels.astype(np.int64)
    if not np.array_equal(raw_labels, labels):
        raise ValueError("Labels must be integers in {0, 1, 2}.")
    if np.any((labels < 0) | (labels >= N_CLASSES)):
        raise ValueError("Labels must be integers in {0, 1, 2}.")

    means = np.mean(x_train, axis=0)
    scales = np.std(x_train, axis=0)
    # This does not affect the supplied data if every feature has non-zero variance,
    # but avoids division by zero on small diagnostic datasets.
    scales[scales == 0.0] = 1.0
    x_train = (x_train - means) / scales
    x_test = (x_test - means) / scales
    return x_train, labels, x_test, feature_names


def train_model(
    x: np.ndarray, labels: np.ndarray, method: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Train one of the four prescribed optimizers and return its loss history."""
    if method not in METHOD_CONFIG:
        raise ValueError(
            f"Unknown method {method!r}; choose one of {sorted(METHOD_CONFIG)}."
        )

    config = METHOD_CONFIG[method]
    n_examples, n_features = x.shape
    weights = np.zeros((n_features, N_CLASSES), dtype=np.float64)
    bias = np.zeros(N_CLASSES, dtype=np.float64)
    one_hot = np.eye(N_CLASSES, dtype=np.float64)[labels]
    losses = np.empty(config["epochs"], dtype=np.float64)
    rng = np.random.default_rng(SEED)

    if method == "adagrad":
        weight_accumulator = np.zeros_like(weights)
        bias_accumulator = np.zeros_like(bias)

    for epoch in range(config["epochs"]):
        if method == "full_batch":
            probabilities = stable_softmax(x @ weights + bias)
            difference = probabilities - one_hot
            gradient_weights = x.T @ difference / n_examples
            gradient_bias = np.sum(difference, axis=0) / n_examples
            weights -= config["learning_rate"] * gradient_weights
            bias -= config["learning_rate"] * gradient_bias
        else:
            order = rng.permutation(n_examples)
            batch_size = config["batch_size"]
            for start in range(0, n_examples, batch_size):
                indices = order[start : start + batch_size]
                x_batch = x[indices]
                y_batch = one_hot[indices]
                probabilities = stable_softmax(x_batch @ weights + bias)
                difference = probabilities - y_batch
                actual_batch_size = indices.size
                gradient_weights = x_batch.T @ difference / actual_batch_size
                gradient_bias = np.sum(difference, axis=0) / actual_batch_size

                if method == "adagrad":
                    weight_accumulator += gradient_weights * gradient_weights
                    bias_accumulator += gradient_bias * gradient_bias
                    weights -= config["learning_rate"] * gradient_weights / (
                        np.sqrt(weight_accumulator) + EPSILON
                    )
                    bias -= config["learning_rate"] * gradient_bias / (
                        np.sqrt(bias_accumulator) + EPSILON
                    )
                else:
                    weights -= config["learning_rate"] * gradient_weights
                    bias -= config["learning_rate"] * gradient_bias

        losses[epoch] = cross_entropy(x, labels, weights, bias)

    return weights, bias, losses


def write_outputs(
    predictions_path: Path,
    weights_path: Path,
    probabilities: np.ndarray,
    weights: np.ndarray,
    bias: np.ndarray,
) -> None:
    if not np.all(np.isfinite(probabilities)) or not np.all(np.isfinite(weights)):
        raise FloatingPointError("Training produced a non-finite output.")
    parameters = np.vstack((bias, weights))
    np.savetxt(predictions_path, probabilities, delimiter=",", fmt="%.18e")
    np.savetxt(weights_path, parameters, delimiter=",", fmt="%.18e")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train_csv", type=Path)
    parser.add_argument("test_csv", type=Path)
    parser.add_argument("method", choices=tuple(METHOD_CONFIG))
    parser.add_argument("predictions_path", type=Path)
    parser.add_argument("weights_path", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    x_train, labels, x_test, _ = load_data(args.train_csv, args.test_csv)
    weights, bias, _ = train_model(x_train, labels, args.method)
    probabilities = stable_softmax(x_test @ weights + bias)
    write_outputs(
        args.predictions_path, args.weights_path, probabilities, weights, bias
    )


if __name__ == "__main__":
    main()
