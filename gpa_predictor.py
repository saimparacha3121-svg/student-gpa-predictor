"""
Student Performance & Semester GPA Predictor — From-Scratch NumPy Engine
Author: Saim Paracha | BS Artificial Intelligence @ NUST (NBC Quetta)
Implements Closed-Form Ridge Normal Equation & Iterative Vectorized Gradient Descent
"""
from __future__ import annotations
import numpy as np


def generate_academic_cohort(n_samples: int = 320, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    study_hrs = rng.uniform(3.0, 32.0, size=n_samples)
    attendance = rng.uniform(58.0, 100.0, size=n_samples)
    prior_cgpa = rng.uniform(2.05, 3.98, size=n_samples)
    coursework = rng.uniform(60.0, 100.0, size=n_samples)

    noise = rng.normal(0.0, 0.09, size=n_samples)
    gpa = 0.24 + 0.028 * study_hrs + 0.009 * attendance + 0.54 * prior_cgpa + 0.003 * coursework + noise
    gpa = np.clip(gpa, 1.5, 4.0)
    X = np.column_stack([np.ones(n_samples), study_hrs, attendance, prior_cgpa, coursework])
    return X, gpa


def fit_ridge_normal_equation(X: np.ndarray, y: np.ndarray, l2_reg: float = 1e-3) -> np.ndarray:
    reg = l2_reg * np.eye(X.shape[1])
    reg[0, 0] = 0.0  # Do not regularize bias term
    return np.linalg.pinv(X.T @ X + reg) @ (X.T @ y)


def fit_gradient_descent(X: np.ndarray, y: np.ndarray, lr: float = 0.04, epochs: int = 2500) -> np.ndarray:
    mu = X[:, 1:].mean(axis=0)
    sigma = X[:, 1:].std(axis=0) + 1e-8
    Xs = np.column_stack([np.ones(len(X)), (X[:, 1:] - mu) / sigma])

    theta_s = np.zeros(Xs.shape[1])
    for _ in range(epochs):
        grad = (2.0 / len(Xs)) * (Xs.T @ (Xs @ theta_s - y))
        theta_s -= lr * grad

    weights = theta_s[1:] / sigma
    bias = theta_s[0] - np.sum(weights * mu)
    return np.concatenate([[bias], weights])


def evaluate(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float]:
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    r2 = 1.0 - (ss_res / ss_tot)
    mae = float(np.mean(np.abs(y_true - y_pred)))
    return r2, mae


if __name__ == "__main__":
    X, y = generate_academic_cohort(320)
    split = 256
    X_train, y_train = X[:split], y[:split]
    X_test, y_test = X[split:], y[split:]

    theta_ne = fit_ridge_normal_equation(X_train, y_train)
    theta_gd = fit_gradient_descent(X_train, y_train)

    preds = np.clip(X_test @ theta_ne, 0.0, 4.0)
    r2, mae = evaluate(y_test, preds)

    print("=== Student Performance & GPA Predictor (NumPy) ===")
    print(f"Normal Eq Weights : {np.round(theta_ne, 4)}")
    print(f"Grad Desc Weights : {np.round(theta_gd, 4)}")
    print(f"Max Weight Delta  : {np.max(np.abs(theta_ne - theta_gd)):.6e}")
    print(f"Holdout R^2 Score : {r2:.3f} | MAE: {mae:.3f} GPA")
