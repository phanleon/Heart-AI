"""Phase 4: Pure NumPy From-Scratch Implementations of Core ML Algorithms.
Includes:
1. LogisticRegressionScratch (Sigmoid with clip, Binary Cross-Entropy + L2, GD / Mini-batch SGD)
2. SoftmaxRegressionScratch (softmax_stable subtracting max, One-Hot, Multi-class CE + L2, Mini-batch SGD)
3. PerceptronScratch (Classic Perceptron update + Delta Rule / Adaline GD for non-separable data)
4. MLPScratch (1-hidden-layer Neural Network with Matrix Feedforward & Backpropagation)
"""
from typing import List, Optional

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin

from src.config import RANDOM_STATE


def sigmoid_stable(z: np.ndarray) -> np.ndarray:
    """Numerically stable sigmoid activation using np.clip to prevent exp overflow."""
    z_clipped = np.clip(z, -500.0, 500.0)
    return 1.0 / (1.0 + np.exp(-z_clipped))


def softmax_stable(Z: np.ndarray) -> np.ndarray:
    """
    Numerically stable softmax: subtracts np.max(Z, axis=1, keepdims=True)
    before computing np.exp(Z).
    """
    Z_shifted = Z - np.max(Z, axis=1, keepdims=True)
    exp_Z = np.exp(np.clip(Z_shifted, -500.0, 500.0))
    return exp_Z / np.sum(exp_Z, axis=1, keepdims=True)


def one_hot_encode_labels(y: np.ndarray, num_classes: int) -> np.ndarray:
    """Convert integer class indices (N,) into one-hot matrix (N, C)."""
    N = y.shape[0]
    Y_oh = np.zeros((N, num_classes), dtype=float)
    Y_oh[np.arange(N), y.astype(int)] = 1.0
    return Y_oh


class LogisticRegressionScratch(BaseEstimator, ClassifierMixin):
    """
    From-Scratch Binary Logistic Regression using NumPy only.
    Optimizes Binary Cross-Entropy + L2 Regularization via Full-batch GD or Mini-batch SGD.
    """

    def __init__(
        self,
        learning_rate: float = 0.05,
        epochs: int = 800,
        l2_lambda: float = 0.01,
        batch_size: Optional[int] = None,
        random_state: int = RANDOM_STATE,
    ):
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.l2_lambda = l2_lambda
        self.batch_size = batch_size
        self.random_state = random_state

    def _compute_loss(self, X: np.ndarray, y: np.ndarray) -> float:
        eps = 1e-12
        scores = X @ self.w_ + self.b_
        probs = np.clip(sigmoid_stable(scores), eps, 1.0 - eps)
        bce = -np.mean(y * np.log(probs) + (1.0 - y) * np.log(1.0 - probs))
        l2_term = 0.5 * self.l2_lambda * float(np.sum(self.w_ ** 2))
        return float(bce + l2_term)

    def fit(self, X: np.ndarray, y: np.ndarray):
        X_arr = np.asarray(X, dtype=float)
        y_arr = np.asarray(y, dtype=float).ravel()
        self.classes_ = np.unique(y_arr.astype(int))
        N, D = X_arr.shape

        rng = np.random.default_rng(self.random_state)
        self.w_ = np.zeros(D, dtype=float)
        self.b_ = 0.0
        self.loss_history_: List[float] = []

        bs = N if (self.batch_size is None or self.batch_size >= N) else self.batch_size

        for _ in range(self.epochs):
            if bs == N:
                scores = X_arr @ self.w_ + self.b_
                preds = sigmoid_stable(scores)
                err = preds - y_arr
                grad_w = (X_arr.T @ err) / N + self.l2_lambda * self.w_
                grad_b = float(np.mean(err))
                self.w_ -= self.learning_rate * grad_w
                self.b_ -= self.learning_rate * grad_b
            else:
                perm = rng.permutation(N)
                for start in range(0, N, bs):
                    idx = perm[start : start + bs]
                    Xb, yb = X_arr[idx], y_arr[idx]
                    nb = len(idx)
                    preds = sigmoid_stable(Xb @ self.w_ + self.b_)
                    err = preds - yb
                    grad_w = (Xb.T @ err) / nb + self.l2_lambda * self.w_
                    grad_b = float(np.mean(err))
                    self.w_ -= self.learning_rate * grad_w
                    self.b_ -= self.learning_rate * grad_b

            self.loss_history_.append(self._compute_loss(X_arr, y_arr))

        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X_arr = np.asarray(X, dtype=float)
        p1 = sigmoid_stable(X_arr @ self.w_ + self.b_)
        p0 = 1.0 - p1
        return np.column_stack([p0, p1])

    def predict(self, X: np.ndarray) -> np.ndarray:
        probs = self.predict_proba(X)[:, 1]
        return (probs >= 0.5).astype(int)


class SoftmaxRegressionScratch(BaseEstimator, ClassifierMixin):
    """
    From-Scratch Multi-class Softmax Regression using NumPy only.
    Uses softmax_stable(Z), One-Hot encoding, Multi-class Cross-Entropy + L2, and Mini-batch / Full-batch GD.
    """

    def __init__(
        self,
        learning_rate: float = 0.08,
        epochs: int = 800,
        l2_lambda: float = 0.01,
        batch_size: Optional[int] = 64,
        random_state: int = RANDOM_STATE,
    ):
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.l2_lambda = l2_lambda
        self.batch_size = batch_size
        self.random_state = random_state

    def _compute_loss(self, X: np.ndarray, Y_oh: np.ndarray) -> float:
        eps = 1e-12
        Z = X @ self.W_ + self.b_
        P = np.clip(softmax_stable(Z), eps, 1.0 - eps)
        ce = -np.mean(np.sum(Y_oh * np.log(P), axis=1))
        l2_term = 0.5 * self.l2_lambda * float(np.sum(self.W_ ** 2))
        return float(ce + l2_term)

    def fit(self, X: np.ndarray, y: np.ndarray):
        X_arr = np.asarray(X, dtype=float)
        y_arr = np.asarray(y, dtype=int).ravel()
        self.classes_ = np.unique(y_arr)
        # Map arbitrary labels to 0..C-1
        self.class_to_idx_ = {c: i for i, c in enumerate(self.classes_)}
        y_mapped = np.array([self.class_to_idx_[c] for c in y_arr], dtype=int)

        N, D = X_arr.shape
        C = len(self.classes_)
        Y_oh = one_hot_encode_labels(y_mapped, C)

        rng = np.random.default_rng(self.random_state)
        self.W_ = np.zeros((D, C), dtype=float)
        self.b_ = np.zeros((1, C), dtype=float)
        self.loss_history_: List[float] = []

        bs = N if (self.batch_size is None or self.batch_size >= N) else self.batch_size

        for _ in range(self.epochs):
            perm = rng.permutation(N)
            for start in range(0, N, bs):
                idx = perm[start : start + bs]
                Xb, Yb = X_arr[idx], Y_oh[idx]
                nb = len(idx)
                P = softmax_stable(Xb @ self.W_ + self.b_)
                diff = P - Yb
                grad_W = (Xb.T @ diff) / nb + self.l2_lambda * self.W_
                grad_b = np.mean(diff, axis=0, keepdims=True)
                self.W_ -= self.learning_rate * grad_W
                self.b_ -= self.learning_rate * grad_b

            self.loss_history_.append(self._compute_loss(X_arr, Y_oh))

        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X_arr = np.asarray(X, dtype=float)
        Z = X_arr @ self.W_ + self.b_
        return softmax_stable(Z)

    def predict(self, X: np.ndarray) -> np.ndarray:
        probs = self.predict_proba(X)
        idx = np.argmax(probs, axis=1)
        return self.classes_[idx]


class PerceptronScratch(BaseEstimator, ClassifierMixin):
    """
    From-Scratch Perceptron supporting both:
    - Classic Rosenblatt Perceptron update: w <- w + eta * (y_i - o_i) * x_i
    - Delta Rule (Adaline Gradient Descent) with L2 for non-linearly separable data.
    """

    def __init__(
        self,
        learning_rate: float = 0.02,
        epochs: int = 400,
        mode: str = "delta",
        l2_lambda: float = 0.01,
        random_state: int = RANDOM_STATE,
    ):
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.mode = mode
        self.l2_lambda = l2_lambda
        self.random_state = random_state

    def fit(self, X: np.ndarray, y: np.ndarray):
        X_arr = np.asarray(X, dtype=float)
        y_arr = np.asarray(y, dtype=float).ravel()
        self.classes_ = np.unique(y_arr.astype(int))
        N, D = X_arr.shape

        rng = np.random.default_rng(self.random_state)
        self.w_ = np.zeros(D, dtype=float)
        self.b_ = 0.0
        self.loss_history_: List[float] = []

        for _ in range(self.epochs):
            if self.mode == "classic":
                perm = rng.permutation(N)
                errors = 0
                for i in perm:
                    xi = X_arr[i]
                    yi = y_arr[i]
                    oi = 1.0 if (np.dot(xi, self.w_) + self.b_) >= 0.0 else 0.0
                    diff = yi - oi
                    if diff != 0.0:
                        self.w_ += self.learning_rate * diff * xi
                        self.b_ += self.learning_rate * diff
                        errors += 1
                self.loss_history_.append(float(errors) / N)
            else:
                # Delta Rule (Continuous sigmoid/linear gradient descent)
                scores = X_arr @ self.w_ + self.b_
                outputs = sigmoid_stable(scores)
                err = outputs - y_arr
                # Delta rule weight update
                grad_w = (X_arr.T @ err) / N + self.l2_lambda * self.w_
                grad_b = float(np.mean(err))
                self.w_ -= self.learning_rate * grad_w
                self.b_ -= self.learning_rate * grad_b
                mse_loss = 0.5 * float(np.mean((y_arr - outputs) ** 2)) + 0.5 * self.l2_lambda * float(np.sum(self.w_ ** 2))
                self.loss_history_.append(mse_loss)

        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X_arr = np.asarray(X, dtype=float)
        p1 = sigmoid_stable(X_arr @ self.w_ + self.b_)
        return np.column_stack([1.0 - p1, p1])

    def predict(self, X: np.ndarray) -> np.ndarray:
        X_arr = np.asarray(X, dtype=float)
        scores = X_arr @ self.w_ + self.b_
        return (scores >= 0.0).astype(int)


class MLPScratch(BaseEstimator, ClassifierMixin):
    """
    From-Scratch 1-Hidden-Layer Multi-Layer Perceptron (MLP) in Pure NumPy.
    - Hidden layer activation: Sigmoid f(u) = 1 / (1 + e^-u), derivative f'(u) = o * (1 - o).
    - Output layer: Sigmoid (binary) or Stable Softmax (multi-class).
    - Matrix Feedforward & Backpropagation with L2 regularization.
    """

    def __init__(
        self,
        hidden_dim: int = 32,
        learning_rate: float = 0.1,
        epochs: int = 800,
        l2_lambda: float = 0.005,
        random_state: int = RANDOM_STATE,
    ):
        self.hidden_dim = hidden_dim
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.l2_lambda = l2_lambda
        self.random_state = random_state

    def fit(self, X: np.ndarray, y: np.ndarray):
        X_arr = np.asarray(X, dtype=float)
        y_arr = np.asarray(y, dtype=int).ravel()
        self.classes_ = np.unique(y_arr)
        N, D = X_arr.shape
        C = len(self.classes_)
        self.is_binary_ = C == 2

        rng = np.random.default_rng(self.random_state)
        # Xavier/Glorot initialization for Sigmoid
        self.W1_ = rng.normal(0.0, np.sqrt(1.0 / D), size=(D, self.hidden_dim))
        self.b1_ = np.zeros((1, self.hidden_dim), dtype=float)

        out_dim = 1 if self.is_binary_ else C
        self.W2_ = rng.normal(0.0, np.sqrt(1.0 / self.hidden_dim), size=(self.hidden_dim, out_dim))
        self.b2_ = np.zeros((1, out_dim), dtype=float)

        if self.is_binary_:
            Y_target = y_arr.reshape(-1, 1).astype(float)
        else:
            class_to_idx = {c: i for i, c in enumerate(self.classes_)}
            y_mapped = np.array([class_to_idx[c] for c in y_arr], dtype=int)
            Y_target = one_hot_encode_labels(y_mapped, C)

        self.loss_history_: List[float] = []
        eps = 1e-12

        for _ in range(self.epochs):
            # 1. Feedforward
            U1 = X_arr @ self.W1_ + self.b1_
            H1 = sigmoid_stable(U1)  # (N, H)
            U2 = H1 @ self.W2_ + self.b2_

            if self.is_binary_:
                O = sigmoid_stable(U2)  # (N, 1)
                O_clip = np.clip(O, eps, 1.0 - eps)
                ce_loss = -np.mean(Y_target * np.log(O_clip) + (1.0 - Y_target) * np.log(1.0 - O_clip))
            else:
                O = softmax_stable(U2)  # (N, C)
                O_clip = np.clip(O, eps, 1.0 - eps)
                ce_loss = -np.mean(np.sum(Y_target * np.log(O_clip), axis=1))

            l2_loss = 0.5 * self.l2_lambda * float(np.sum(self.W1_ ** 2) + np.sum(self.W2_ ** 2))
            self.loss_history_.append(float(ce_loss + l2_loss))

            # 2. Backpropagation
            # Output layer gradient: dL/dU2 = (O - Y) / N
            dU2 = (O - Y_target) / N  # (N, out_dim)
            dW2 = H1.T @ dU2 + self.l2_lambda * self.W2_
            db2 = np.sum(dU2, axis=0, keepdims=True)

            # Hidden layer gradient using f'(U1) = H1 * (1 - H1)
            dH1 = dU2 @ self.W2_.T  # (N, H)
            dU1 = dH1 * (H1 * (1.0 - H1))  # (N, H)
            dW1 = X_arr.T @ dU1 + self.l2_lambda * self.W1_
            db1 = np.sum(dU1, axis=0, keepdims=True)

            # 3. Parameter update
            self.W2_ -= self.learning_rate * dW2
            self.b2_ -= self.learning_rate * db2
            self.W1_ -= self.learning_rate * dW1
            self.b1_ -= self.learning_rate * db1

        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X_arr = np.asarray(X, dtype=float)
        H1 = sigmoid_stable(X_arr @ self.W1_ + self.b1_)
        U2 = H1 @ self.W2_ + self.b2_
        if self.is_binary_:
            p1 = sigmoid_stable(U2).ravel()
            return np.column_stack([1.0 - p1, p1])
        return softmax_stable(U2)

    def predict(self, X: np.ndarray) -> np.ndarray:
        probs = self.predict_proba(X)
        idx = np.argmax(probs, axis=1)
        return self.classes_[idx]
