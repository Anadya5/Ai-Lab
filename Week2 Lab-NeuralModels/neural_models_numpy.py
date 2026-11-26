"""
Laboratory - Neural Models: Pure NumPy / Analytical Reference Implementation
Course: CS F407 Artificial Intelligence

Implements:
1. Analytical 2-2-1 Neural Network for XOR
2. Exact Backpropagation Equations (Forward & Backward Pass)
3. Symmetry Breaking Demonstration
4. Activation Comparison (Sigmoid, Tanh, ReLU)
5. 3-Class Softmax Extension with Logit Shift Invariance
"""

import numpy as np


class XORNeuralNetwork:
    """Analytical 2-2-1 Neural Network with explicit backpropagation."""

    def __init__(self, activation="sigmoid", init_zero=False, seed=42):
        np.random.seed(seed)
        self.activation = activation.lower()
        self.init_zero = init_zero

        # Initialize weights and biases
        # Layer 1: (2, 2)
        # Layer 2: (1, 2)
        if init_zero:
            self.W1 = np.zeros((2, 2))
            self.b1 = np.zeros((1, 2))
            self.W2 = np.zeros((1, 2))
            self.b2 = np.zeros((1, 1))
        else:
            self.W1 = np.random.randn(2, 2) * np.sqrt(2.0 / 2)
            self.b1 = np.zeros((1, 2))
            self.W2 = np.random.randn(1, 2) * np.sqrt(2.0 / 2)
            self.b2 = np.zeros((1, 1))

    def _act(self, z):
        if self.activation == "sigmoid":
            return 1.0 / (1.0 + np.exp(-np.clip(z, -20, 20)))
        elif self.activation == "tanh":
            return np.tanh(z)
        elif self.activation == "relu":
            return np.maximum(0, z)
        raise ValueError(f"Unknown activation: {self.activation}")

    def _act_grad(self, h, z):
        if self.activation == "sigmoid":
            return h * (1.0 - h)
        elif self.activation == "tanh":
            return 1.0 - np.power(h, 2)
        elif self.activation == "relu":
            return (z > 0).astype(float)
        raise ValueError(f"Unknown activation: {self.activation}")

    def forward(self, X):
        # Layer 1: Affine + Activation
        self.z1 = np.dot(X, self.W1) + self.b1
        self.h1 = self._act(self.z1)

        # Layer 2: Affine (Logits)
        self.z2 = np.dot(self.h1, self.W2.T) + self.b2
        # Probabilities
        self.p = 1.0 / (1.0 + np.exp(-np.clip(self.z2, -20, 20)))
        return self.z2, self.p

    def compute_loss(self, y):
        # Stable Binary Cross-Entropy with Logits
        # loss = max(z, 0) - z * y + log(1 + exp(-|z|))
        z = self.z2
        loss = np.maximum(z, 0) - z * y + np.log(1.0 + np.exp(-np.abs(z)))
        return np.mean(loss)

    def backward(self, X, y):
        N = X.shape[0]
        # Output layer gradient: dL/dz2 = (p - y) / N
        dz2 = (self.p - y) / N

        # Gradients for Layer 2 parameters
        self.dW2 = np.dot(dz2.T, self.h1)  # (1, 2)
        self.db2 = np.sum(dz2, axis=0, keepdims=True)  # (1, 1)

        # Backpropagation into Layer 1:
        # dh1 = dz2 * W2
        dh1 = np.dot(dz2, self.W2)  # (N, 2)
        dz1 = dh1 * self._act_grad(self.h1, self.z1)  # (N, 2)

        # Gradients for Layer 1 parameters
        self.dW1 = np.dot(X.T, dz1)  # (2, 2)
        self.db1 = np.sum(dz1, axis=0, keepdims=True)  # (1, 2)

        return self.dW1, self.db1, self.dW2, self.db2

    def train(self, X, y, steps=6000, lr=0.2):
        initial_loss = None
        early_w1_norm = None

        for step in range(steps):
            self.forward(X)
            loss = self.compute_loss(y)

            if step == 0:
                initial_loss = loss

            self.backward(X, y)

            if step == 10:
                early_w1_norm = float(np.linalg.norm(self.dW1))

            # SGD Parameter Update
            self.W1 -= lr * self.dW1
            self.b1 -= lr * self.db1
            self.W2 -= lr * self.dW2
            self.b2 -= lr * self.db2

        final_loss = self.compute_loss(y)
        preds = (self.p >= 0.5).astype(int)
        all_correct = bool(np.array_equal(preds, y))

        return {
            "initial_loss": float(initial_loss),
            "final_loss": float(final_loss),
            "probabilities": self.p.flatten(),
            "predictions": preds.flatten(),
            "all_correct": all_correct,
            "early_grad_norm": early_w1_norm,
            "dW1": self.dW1
        }


def run_all_experiments():
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
    y = np.array([[0], [1], [1], [0]], dtype=float)

    print("=" * 65)
    print("TASK 4A & 4B: BASELINE XOR LEARNING (TANH)")
    print("=" * 65)
    net_tanh = XORNeuralNetwork(activation="tanh", seed=42)
    res_tanh = net_tanh.train(X, y, steps=6000, lr=0.3)
    print(f"Initial Loss: {res_tanh['initial_loss']:.5f}")
    print(f"Final Loss:   {res_tanh['final_loss']:.5f}")
    print(f"Predicted Probabilities: {np.round(res_tanh['probabilities'], 4)}")
    print(f"Thresholded Predictions: {res_tanh['predictions']}")
    print(f"4/4 Correct?: {res_tanh['all_correct']}")
    print(f"Gradient dL/dW1:\n{res_tanh['dW1']}")

    print("\n" + "=" * 65)
    print("TASK 4C: SYMMETRY EXPERIMENT (ZERO INITIALIZATION)")
    print("=" * 65)
    net_zero = XORNeuralNetwork(activation="tanh", init_zero=True, seed=42)
    res_zero = net_zero.train(X, y, steps=500, lr=0.1)
    print(f"Final Loss with Zero Init: {res_zero['final_loss']:.5f}")
    print(f"4/4 Correct?: {res_zero['all_correct']}")
    print(f"Final W1 Matrix (Both rows identical?):\n{net_zero.W1}")
    print(f"Row 0 == Row 1?: {np.allclose(net_zero.W1[0], net_zero.W1[1])}")

    print("\n" + "=" * 65)
    print("TASK 4D: ACTIVATION EXPERIMENT TABLE")
    print("=" * 65)
    print(f"{'Hidden activation':<18} | {'Final loss':<12} | {'4/4 correct?':<12} | {'Early ||dL/dW1||_2':<20}")
    print("-" * 65)
    for act in ["sigmoid", "tanh", "relu"]:
        lr = 0.5 if act == "sigmoid" else (0.3 if act == "tanh" else 0.1)
        net = XORNeuralNetwork(activation=act, seed=42)
        res = net.train(X, y, steps=6000, lr=lr)
        print(f"{act.capitalize():<18} | {res['final_loss']:<12.5f} | {str(res['all_correct']):<12} | {res['early_grad_norm']:<20.6f}")

    print("\n" + "=" * 65)
    print("TASK 5: THREE-CLASS EXTENSION")
    print("=" * 65)
    # Multiclass softmax demonstration
    # Class 0: (0,0), Class 1: (0,1) or (1,0), Class 2: (1,1)
    y_3c = np.array([0, 1, 1, 2])
    np.random.seed(42)
    W1_3c = np.random.randn(2, 4) * 0.8
    b1_3c = np.zeros((1, 4))
    W2_3c = np.random.randn(4, 3) * 0.8
    b2_3c = np.zeros((1, 3))

    for step in range(6000):
        # Forward
        z1 = np.dot(X, W1_3c) + b1_3c
        h1 = np.tanh(z1)
        logits = np.dot(h1, W2_3c) + b2_3c
        # Stable Softmax
        shift_logits = logits - np.max(logits, axis=-1, keepdims=True)
        exp_l = np.exp(shift_logits)
        probs = exp_l / np.sum(exp_l, axis=-1, keepdims=True)

        # Cross Entropy Loss
        N = X.shape[0]
        loss = -np.mean(np.log(probs[np.arange(N), y_3c] + 1e-12))

        # Backward: dL/dlogits = (P - Y) / N
        Y_onehot = np.zeros_like(probs)
        Y_onehot[np.arange(N), y_3c] = 1.0
        dlogits = (probs - Y_onehot) / N

        dW2 = np.dot(h1.T, dlogits)
        db2 = np.sum(dlogits, axis=0, keepdims=True)
        dh1 = np.dot(dlogits, W2_3c.T)
        dz1 = dh1 * (1.0 - np.power(h1, 2))
        dW1 = np.dot(X.T, dz1)
        db1 = np.sum(dz1, axis=0, keepdims=True)

        # SGD
        W1_3c -= 0.3 * dW1
        b1_3c -= 0.3 * db1
        W2_3c -= 0.3 * dW2
        b2_3c -= 0.3 * db2

    preds_3c = np.argmax(probs, axis=-1)
    print(f"Final 3-Class Loss: {loss:.5f}")
    print(f"Predictions: {preds_3c} (Target: {y_3c})")
    print(f"4/4 Correct?: {np.array_equal(preds_3c, y_3c)}")
    print(f"Softmax Probabilities:\n{np.round(probs, 4)}")
    print(f"Row sums: {np.sum(probs, axis=-1)}")

    # Diagnostic check: add 100 to logits
    shifted = logits + 100.0
    shift_exp = np.exp(shifted - np.max(shifted, axis=-1, keepdims=True))
    shifted_probs = shift_exp / np.sum(shift_exp, axis=-1, keepdims=True)
    diff = np.max(np.abs(probs - shifted_probs))
    print(f"Max difference after adding +100 to logits: {diff:.2e}")


if __name__ == "__main__":
    run_all_experiments()
