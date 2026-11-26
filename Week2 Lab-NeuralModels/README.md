# Neural Models: Learning, Depth, Activations, and Output Layers

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-red.svg)](https://pytorch.org/)
[![Course](https://img.shields.io/badge/CS--F407-Artificial%20Intelligence-orange.svg)](#)

This repository contains the full implementation, diagnostic experiments, and laboratory report for the **Neural Models Laboratory** in **CS F407: Artificial Intelligence**.

---

## Overview

The laboratory studies deep neural network representations, backpropagation mechanics, activation dynamics, and output layer pairings through the motivating scenario of **Redundant Safety Sensors** (XOR decision problem):

| $x_1$ | $x_2$ | Warning Disagreement ($y$) |
| :---: | :---: | :---: |
| 0 | 0 | 0 |
| 0 | 1 | 1 |
| 1 | 0 | 1 |
| 1 | 1 | 0 |

---

## Experiments & Tasks

1. **Task 1: Problem Formulation & Linear Inseparability:**
   - Formal proof why a single straight decision boundary cannot separate XOR.
2. **Task 2: Architectural Design:**
   - 2-2-1 network specification, rationale for nonlinear hidden layers, and output pairing.
3. **Task 3 & 4A/B: PyTorch Implementation & Gradient Backpropagation:**
   - Full-batch CPU optimization using `nn.BCEWithLogitsLoss`.
   - Inspection of $\nabla_{\mathbf{W}^{(1)}} L$ and demonstration that batch gradient equals the sample average.
4. **Task 4C: Symmetry Breaking Experiment:**
   - Demonstration of the failure mode caused by identical zero weight initialization.
5. **Task 4D: Hidden Activation Dynamics:**
   - Quantitative evaluation of Sigmoid vs Tanh vs ReLU under identical training conditions.
6. **Task 5: Three-Class Softmax Extension:**
   - Multi-class categorization with numerical proof of logit shift invariance ($\mathbf{z} + c$).
7. **Reflection Questions:**
   - Comprehensive answers to all 7 reflection questions covering scientific vs engineering principles.

---

## Repository Structure

```
neural-models/
├── neural_models_experiment.py  # PyTorch implementation of all experimental tasks
├── neural_models_numpy.py       # Pure NumPy reference implementation with analytical gradients
├── test_neural_models.py        # Automated unit test suite
├── REPORT.md                    # Complete lab report with mathematical proofs & answers
└── README.md                    # Repository documentation
```

---

## Running the Code

### 1. Run the PyTorch Experiments
```bash
python neural_models_experiment.py
```

### 2. Run the Pure NumPy Implementation
```bash
python neural_models_numpy.py
```

### 3. Run Unit Tests
```bash
python -m unittest test_neural_models.py
```

---

## Experimental Results Summary

### Activation Experiment Comparison (Task 4D)

| Hidden Activation | Final Loss | 4/4 Correct? | Early $\| \nabla_{\mathbf{W}^{(1)}} L \|_2$ |
| :--- | :---: | :---: | :---: |
| **Sigmoid** | 0.55750 | False | 0.003020 |
| **Tanh** | **0.00313** | **True** | **0.021343** |
| **ReLU** | 0.34679 | False | 0.052780 |

### Three-Class Extension (Task 5)
- **Predictions:** `[0, 1, 1, 2]` (100% Accuracy).
- **Logit Shift Invariance:** Adding $+100$ to all logits leaves softmax output unchanged ($< 3.1 \times 10^{-11}$ error).

For complete answers, derivations, and reflection analysis, see [REPORT.md](REPORT.md).
