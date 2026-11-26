"""
Laboratory - Neural Models: Learning, Depth, Activations, and Output Layers
Course: CS F407 Artificial Intelligence

Executes all parts of the lab:
- Task 3 & 4A: Baseline 2-2-1 XOR Network with BCEWithLogitsLoss
- Task 4B: Backpropagation gradient check and mathematical verification
- Task 4C: Symmetry breaking experiment (zero weight initialization)
- Task 4D: Hidden activation comparison (Sigmoid vs Tanh vs ReLU)
- Task 5: 3-Class multiclass extension with Softmax and CrossEntropyLoss
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np


def run_xor_baseline(activation_name="sigmoid", init_zero=False, seed=42, lr=0.1, steps=5000):
    torch.manual_seed(seed)
    np.random.seed(seed)

    # 4 XOR training examples
    X = torch.tensor([[0.0, 0.0],
                      [0.0, 1.0],
                      [1.0, 0.0],
                      [1.0, 1.0]], dtype=torch.float32)
    y = torch.tensor([[0.0], [1.0], [1.0], [0.0]], dtype=torch.float32)

    # Activation selection
    if activation_name.lower() == "sigmoid":
        act_fn = nn.Sigmoid()
    elif activation_name.lower() == "tanh":
        act_fn = nn.Tanh()
    elif activation_name.lower() == "relu":
        act_fn = nn.ReLU()
    else:
        raise ValueError(f"Unknown activation: {activation_name}")

    # Model architecture: 2 -> 2 -> 1
    model = nn.Sequential(
        nn.Linear(2, 2),
        act_fn,
        nn.Linear(2, 1)
    )

    if init_zero:
        for param in model.parameters():
            nn.init.constant_(param, 0.0)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.SGD(model.parameters(), lr=lr)

    initial_loss = None
    early_grad_norm = None
    first_layer_weights_history = []

    for step in range(steps):
        optimizer.zero_grad()
        logits = model(X)
        loss = criterion(logits, y)

        if step == 0:
            initial_loss = loss.item()

        loss.backward()

        # Capture early gradient norm at step 10
        if step == 10:
            grad_w1 = model[0].weight.grad
            early_grad_norm = torch.norm(grad_w1, p=2).item()

        if step < 5 or step == steps - 1:
            first_layer_weights_history.append((step, model[0].weight.detach().clone()))

        optimizer.step()

    final_loss = loss.item()
    with torch.no_grad():
        final_logits = model(X)
        final_probs = torch.sigmoid(final_logits)
        preds = (final_probs >= 0.5).float()
        all_correct = bool(torch.equal(preds, y))

    return {
        "activation": activation_name,
        "init_zero": init_zero,
        "initial_loss": initial_loss,
        "final_loss": final_loss,
        "final_probs": final_probs.numpy().flatten(),
        "preds": preds.numpy().flatten(),
        "all_correct": all_correct,
        "early_grad_norm": early_grad_norm,
        "model": model,
        "w1_grad": model[0].weight.grad.clone() if model[0].weight.grad is not None else None,
        "weights_history": first_layer_weights_history
    }


def run_three_class_extension(seed=42, lr=0.1, steps=5000):
    torch.manual_seed(seed)
    np.random.seed(seed)

    # Inputs and 3-class targets:
    # Class 0: (0,0) - both inactive
    # Class 1: (0,1), (1,0) - sensors disagree
    # Class 2: (1,1) - both active
    X = torch.tensor([[0.0, 0.0],
                      [0.0, 1.0],
                      [1.0, 0.0],
                      [1.0, 1.0]], dtype=torch.float32)
    y = torch.tensor([0, 1, 1, 2], dtype=torch.long)

    # 2 -> 4 -> 3 architecture for clean representation of 3 classes
    model = nn.Sequential(
        nn.Linear(2, 4),
        nn.Tanh(),
        nn.Linear(4, 3)
    )

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.05)

    for step in range(steps):
        optimizer.zero_grad()
        logits = model(X)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()

    with torch.no_grad():
        final_logits = model(X)
        softmax_probs = torch.softmax(final_logits, dim=-1)
        preds = torch.argmax(softmax_probs, dim=-1)
        all_correct = bool(torch.equal(preds, y))

        # Diagnostic: Logit shift invariance (add 100 to all logits)
        shifted_logits = final_logits + 100.0
        shifted_probs = torch.softmax(shifted_logits, dim=-1)
        max_diff = torch.max(torch.abs(softmax_probs - shifted_probs)).item()

    return {
        "final_loss": loss.item(),
        "final_logits": final_logits.numpy(),
        "softmax_probs": softmax_probs.numpy(),
        "preds": preds.numpy(),
        "all_correct": all_correct,
        "sum_probs": torch.sum(softmax_probs, dim=-1).numpy(),
        "shift_max_diff": max_diff,
        "w_out_shape": model[2].weight.shape
    }


if __name__ == "__main__":
    print("=" * 70)
    print("TASK 4 PART A & B: BASELINE XOR LEARNING & BACKPROP CHECK")
    print("=" * 70)
    res_base = run_xor_baseline(activation_name="tanh", lr=0.2, steps=6000)
    print(f"Initial Loss: {res_base['initial_loss']:.5f}")
    print(f"Final Loss:   {res_base['final_loss']:.5f}")
    print(f"Predicted Probs: {np.round(res_base['final_probs'], 4)}")
    print(f"Thresholded Predictions: {res_base['preds'].astype(int)}")
    print(f"4/4 Correct?: {res_base['all_correct']}")
    print(f"First-layer Weight Gradient (dL/dW1):\n{res_base['w1_grad']}")

    print("\n" + "=" * 70)
    print("TASK 4 PART C: SYMMETRY EXPERIMENT (ZERO INITIALIZATION)")
    print("=" * 70)
    res_symm = run_xor_baseline(activation_name="tanh", init_zero=True, steps=100)
    print(f"Final Loss with Zero-Init: {res_symm['final_loss']:.5f}")
    print(f"4/4 Correct?: {res_symm['all_correct']}")
    print("Weight matrix W^(1) across steps:")
    for step, w in res_symm['weights_history']:
        print(f"Step {step:2d} W^(1):\n{w.numpy()}")

    print("\n" + "=" * 70)
    print("TASK 4 PART D: ACTIVATION EXPERIMENT (SIGMOID vs TANH vs RELU)")
    print("=" * 70)
    activations = ["sigmoid", "tanh", "relu"]
    results_act = {}
    print(f"{'Hidden activation':<18} | {'Final loss':<12} | {'4/4 correct?':<12} | {'Early ||dL/dW1||_2':<20}")
    print("-" * 70)
    for act in activations:
        # Use tuned lr/steps to test convergence fairly
        res = run_xor_baseline(activation_name=act, lr=0.2, steps=6000, seed=42)
        results_act[act] = res
        print(f"{act.capitalize():<18} | {res['final_loss']:<12.5f} | {str(res['all_correct']):<12} | {res['early_grad_norm']:<20.6f}")

    print("\n" + "=" * 70)
    print("TASK 5: THREE-CLASS EXTENSION")
    print("=" * 70)
    res_3c = run_three_class_extension()
    print(f"Final Weight Matrix Shape: {res_3c['w_out_shape']}")
    print(f"Final Loss: {res_3c['final_loss']:.5f}")
    print(f"Predictions: {res_3c['preds']} (Target: [0, 1, 1, 2])")
    print(f"All Correct?: {res_3c['all_correct']}")
    print(f"Softmax Probabilities:\n{np.round(res_3c['softmax_probs'], 4)}")
    print(f"Row Sums of Softmax Probs: {res_3c['sum_probs']}")
    print(f"Max difference after adding +100 to logits: {res_3c['shift_max_diff']:.2e}")
