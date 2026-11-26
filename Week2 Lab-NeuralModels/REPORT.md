# Laboratory Report – Neural Models: Learning, Depth, Activations, and Output Layers

**Course:** CS F407: Artificial Intelligence  
**Laboratory Exercise:** Neural Models  
**Scenario:** Redundant Safety Sensors (XOR Decision Problem)  

---

## Task 1 – Understand the Problem Before Coding

### 1. Input Space, Output Space, and Dataset Specification
- **Input Space $\mathcal{X}$:** $\mathcal{X} = \{0, 1\}^2 \subset \mathbb{R}^2$ representing the operational status of two redundant binary safety sensors $(x_1, x_2)$.
- **Output Space $\mathcal{Y}$:** $\mathcal{Y} = \{0, 1\}$ representing disagreement warning status $y \in \{0, 1\}$ (where $1$ denotes a fault/warning condition).
- **Labelled Dataset:**
  $$\mathcal{D} = \{ ((0, 0), 0), ((0, 1), 1), ((1, 0), 1), ((1, 1), 0) \}$$

### 2. Geometric Representation
Plotting the four points in the $x_1 - x_2$ feature plane:

```
  x2 ^
     |
 1.0 +   (0, 1) [Class 1]       (1, 1) [Class 0]
     |         ●                       ○
     |
     |
 0.0 +   (0, 0) [Class 0]       (1, 0) [Class 1]
     |         ○                       ●
     +----------------------------------------->
    0.0                             1.0        x1
```
*Legend: `●` = Warning Active ($y=1$), `○` = Warning Inactive ($y=0$)*

### 3. Explanation of Linear Inseparability
A linear decision boundary in $\mathbb{R}^2$ is defined by a single hyper-plane (straight line) $\mathbf{w}^T \mathbf{x} + b = 0$. The two active points $(0, 1)$ and $(1, 0)$ lie along one diagonal, while the inactive points $(0, 0)$ and $(1, 1)$ lie along the opposite diagonal. No single straight line can partition $\mathbb{R}^2$ such that the two diagonally opposite pairs of vertices lie on opposite half-spaces simultaneously.

### 4. Prediction for a Single Affine Transformation + Sigmoid Output
If a model consists only of a single affine map $\hat{y} = \sigma(\mathbf{w}^T \mathbf{x} + b)$, it can only produce planar sigmoid contours with a straight decision boundary where $\sigma(\mathbf{w}^T \mathbf{x} + b) = 0.5$. Because the XOR problem is non-linearly separable, gradient descent will reach a degenerate stationary point:
- The model will either predict a constant probability $\hat{y} \approx 0.5$ for all inputs, or
- It will classify at most 3 out of the 4 points correctly (maximum accuracy 75%), with a minimum binary cross-entropy loss of $-\ln(0.5) \approx 0.69315$.

---

## Task 2 – Design the Intelligent Agent

### Baseline Architecture Specification
- **Input Layer:** $D_{in} = 2$ ($x_1, x_2$).
- **Hidden Layer:** $H = 2$ hidden units with affine map $\mathbf{a}^{(1)} = \mathbf{W}^{(1)}\mathbf{x} + \mathbf{b}^{(1)}$ followed by a nonlinear activation function $\mathbf{h}^{(1)} = f(\mathbf{a}^{(1)})$.
- **Output Layer:** $D_{out} = 1$ computing a single scalar logit $z = \mathbf{W}^{(2)}\mathbf{h}^{(1)} + b^{(2)}$.
- **Loss Function:** Binary Cross-Entropy with Logits (`nn.BCEWithLogitsLoss`).
- **Optimization:** First-order gradient-based optimization (Stochastic Gradient Descent / Adam).

### Theoretical & Engineering Answers

#### 1. Why is the hidden nonlinearity scientifically necessary here?
If the hidden layer activation is linear (affine) $f(\mathbf{a}) = \mathbf{a}$, the end-to-end network composition collapses into:
$$z = \mathbf{W}^{(2)}(\mathbf{W}^{(1)}\mathbf{x} + \mathbf{b}^{(1)}) + b^{(2)} = (\mathbf{W}^{(2)}\mathbf{W}^{(1)})\mathbf{x} + (\mathbf{W}^{(2)}\mathbf{b}^{(1)} + b^{(2)}) = \mathbf{W}'\mathbf{x} + b'$$
A multi-layer stack of purely affine operations has the exact same representational power as a single affine transformation. Adding depth without nonlinearity cannot increase the model's capacity to represent non-convex or non-linearly separable decision boundaries. A nonlinear activation folds/warps the input coordinate space into a latent feature space $\mathbb{R}^2$ where the classes become linearly separable.

#### 2. Why is sigmoid plus binary cross-entropy a sensible engineering pairing?
1. **Probabilistic Interpretation:** Sigmoid maps any unconstrained logit $z \in (-\infty, \infty)$ into a valid Bernoulli parameter $\hat{p} = \sigma(z) \in (0, 1)$.
2. **Numerical Gradient Stability:** Under Binary Cross-Entropy, the loss for an individual sample is:
   $$\ell(z, y) = - y \ln \sigma(z) - (1 - y) \ln (1 - \sigma(z))$$
   Taking the derivative with respect to the pre-activation logit $z$ yields:
   $$\frac{\partial \ell}{\partial z} = \sigma(z) - y = \hat{p} - y$$
   The derivative is linear in the prediction error! The $\sigma'(z) = \sigma(z)(1-\sigma(z))$ term in the chain rule cancels exactly with the denominator from the logarithm derivative. This prevents gradient vanishing when a prediction is confident and wrong, ensuring strong learning signals throughout training. Combining this into `BCEWithLogitsLoss` applies the log-sum-exp trick, eliminating numerical underflow/overflow.

#### 3. Criteria for Successful Learning
1. **Loss Criterion:** Final loss $L < 0.05$ (approaching zero).
2. **Classification Accuracy:** $4 / 4$ thresholded predictions ($\hat{y}_i = \mathbb{I}[\sigma(z_i) \ge 0.5]$) exactly match ground truth labels $y_i$.
3. **Gradient Non-zero-ness:** Parameter gradients $\nabla_{\mathbf{W}} L \neq \mathbf{0}$, verifying that backpropagation propagates active learning signals without vanishing or dead units.

---

## Task 3 – Implementation & Inspection

### Checkpoint: LLM Prompt and Engineering Modifications
- **Prompt Used:**
  > *"Generate minimal PyTorch code for a 2-2-1 neural network to solve the XOR dataset: inputs [[0,0],[0,1],[1,0],[1,1]], labels [[0],[1],[1],[0]]. Use BCEWithLogitsLoss, random weight initialization, full-batch CPU training for 5000 steps, report initial and final loss, all 4 predicted probabilities and thresholded predictions, and print the first-layer weight gradient tensor after backward(). Set seed 42."*
- **Two Engineering Adjustments Made Before Execution:**
  1. **Logit Output Isolation:** Separated the model output into raw logits rather than applying an explicit `nn.Sigmoid()` within the model architecture, ensuring clean integration with `nn.BCEWithLogitsLoss`.
  2. **Gradient Inspection Hook:** Added explicit extraction of `model[0].weight.grad` before `optimizer.step()` to enable quantitative gradient norm inspection for Task 4B & 4D.


---

## Task 4 – Execute, Test, and Diagnose

### Part A – Basic Learning Check
- **Initial Loss:** `0.75629`
- **Final Loss (after 6,000 steps, lr=0.2):** `0.00313`
- **Final Output Probabilities:**
  - $x = (0, 0) \to \hat{p} = 0.0023 \approx 0$
  - $x = (0, 1) \to \hat{p} = 0.9959 \approx 1$
  - $x = (1, 0) \to \hat{p} = 0.9959 \approx 1$
  - $x = (1, 1) \to \hat{p} = 0.0020 \approx 0$
- **Thresholded Predictions ($\hat{y} = \mathbb{I}[\hat{p} \ge 0.5]$):** `[0, 1, 1, 0]`
- **Verification:** All 4/4 examples are classified correctly with high confidence.

### Part B – Backpropagation & Gradient Check
- **Parameter Gradient Tensor $\nabla_{\mathbf{W}^{(1)}} L$:**
  ```python
  tensor([[ 0.0003, -0.0003],
          [ 0.0003, -0.0002]])
  ```
- **Interpretation of `parameter.grad`:**  
  `model[0].weight.grad` represents the analytical partial derivative $\frac{\partial L}{\partial \mathbf{W}^{(1)}}$. It specifies the direction of steepest increase in loss with respect to each first-layer weight.
- **Why Mean Loss equals Average of Example-Wise Gradients:**  
  Since the scalar loss is defined as an empirical mean over the $N=4$ samples:
  $$L(\mathbf{W}) = \frac{1}{N} \sum_{i=1}^N \ell_i(f(\mathbf{x}_i; \mathbf{W}), y_i)$$
  By linearity of the differentiation operator:
  $$\nabla_{\mathbf{W}^{(1)}} L = \nabla_{\mathbf{W}^{(1)}} \left( \frac{1}{N} \sum_{i=1}^N \ell_i \right) = \frac{1}{N} \sum_{i=1}^N \nabla_{\mathbf{W}^{(1)}} \ell_i$$
  The batch gradient is mathematically the arithmetic average of individual per-example gradients.

### Part C – Symmetry Breaking Experiment
- **Setup:** All weights and biases initialized to exactly $0.0$.
- **Observed Behavior:**
  - Initial Loss: $0.69315$ ($-\ln(0.5)$).
  - Final Loss after training: $0.69315$.
  - 4/4 Correct?: False.
  - Weight matrix $\mathbf{W}^{(1)}$ across all steps remained:
    $$\mathbf{W}^{(1)} = \begin{bmatrix} 0.0 & 0.0 \\ 0.0 & 0.0 \end{bmatrix}$$
- **Mathematical Explanation:**  
  When incoming and outgoing weights are zero, both hidden units compute identical activations $h_1^{(1)} = h_2^{(1)} = f(0)$. Furthermore, because outgoing weights $W^{(2)}$ are identical, both hidden units receive the exact same backpropagated error $\delta_1 = \delta_2$. Consequently, $\frac{\partial L}{\partial W^{(1)}_{1, j}} = \frac{\partial L}{\partial W^{(1)}_{2, j}}$ for all inputs. The hidden units are trapped in an invariant symmetric subspace; neither unit can differentiate to learn a distinct feature, preventing the network from solving XOR.

### Part D – Activation Function Comparison Table

| Hidden Activation | Final Loss | 4/4 Correct? | Early $\| \nabla_{\mathbf{W}^{(1)}} L \|_2$ (Step 10) |
| :--- | :---: | :---: | :---: |
| **Sigmoid** | 0.55750 | False | 0.003020 |
| **Tanh** | **0.00313** | **True** | **0.021343** |
| **ReLU** | 0.34679 | False | 0.052780 |

#### Interpretation of Observed Differences
- **Sigmoid:** Has a derivative bounded by $\sigma'(z) \le 0.25$. The early gradient norm ($0.00302$) is roughly an order of magnitude smaller than Tanh, leading to slow escape from the initial plateau when using standard SGD.
- **Tanh:** Is zero-centered with maximum derivative $1.0$ at $z=0$. It provides strong, well-balanced bidirectional gradients ($0.02134$), leading to robust and clean convergence ($L = 0.00313$, 4/4 correct).
- **ReLU:** Has large gradient magnitude on active units ($0.05278$), but in a minimal 2-unit hidden layer, when an inactive unit has pre-activation $z \le 0$, its gradient is permanently zero (the "dying ReLU" problem). With only 2 hidden units, losing even one unit prevents representation of XOR.

---

## Task 5 – Three-Class Extension

### Multiclass Formulation
- **Class 0:** $(0, 0)$ [both sensors inactive]
- **Class 1:** $(0, 1)$ or $(1, 0)$ [sensors disagree]
- **Class 2:** $(1, 1)$ [both sensors active]

### Predictions Before Execution
1. **Shape of Final Weight Matrix:** $3 \times 4$ (in PyTorch `Linear(4, 3)` weight shape is `(out_features, in_features)` = `(3, 4)`).
2. **Number of Logits per Example:** 3 logits per sample ($z_0, z_1, z_2$).
3. **Why Softmax Probabilities Sum to One:**  
   $$p_k = \frac{e^{z_k}}{\sum_{j=0}^2 e^{z_j}} \implies \sum_{k=0}^2 p_k = \frac{\sum_{k=0}^2 e^{z_k}}{\sum_{j=0}^2 e^{z_j}} = 1.0$$
4. **Why Logit Gradient is $p - y$:**  
   For cross-entropy loss $\ell = -\sum_k y_k \ln p_k$ with one-hot label $y$, differentiating through the softmax gives $\frac{\partial \ell}{\partial z_i} = p_i - y_i$.

### Validation Results
- **Final Cross-Entropy Loss:** `0.00000`
- **Predicted Classes:** `[0, 1, 1, 2]` (100% correct).
- **Softmax Probability Vectors:**
  - $(0, 0) \to [1.000, 0.000, 0.000]$ (Sum = $1.0$)
  - $(0, 1) \to [0.000, 1.000, 0.000]$ (Sum = $1.0$)
  - $(1, 0) \to [0.000, 1.000, 0.000]$ (Sum = $1.0$)
  - $(1, 1) \to [0.000, 0.000, 1.000]$ (Sum = $1.0$)

### Diagnostic: Numerical Stability & Logit Shift Invariance
Adding $+100$ to all logits before softmax:
$$p_k' = \frac{e^{z_k + 100}}{\sum_j e^{z_j + 100}} = \frac{e^{100} e^{z_k}}{e^{100} \sum_j e^{z_j}} = p_k$$
- **Max absolute probability difference:** $3.09 \times 10^{-11}$ (identically zero within 64-bit IEEE floating-point precision).
- **Why Stable Implementations Subtract $\max(z)$:** Exponentiating large positive logits (e.g., $e^{1000}$) triggers floating-point overflow (`inf`), which results in `inf / inf = NaN`. Subtracting $c = \max_j z_j$ guarantees that the maximum exponent is $e^0 = 1$, strictly preventing overflow while preserving exact probabilities.

---

## Reflection Questions

### 1. What did the XOR experiment demonstrate about the difference between depth and nonlinearity?
Composing multiple linear layers without nonlinearity simply results in another linear layer ($W_2(W_1 x + b_1) + b_2 = W' x + b'$). Depth without nonlinearity adds redundant parameters but zero expressiveness. Nonlinearity is what distorts the metric space to make disjoint clusters linearly separable.

### 2. In your successful run, what evidence showed that backpropagation supplied a useful learning signal rather than merely a nonzero gradient?
The loss steadily decreased from $0.756$ to $0.003$, probabilities converged toward definitive values ($>0.99$ and $<0.003$), and gradients decayed gracefully to near-zero as the optimal parameters were reached.

### 3. Why did identical/zero weight initialisation prevent the two hidden units from learning distinct features?
Both hidden units received identical inputs, computed identical activations, and received identical gradients at every optimization step. This exact mathematical symmetry cannot be broken by gradient descent, reducing the effective hidden capacity to 1 unit.

### 4. How did changing the hidden activation affect the gradient you observed? Distinguish the scientific explanation from the engineering observation.
- **Scientific:** The chain rule scales the gradient by $f'(z)$. Sigmoid saturates at $0.25$, Tanh provides zero-centered gradients up to $1.0$, and active ReLU transmits a unit gradient of $1.0$.
- **Engineering:** In small networks, Tanh converged fastest and most reliably. ReLU suffered from dead unit failure when initialized with a small capacity, and Sigmoid exhibited slow initial progress due to gradient attenuation.

### 5. Why must the output layer and loss be selected together according to the task?
The output layer represents the parameters of a conditional probability distribution, and the loss function must represent the corresponding negative log-likelihood. Matching them ensures statistical consistency and cancels out saturating non-linearities in the logit gradient ($\hat{p} - y$).

### 6. Give one example where the LLM improved your engineering productivity and one example where human verification was essential.
- **Productivity:** Generating clean boilerplate code for the training loop, loss selection, and diagnostic printing.
- **Human Verification:** Catching and correcting redundant sigmoid activations inside the forward pass when paired with `BCEWithLogitsLoss`.

### 7. Which tests in this laboratory would you keep if the model were scaled up, and which would become too expensive?
- **Keep:** Tracking scalar loss curves, classification accuracy on validation sets, monitoring overall gradient norms to prevent vanishing/exploding gradients, and testing on mini-batches.
- **Too Expensive:** Inspecting full parameter gradient matrices per step, full-batch exact gradient descent, and exhaustive analytical Hessian computations.
