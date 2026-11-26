# Autoregressive Models & Transformers: Comprehensive Guide

**Course:** CS F407 Artificial Intelligence  
**Laboratory & Lecture:** Autoregressive Models, Attention Mechanisms, and Transformers  
**Reference Course Repository:** [tirtharajdash/CS-F407-AI-AY2026-27-S1](https://github.com/tirtharajdash/CS-F407-AI-AY2026-27-S1)  

---

## 1. Probabilistic Formulation of Autoregressive Models

An **autoregressive model** factors the joint probability distribution of a sequence of tokens $\mathbf{x} = (x_1, x_2, \dots, x_T)$ into a product of conditional distributions via the chain rule of probability:

$$P(x_1, x_2, \dots, x_T) = \prod_{t=1}^T P(x_t \mid x_1, x_2, \dots, x_{t-1}) = \prod_{t=1}^T P(x_t \mid x_{<t})$$

### Training Objective: Maximum Likelihood
During training, the parameters $\theta$ of the model are optimized to minimize the negative log-likelihood (empirical cross-entropy loss):

$$\mathcal{L}(\theta) = - \sum_{t=1}^T \log P_\theta(x_t \mid x_{<t})$$

Because the entire ground-truth sequence is available during training, all conditional probabilities $P(x_t \mid x_{<t})$ can be computed in parallel in a single forward pass by applying a **causal attention mask**.

---

## 2. Core Transformer Mechanics

### Scaled Dot-Product Attention
Given query matrix $Q \in \mathbb{R}^{T \times d_k}$, key matrix $K \in \mathbb{R}^{T \times d_k}$, and value matrix $V \in \mathbb{R}^{T \times d_v}$:

$$\text{Attention}(Q, K, V) = \text{softmax}\left( \frac{QK^T}{\sqrt{d_k}} + M \right) V$$

Where:
- $\sqrt{d_k}$ is the scaling factor preventing large dot products from pushing softmax into regions with vanishing gradients.
- $M \in \mathbb{R}^{T \times T}$ is the attention mask.

### Causal (Masked) Attention
To enforce the autoregressive property during self-attention, token $t$ must not attend to future tokens $t' > t$:

$$M_{i, j} = \begin{cases} 0 & \text{if } j \le i \\ -\infty & \text{if } j > i \end{cases}$$

When passed through softmax, $e^{-\infty} = 0$, strictly preventing any information flow from future positions.

```
Causal Mask Matrix M:
[  0   -inf  -inf  -inf ]       Softmax(QK^T/sqrt(d) + M):
[  0     0   -inf  -inf ]  -->  [ 1.0   0.0   0.0   0.0 ]
[  0     0     0   -inf ]       [ 0.6   0.4   0.0   0.0 ]
[  0     0     0     0  ]       [ 0.3   0.2   0.5   0.0 ]
                                [ 0.2   0.1   0.3   0.4 ]
```

### Positional Encodings
Because pure self-attention is permutation-equivariant, positional information must be injected:
$$\mathbf{h}_t^{(0)} = \mathbf{e}_{x_t} + \mathbf{p}_t$$
Where $\mathbf{e}_{x_t}$ is the token embedding and $\mathbf{p}_t$ is either a learned positional embedding or sinusoidal encoding.

---

## 3. Comparison of Transformer Architectures

| Feature | Encoder-Only (e.g. BERT) | Decoder-Only (e.g. GPT) | Encoder-Decoder (e.g. T5, BART) |
| :--- | :--- | :--- | :--- |
| **Attention Type** | Full Bidirectional | Causal (Masked) | Bidirectional (Enc) + Causal & Cross (Dec) |
| **Information Flow** | Past & Future Context | Past Context Only | Enc: Full context; Dec: Autoregressive |
| **Primary Use Cases** | Classification, NER, Embeddings | Text Generation, Code Gen, Chatbots | Translation, Summarization |
| **Inference Mode** | Single forward pass | Sequential token-by-token loop | Sequential token-by-token loop |

---

## 4. Autoregressive Generation & Decoding Strategies

Given context $x_{<t}$, the model outputs unnormalized logits $\mathbf{z}_t \in \mathbb{R}^{|\mathcal{V}|}$.

### 1. Greedy Decoding
Selects the mode of the distribution at every step:
$$x_t = \arg\max_v z_{t, v}$$
- *Pros:* Deterministic, fast.
- *Cons:* Prone to repetitive loops, lacks creativity.

### 2. Temperature Scaling
Controls the sharpness of the probability distribution:
$$P(x_t = v) = \frac{e^{z_{t, v} / T}}{\sum_{j} e^{z_{t, j} / T}}$$
- $T \to 0$: Approaches greedy argmax.
- $T = 1$: Standard model probabilities.
- $T > 1$: Flattens distribution, increasing diversity.

### 3. Top-$k$ Filtering
Truncates the distribution to the $k$ most probable tokens:
$$V^{(k)} = \text{Top-}k(\mathbf{z}_t)$$
Tokens outside $V^{(k)}$ are set to $-\infty$ before softmax. Prevents sampling highly implausible tail tokens.

### 4. Top-$p$ (Nucleus) Sampling
Dynamically selects the smallest subset of tokens whose cumulative probability exceeds threshold $p \in (0, 1)$:
$$\sum_{v \in V^{(p)}} P(v \mid x_{<t}) \ge p$$
Adapts the candidate pool size dynamically based on the model's confidence.

---

## 5. Local LLM Serving with Ollama

Ollama packages quantized GGUF models (Mistral, LLaMA, Gemma) into an efficient local inference server.

### Setup & Execution
1. Install Ollama:
   ```bash
   # Linux / macOS:
   curl -fsSL https://ollama.com/install.sh | sh
   # Windows: Download installer from https://ollama.com/download/windows
   ```
2. Pull and run a model:
   ```bash
   ollama run mistral
   ```
3. Interface with LangChain:
   ```python
   from langchain_ollama.llms import OllamaLLM
   from langchain_core.prompts import ChatPromptTemplate

   model = OllamaLLM(model="mistral")
   prompt = ChatPromptTemplate.from_template("Question: {question}\nAnswer:")
   chain = prompt | model
   print(chain.invoke({"question": "What is self-attention?"}))
   ```
