# Autoregressive Models & Transformers

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-red.svg)](https://pytorch.org/)
[![HuggingFace](https://img.shields.io/badge/%F0%9F%A4%97-Transformers-yellow.svg)](https://huggingface.co/)
[![Course](https://img.shields.io/badge/CS--F407-Artificial%20Intelligence-orange.svg)](#)

This repository contains the complete laboratory implementations, theoretical derivations, interactive Jupyter notebooks, and test suites for **Autoregressive Models & Transformers** in **CS F407: Artificial Intelligence**.

---

## Repository Contents

- **Autoregressive Transformer from Scratch (`ar_transformer.py`):**
  - Scaled dot-product self-attention with causal upper-triangular masking.
  - Pre-LN Transformer decoder blocks with residual connections and GELU MLPs.
  - Autoregressive generation engine featuring:
    - Greedy Decoding
    - Temperature Scaling
    - Top-$k$ Truncation
    - Top-$p$ (Nucleus) Sampling
- **Hugging Face Suite (`transformers_suite.py`):**
  - **Encoder-Decoder:** Sequence-to-sequence translation with Google T5.
  - **Decoder-Only:** Next-token text generation with GPT-2.
  - **Encoder-Only:** Bidirectional sentiment classification with BERT.
- **Local LLMs with Ollama (`ollama_demo.py`):**
  - Local model serving with Ollama (`mistral`) and LangChain LCEL chaining.
- **Interactive Jupyter Notebook (`ar_transformers_lab.ipynb`):**
  - Visual walkthrough of attention weights, generation experiments, and architectural comparisons.
- **Comprehensive Guide (`THEORY_AND_GUIDE.md`):**
  - Mathematical foundations, causal attention proofs, decoding strategies, and scaling analysis.

---

## Quickstart

### 1. Run the Autoregressive Transformer
```bash
python ar_transformer.py
```

### 2. Run the Transformer Architecture Exploration
```bash
python transformers_suite.py
```

### 3. Run the Automated Tests
```bash
python -m unittest test_ar_models.py
```

---

## Theoretical Overview

An autoregressive language model computes joint sequence probabilities via the chain rule of probability:

$$P(x_1, x_2, \dots, x_T) = \prod_{t=1}^T P(x_t \mid x_{<t})$$

In self-attention, causality is enforced by masking future entries:

$$M_{i, j} = \begin{cases} 0 & \text{if } j \le i \\ -\infty & \text{if } j > i \end{cases}$$

For in-depth mathematical derivations and architecture analysis, see [THEORY_AND_GUIDE.md](THEORY_AND_GUIDE.md).
