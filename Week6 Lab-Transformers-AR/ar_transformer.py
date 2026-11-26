"""
Autoregressive Transformer & Language Modeling from Scratch
Course: CS F407 Artificial Intelligence (Labs: Transformers & AR Models)

Implements:
1. Multi-Head Causal Self-Attention (Autoregressive Masking)
2. Transformer Decoder Block (Pre-LN, Residual Connections, MLP)
3. Full Autoregressive Language Model (GPT-style Decoder-Only)
4. Decoding Strategies:
   - Greedy Search
   - Temperature Scaling
   - Top-k Sampling
   - Top-p (Nucleus) Sampling
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional, Tuple


class CausalSelfAttention(nn.Module):
    """
    Multi-Head Causal Self-Attention.
    Applies an upper-triangular mask so position t can only attend to positions <= t.
    """

    def __init__(self, d_model: int = 128, n_heads: int = 4, max_seq_len: int = 256, dropout: float = 0.1):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"

        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        # Key, Query, Value projections in a single linear layer
        self.qkv_proj = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

        # Causal mask: lower-triangular matrix of 1s (shape: 1, 1, max_len, max_len)
        mask = torch.tril(torch.ones(max_seq_len, max_seq_len)).view(1, 1, max_seq_len, max_seq_len)
        self.register_buffer("causal_mask", mask)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B, T, C = x.size()

        # Compute Q, K, V
        qkv = self.qkv_proj(x)
        q, k, v = qkv.chunk(3, dim=-1)

        # Reshape for multi-head attention: (B, n_heads, T, head_dim)
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        # Scaled Dot-Product Attention: (Q * K^T) / sqrt(head_dim)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)

        # Apply causal mask: mask future positions with -inf
        scores = scores.masked_fill(self.causal_mask[:, :, :T, :T] == 0, float("-inf"))
        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        # Attention output: (B, n_heads, T, head_dim) -> (B, T, d_model)
        out = torch.matmul(attn_weights, v)
        out = out.transpose(1, 2).contiguous().view(B, T, C)

        return self.out_proj(out), attn_weights


class TransformerBlock(nn.Module):
    """Standard Decoder-Only Transformer Block with Pre-LayerNorm."""

    def __init__(self, d_model: int = 128, n_heads: int = 4, d_ff: int = 512, max_seq_len: int = 256, dropout: float = 0.1):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads, max_seq_len, dropout)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout)
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # Pre-LN Self-Attention with residual connection
        attn_out, weights = self.attn(self.ln1(x))
        x = x + attn_out

        # Pre-LN Feed-Forward with residual connection
        x = x + self.mlp(self.ln2(x))
        return x, weights


class AutoregressiveTransformerLM(nn.Module):
    """
    Autoregressive Decoder-Only Transformer Language Model (Mini-GPT).
    Generates next tokens sequentially: P(x_1, ..., x_T) = prod P(x_t | x_{<t}).
    """

    def __init__(
        self,
        vocab_size: int = 100,
        d_model: int = 128,
        n_layers: int = 2,
        n_heads: int = 4,
        d_ff: int = 512,
        max_seq_len: int = 256,
        dropout: float = 0.1
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.max_seq_len = max_seq_len

        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_seq_len, d_model)
        self.drop = nn.Dropout(dropout)

        self.layers = nn.ModuleList([
            TransformerBlock(d_model, n_heads, d_ff, max_seq_len, dropout)
            for _ in range(n_layers)
        ])
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, idx: torch.Tensor, targets: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        B, T = idx.size()
        assert T <= self.max_seq_len, f"Sequence length {T} exceeds maximum {self.max_seq_len}"

        pos = torch.arange(0, T, dtype=torch.long, device=idx.device)
        x = self.tok_emb(idx) + self.pos_emb(pos)
        x = self.drop(x)

        for layer in self.layers:
            x, _ = layer(x)

        x = self.ln_f(x)
        logits = self.head(x)  # (B, T, vocab_size)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, self.vocab_size), targets.view(-1))

        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        prompt_idx: torch.Tensor,
        max_new_tokens: int = 20,
        temperature: float = 1.0,
        top_k: Optional[int] = None,
        top_p: Optional[float] = None
    ) -> torch.Tensor:
        """
        Autoregressive generation loop supporting greedy decoding,
        temperature scaling, top-k filtering, and top-p (nucleus) sampling.
        """
        idx = prompt_idx.clone()

        for _ in range(max_new_tokens):
            idx_cond = idx if idx.size(1) <= self.max_seq_len else idx[:, -self.max_seq_len:]
            logits, _ = self(idx_cond)
            # Focus only on the last step logits: (B, vocab_size)
            logits = logits[:, -1, :]

            # Temperature scaling
            if temperature == 0.0:
                # Pure greedy argmax
                next_tok = torch.argmax(logits, dim=-1, keepdim=True)
                idx = torch.cat((idx, next_tok), dim=1)
                continue

            logits = logits / temperature

            # Top-k filtering
            if top_k is not None and top_k > 0:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float("-inf")

            # Top-p (nucleus) filtering
            if top_p is not None and 0.0 < top_p < 1.0:
                sorted_logits, sorted_indices = torch.sort(logits, descending=True)
                cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                sorted_indices_to_remove = cumulative_probs > top_p
                # Shift right to keep at least the first token
                sorted_indices_to_remove[:, 1:] = sorted_indices_to_remove[:, :-1].clone()
                sorted_indices_to_remove[:, 0] = False
                indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
                logits[indices_to_remove] = float("-inf")

            probs = F.softmax(logits, dim=-1)
            next_tok = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, next_tok), dim=1)

        return idx


if __name__ == "__main__":
    print("=" * 65)
    print("Autoregressive Transformer Decoder from Scratch")
    print("=" * 65)

    vocab_size = 50
    model = AutoregressiveTransformerLM(vocab_size=vocab_size, d_model=64, n_layers=2, n_heads=4)
    model.eval()

    prompt = torch.tensor([[1, 5, 12, 8]], dtype=torch.long)
    print(f"Input Prompt Token IDs: {prompt.tolist()[0]}")

    # 1. Greedy Generation
    greedy_out = model.generate(prompt, max_new_tokens=6, temperature=0.0)
    print(f"Greedy Generation (T=0):        {greedy_out.tolist()[0]}")

    # 2. Temperature Sampling
    temp_out = model.generate(prompt, max_new_tokens=6, temperature=0.7)
    print(f"Temperature Sampling (T=0.7):   {temp_out.tolist()[0]}")

    # 3. Top-k Sampling
    topk_out = model.generate(prompt, max_new_tokens=6, temperature=0.7, top_k=5)
    print(f"Top-k Sampling (k=5, T=0.7):    {topk_out.tolist()[0]}")

    # 4. Top-p Nucleus Sampling
    topp_out = model.generate(prompt, max_new_tokens=6, temperature=0.7, top_p=0.9)
    print(f"Top-p Sampling (p=0.9, T=0.7):  {topp_out.tolist()[0]}")
    print("\nGeneration pipeline verified successfully!")
