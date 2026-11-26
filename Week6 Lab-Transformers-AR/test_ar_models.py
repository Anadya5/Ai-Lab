import unittest
import torch
from ar_transformer import AutoregressiveTransformerLM, CausalSelfAttention


class TestARTransformer(unittest.TestCase):
    def setUp(self):
        self.vocab_size = 50
        self.max_seq_len = 32
        self.d_model = 64
        self.model = AutoregressiveTransformerLM(
            vocab_size=self.vocab_size,
            d_model=self.d_model,
            n_layers=2,
            n_heads=4,
            max_seq_len=self.max_seq_len
        )
        self.model.eval()

    def test_causal_mask_structure(self):
        attn = CausalSelfAttention(d_model=64, n_heads=4, max_seq_len=8)
        mask = attn.causal_mask[0, 0, :4, :4]
        # Should be lower triangular matrix of ones
        expected = torch.tril(torch.ones(4, 4))
        self.assertTrue(torch.equal(mask, expected))

    def test_forward_output_shape(self):
        idx = torch.randint(0, self.vocab_size, (2, 8))
        logits, loss = self.model(idx)
        self.assertEqual(logits.shape, (2, 8, self.vocab_size))
        self.assertIsNone(loss)

    def test_loss_computation(self):
        idx = torch.randint(0, self.vocab_size, (2, 8))
        targets = torch.randint(0, self.vocab_size, (2, 8))
        logits, loss = self.model(idx, targets=targets)
        self.assertIsNotNone(loss)
        self.assertGreater(loss.item(), 0.0)

    def test_greedy_generation(self):
        prompt = torch.tensor([[1, 2, 3]])
        out = self.model.generate(prompt, max_new_tokens=5, temperature=0.0)
        self.assertEqual(out.shape, (1, 8))
        # Ensure prefix remains unchanged
        self.assertTrue(torch.equal(out[:, :3], prompt))

    def test_sampling_modes(self):
        prompt = torch.tensor([[1, 2, 3]])
        # Test Top-k
        out_topk = self.model.generate(prompt, max_new_tokens=4, temperature=0.7, top_k=5)
        self.assertEqual(out_topk.shape, (1, 7))
        # Test Top-p
        out_topp = self.model.generate(prompt, max_new_tokens=4, temperature=0.7, top_p=0.9)
        self.assertEqual(out_topp.shape, (1, 7))


if __name__ == "__main__":
    unittest.main()
