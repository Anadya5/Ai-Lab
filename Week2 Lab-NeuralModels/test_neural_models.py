import unittest
import torch
from neural_models_experiment import run_xor_baseline, run_three_class_extension


class TestNeuralModels(unittest.TestCase):
    def test_xor_learning_tanh(self):
        result = run_xor_baseline(activation_name="tanh", lr=0.2, steps=6000, seed=42)
        self.assertTrue(result["all_correct"])
        self.assertLess(result["final_loss"], 0.05)
        self.assertEqual(len(result["final_probs"]), 4)

    def test_symmetry_breaking_failure(self):
        result = run_xor_baseline(activation_name="tanh", init_zero=True, steps=100)
        self.assertFalse(result["all_correct"])
        self.assertAlmostEqual(result["final_loss"], 0.69315, places=3)

    def test_three_class_extension(self):
        result = run_three_class_extension()
        self.assertTrue(result["all_correct"])
        self.assertLess(result["final_loss"], 0.01)
        for s in result["sum_probs"]:
            self.assertAlmostEqual(s, 1.0, places=5)
        # Shift invariance diagnostic: adding 100 to logits leaves probs unchanged
        self.assertLess(result["shift_max_diff"], 1e-6)


if __name__ == "__main__":
    unittest.main()
