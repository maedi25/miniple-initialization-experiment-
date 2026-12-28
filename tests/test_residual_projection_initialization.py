import math
import unittest

import torch

from model import MiniPLE, MiniPLEConfig


class ResidualProjectionInitializationTests(unittest.TestCase):
    def make_model(self, scale):
        cfg = MiniPLEConfig(
            vocab_size=64,
            max_seq_len=16,
            n_layers=2,
            d_model=64,
            d_ff=128,
            n_heads=4,
            n_kv_heads=2,
            head_dim=16,
            local_window=8,
            attention_pattern="GL",
            ple_dim=64,
            residual_init_scale=scale,
        )
        return MiniPLE(cfg), cfg

    def test_scale_sweep_changes_only_residual_output_initialization(self):
        for scale in (0.0, 0.5, 1.0, 2.0):
            with self.subTest(scale=scale):
                torch.manual_seed(1337)
                model, cfg = self.make_model(scale)
                expected_std = scale * 0.02 / math.sqrt(2 * cfg.n_layers)

                for block in model.blocks:
                    for weight in (block.attn.out_proj.weight, block.mlp.fc2.weight):
                        if scale == 0.0:
                            self.assertEqual(torch.count_nonzero(weight).item(), 0)
                            continue
                        self.assertGreater(torch.count_nonzero(weight).item(), 0)
                        self.assertAlmostEqual(
                            weight.std(unbiased=False).item(),
                            expected_std,
                            delta=expected_std * 0.25,
                        )

                ple_std = model.blocks[0].ple.out_proj.weight.std(unbiased=False).item()
                self.assertAlmostEqual(ple_std, 0.02, delta=0.006)

    def test_negative_or_nonfinite_scale_is_rejected(self):
        for scale in (-1.0, float("nan")):
            with self.subTest(scale=scale):
                with self.assertRaisesRegex(ValueError, "finite nonnegative"):
                    self.make_model(scale)


if __name__ == "__main__":
    unittest.main()
