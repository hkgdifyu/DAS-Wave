import unittest
from pathlib import Path

import torch

from benchmarks.protocol import PAPER
from das_wave import MODELS
from das_wave.cache import make_das_cache_class


class CoreTests(unittest.TestCase):
    def test_model_coverage(self):
        configs = Path(__file__).resolve().parents[1] / "sglang_backend" / "configs"
        self.assertEqual(set(MODELS), set(PAPER["models"]))
        self.assertEqual(set(MODELS), {p.stem for p in configs.glob("*.json")})

    def test_draft_reads_and_rollback(self):
        cache = make_das_cache_class(object)(
            n_prelude=0, n_core=1, n_coda=0, r_max=2, max_seq_len=3,
            n_kv_heads=1, head_dim=1, dtype=torch.float32, device="cpu")

        def write(slot, value):
            x = torch.full((1, 1, 1, 1), float(value))
            return [y.flatten().tolist() for y in cache.update(x, 10*x, slot)]

        write(0, 1)
        write(1, 2)
        cache.commit()
        cache.draft_mode = True
        self.assertEqual(write(0, 3), [[2, 3], [20, 30]])
        cache.clear_last_k_entries(1)
        cache.draft_mode = False
        self.assertEqual(write(0, 4), [[1, 4], [10, 40]])
        self.assertEqual(write(1, 5), [[2, 5], [20, 50]])
        self.assertEqual(cache.get_seq_length(), 2)
        with self.assertRaises(AssertionError):
            cache.clear_last_k_entries(3)


if __name__ == "__main__":
    unittest.main()
