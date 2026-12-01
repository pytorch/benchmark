"""Small smoke tests for concurrent CPU model training."""

import argparse
import json
import tempfile
import unittest
from pathlib import Path

from .run import _worker_counts, run


class MultiModelTrainTests(unittest.TestCase):
    def test_worker_counts(self):
        self.assertEqual(_worker_counts("1,2,4"), [1, 2, 4])
        for value in ("2,4", "1,1", "1,0", "1,nope"):
            with self.subTest(value=value):
                with self.assertRaises(argparse.ArgumentTypeError):
                    _worker_counts(value)

    def test_end_to_end(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "metrics.json"
            result = run([
                "--models", "2", "--steps", "2", "--workers", "1,2",
                "--size", "16", "--batch-size", "4",
                "--data-batches", "2", "--repeats", "1",
                "--output", str(output),
            ])
            self.assertEqual(json.loads(output.read_text())["name"],
                             "multi_model_train")
            for workers in (1, 2):
                self.assertGreater(result["metrics"][f"workers_{workers}_seconds"], 0)
                self.assertGreater(result["metrics"][f"workers_{workers}_steps_per_second"], 0)
            self.assertAlmostEqual(result["metrics"]["workers_1_speedup"], 1.0)


if __name__ == "__main__":
    unittest.main()
