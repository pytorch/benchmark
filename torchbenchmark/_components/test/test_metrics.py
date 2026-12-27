"""Unit tests for torchbenchmark.util.experiment.metrics."""

import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import psutil
import torch

from torchbenchmark.util.experiment.metrics import get_peak_memory


class TestGetPeakMemory(unittest.TestCase):
    def test_get_peak_memory_cpu_unit_conversion(self) -> None:
        with (
            patch.object(
                psutil,
                "virtual_memory",
                return_value=SimpleNamespace(total=100 * 10**9),
            ),
            patch.object(psutil, "Process") as mock_proc,
        ):
            mock_proc.return_value.memory_percent.return_value = 5.0
            cpu_peak_mem, device_id, gpu_peak_mem = get_peak_memory(
                lambda: None, device="cpu", metrics_needed=["cpu_peak_mem"]
            )

        self.assertAlmostEqual(cpu_peak_mem, 5.0, places=6)
        self.assertIsNone(device_id)
        self.assertIsNone(gpu_peak_mem)

    def test_get_peak_memory_cpu_matches_process_rss(self) -> None:
        cpu_peak_mem, device_id, gpu_peak_mem = get_peak_memory(
            lambda: None, device="cpu", metrics_needed=["cpu_peak_mem"]
        )
        rss_gb = psutil.Process(os.getpid()).memory_info().rss / 10**9
        total_gb = psutil.virtual_memory().total / 10**9

        self.assertGreaterEqual(cpu_peak_mem, 0.5 * rss_gb)
        self.assertLessEqual(cpu_peak_mem, 2.0 * rss_gb)
        self.assertLess(cpu_peak_mem, total_gb)
        self.assertIsNone(device_id)
        self.assertIsNone(gpu_peak_mem)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_get_peak_memory_cuda_path(self) -> None:
        with (
            patch.object(
                psutil,
                "virtual_memory",
                return_value=SimpleNamespace(total=100 * 10**9),
            ),
            patch.object(psutil, "Process") as mock_proc,
        ):
            mock_proc.return_value.memory_percent.return_value = 5.0
            cpu_peak_mem, device_id, gpu_peak_mem = get_peak_memory(
                lambda: None,
                device="cuda",
                metrics_needed=["cpu_peak_mem", "gpu_peak_mem"],
                metrics_gpu_backend="torch",
            )

        self.assertAlmostEqual(cpu_peak_mem, 5.0, places=6)
        self.assertEqual(device_id, torch.cuda.current_device())
        self.assertIsNotNone(gpu_peak_mem)
        self.assertGreaterEqual(gpu_peak_mem, 0.0)

    def test_get_peak_memory_empty_metrics_raises(self) -> None:
        with self.assertRaises(ValueError):
            get_peak_memory(lambda: None, device="cpu", metrics_needed=[])


if __name__ == "__main__":
    unittest.main()
