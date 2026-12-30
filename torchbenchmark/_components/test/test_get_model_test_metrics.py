"""Unit tests for get_model_test_metrics in torchbenchmark.util.experiment.metrics.

No model or worker process is started: both kinds of model are autospecced
doubles and the measured latencies are fixed.
"""

import unittest
from unittest import mock

from torchbenchmark import ModelTask
from torchbenchmark._components._impl.workers.subprocess_worker import (
    SubprocessWorker,
)
from torchbenchmark.util.experiment import metrics
from torchbenchmark.util.model import BenchmarkModel

LATENCIES_MS = [10.0, 20.0]
BATCH_SIZE = 4
# batch_size * 1000 / latency in milliseconds
THROUGHPUTS = [400.0, 200.0]


def in_process_model() -> BenchmarkModel:
    model = mock.create_autospec(BenchmarkModel, instance=True)
    model.device = "cpu"
    model.batch_size = BATCH_SIZE
    return model


def isolated_model_task() -> ModelTask:
    # The model lives in the worker process, so the task only reaches its
    # attributes, batch_size included, through get_model_attribute().
    task = mock.create_autospec(ModelTask, instance=True, spec_set=True)
    task.worker = mock.create_autospec(SubprocessWorker, instance=True, spec_set=True)
    task.worker.proc_pid.return_value = 12345
    task.get_model_attribute.side_effect = {
        "device": "cpu",
        "batch_size": BATCH_SIZE,
    }.get
    return task


@mock.patch.object(metrics, "get_latencies", autospec=True, return_value=LATENCIES_MS)
class TestGetModelTestMetrics(unittest.TestCase):
    def test_throughputs_in_process_model(self, _get_latencies) -> None:
        result = metrics.get_model_test_metrics(
            in_process_model(), metrics=["throughputs"]
        )
        self.assertEqual(result.throughputs, THROUGHPUTS)

    def test_throughputs_isolated_model_task(self, _get_latencies) -> None:
        task = isolated_model_task()
        result = metrics.get_model_test_metrics(task, metrics=["throughputs"])
        self.assertEqual(result.throughputs, THROUGHPUTS)
        self.assertEqual(
            task.get_model_attribute.call_args_list,
            [mock.call("device"), mock.call("batch_size")],
        )

    def test_latencies_do_not_read_batch_size(self, _get_latencies) -> None:
        task = isolated_model_task()
        result = metrics.get_model_test_metrics(task, metrics=["latencies"])
        self.assertEqual(result.latencies, LATENCIES_MS)
        self.assertIsNone(result.throughputs)
        self.assertEqual(task.get_model_attribute.call_args_list, [mock.call("device")])


if __name__ == "__main__":
    unittest.main()
