import unittest
from unittest.mock import patch

from torchbenchmark import ModelTask
from torchbenchmark.util.experiment.instantiator import inject_model_invoke


def count_calls(self):
    self.calls += 1


def count_calls_by_ten(self):
    self.calls += 10


class TestInjectInvoke(unittest.TestCase):
    def test_override_is_bound_to_worker_instance(self):
        details = dict(name="dummy", exists=True, _diagnostic_msg="", metadata={})
        with patch.object(ModelTask, "_maybe_import_model", return_value=details):
            task = ModelTask("dummy", timeout=30)
        task.worker.run("""
            class Model:
                def invoke(self):
                    raise AssertionError("original invoke called")

            original = Model.invoke
            model = Model()
            model.calls = 0
            maybe_sync = lambda: None
            """)
        inject_model_invoke(task, count_calls)
        task.invoke()
        task.invoke()
        self.assertEqual(task.get_model_attribute("calls"), 2)
        task.replace_invoke(
            module_name=count_calls_by_ten.__module__,
            func_name=count_calls_by_ten.__name__,
        )
        task.invoke()
        self.assertEqual(task.get_model_attribute("calls"), 12)
        self.assertTrue(task.worker.load_stmt("Model.invoke is original"))
