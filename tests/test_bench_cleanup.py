import os
from unittest import TestCase
from unittest.mock import Mock, patch

import torch

from kernelkit.bench import _bench_kineto, bench_by_cuda_events


class BenchCleanupTest(TestCase):
    def test_kineto_restores_environment_and_range_on_failure(self):
        for level in (None, "3"):
            with self.subTest(level=level), patch.dict(os.environ):
                if level is None:
                    os.environ.pop("KINETO_LOG_LEVEL", None)
                else:
                    os.environ["KINETO_LOG_LEVEL"] = level
                kernel = Mock(side_effect=[None, RuntimeError("kernel failed")])
                with patch("kernelkit.bench.is_using_profiling_tools", return_value=True), \
                     patch.object(torch.cuda.nvtx, "range_push") as push, \
                     patch.object(torch.cuda.nvtx, "range_pop") as pop:
                    with self.assertRaisesRegex(RuntimeError, "kernel failed"):
                        _bench_kineto(kernel, num_tests=1, flush_l2=False)
                self.assertEqual(os.environ.get("KINETO_LOG_LEVEL"), level)
                push.assert_called_once_with("profile_target")
                pop.assert_called_once_with()

    def test_cuda_event_range_closes_on_failure(self):
        kernel = Mock(side_effect=RuntimeError("kernel failed"))
        with patch("kernelkit.platform.assert_current_platform"), \
             patch.object(torch, "empty"), patch.object(torch.cuda, "Event"), \
             patch.object(torch.cuda, "synchronize"), \
             patch.object(torch.cuda.nvtx, "range_push") as push, \
             patch.object(torch.cuda.nvtx, "range_pop") as pop:
            with self.assertRaisesRegex(RuntimeError, "kernel failed"):
                bench_by_cuda_events(kernel, num_warmups_each=0, num_runs_each=1)
        push.assert_called_once_with("profile_target")
        pop.assert_called_once_with()
