"""`HostSeqLensMax` must give `DsaGraphVariants.select` the device
choice without waiting for work queued after the seq_lens gather."""

import unittest
from types import SimpleNamespace

import torch

from sglang.srt.managers.overlap_utils_hip import HostSeqLensMax
from sglang.srt.utils import is_hip
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=20, suite="base-b-test-1-gpu-small-amd-mi35x")


@unittest.skipUnless(is_hip() and torch.cuda.is_available(), "needs a ROCm GPU")
class TestSpecHostSeqLensMax(CustomTestCase):
    def test_matches_device_max_and_select(self):
        from sglang.srt.layers.attention.graph_variants import DsaGraphVariants

        variants = DsaGraphVariants(index_topk=2048)
        g = torch.Generator().manual_seed(0)
        for step, (lo, hi) in enumerate(
            [(10, 900), (1500, 2048), (1500, 2049), (3000, 9000), (2048, 2048)]
        ):
            rows = 1 + step * 5
            seq_lens = torch.randint(lo, hi + 1, (rows,), generator=g).cuda()
            hint = HostSeqLensMax(seq_lens)
            torch.cuda._sleep(20_000_000)  # the draft forward queued after the copy
            self.assertEqual(hint.get(), int(seq_lens.max()))
            fb = SimpleNamespace(
                seq_lens_cpu=None, dsa_seq_lens_max=hint, seq_lens=seq_lens
            )
            ref = SimpleNamespace(seq_lens_cpu=None, seq_lens=seq_lens)
            self.assertEqual(variants.select(fb), variants.select(ref))
            torch.cuda.synchronize()

    def test_outstanding_batches_keep_their_own_maximum(self):
        sparse = HostSeqLensMax(torch.tensor([2049], device="cuda"))
        dense = HostSeqLensMax(torch.tensor([2048], device="cuda"))
        self.assertEqual(dense.get(), 2048)
        self.assertEqual(sparse.get(), 2049)

    def test_only_publish_for_a_graph_selector_that_needs_the_max(self):
        from sglang.srt.managers.overlap_utils import FutureMap, _is_gfx95

        future = SimpleNamespace(
            new_seq_lens_buf=torch.tensor([10, 2049], device="cuda"),
            needs_cpu_seq_lens=False,
            publish_ready=None,
        )
        batch = SimpleNamespace(
            spec_info=SimpleNamespace(future_indices=torch.tensor([1], device="cuda"))
        )
        for enabled in (True, False):
            future.needs_dsa_seq_lens_max = enabled
            FutureMap.resolve_seq_lens_cpu(future, batch)
            if enabled and _is_gfx95:
                self.assertEqual(batch.dsa_seq_lens_max.get(), 2049)
            else:
                self.assertIsNone(batch.dsa_seq_lens_max)

    def test_reader_does_not_wait_for_later_work(self):
        hint = HostSeqLensMax(torch.tensor([5, 9, 7], device="cuda"))
        torch.cuda._sleep(2_000_000_000)  # long kernel after the copy
        after = torch.cuda.Event()
        after.record()
        self.assertEqual(hint.get(), 9)
        self.assertFalse(after.query())
        torch.cuda.synchronize()


if __name__ == "__main__":
    unittest.main()
