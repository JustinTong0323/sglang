import unittest

from sglang.srt.utils import is_cuda, is_hip
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=11, suite="base-a-test-cpu")

HELPERS = ("logits_head_gate_graph", "scale_head_gate_graph")


class TestDsaHeadGateGuard(CustomTestCase):
    """The head-gate helpers are defined in one module and imported in another.

    Both sides carry their own platform condition, so the two can drift: widen
    the import without widening the definition and every DSA model fails to
    import on the platform in between. That is a startup failure far from its
    cause, and no CUDA runner can see it.
    """

    def test_definition_and_import_agree(self):
        from sglang.srt.layers.attention.dsa import dsa_indexer, head_gate

        for name in HELPERS:
            with self.subTest(helper=name):
                self.assertEqual(
                    name in vars(head_gate),
                    name in vars(dsa_indexer),
                    f"{name} is defined on one side of the guard but not the other",
                )

    def test_helpers_exist_on_cuda_and_hip(self):
        from sglang.srt.layers.attention.dsa import head_gate

        expected = is_cuda() or is_hip()
        for name in HELPERS:
            with self.subTest(helper=name):
                self.assertEqual(name in vars(head_gate), expected)


class TestHipLogitsHeadGate(CustomTestCase):
    """The ROCm eager head gate scales a bf16 projection in fp32, as the CUDA
    compiled path does, so it matches an fp64 reference to fp32 rounding."""

    def test_matches_fp64_reference(self):
        import types

        import torch

        from sglang.srt.layers.attention.dsa.dsa_indexer import Indexer

        torch.manual_seed(0)
        weights = torch.randn(4, 32, dtype=torch.bfloat16)
        q_scale = torch.rand(4, 32, 1, dtype=torch.float32)
        stub = types.SimpleNamespace(
            n_heads=32, softmax_scale=128**-0.5, _project_head_gates=lambda x: x
        )
        out = Indexer._get_logits_head_gate_fp32_hip(stub, weights, q_scale)
        ref = (weights.double() * 32**-0.5).unsqueeze(-1) * q_scale.double()
        ref = ref * 128**-0.5
        self.assertEqual(out.dtype, torch.float32)
        self.assertEqual(tuple(out.shape), (4, 32, 1))
        torch.testing.assert_close(out.double(), ref, rtol=1e-6, atol=0)


if __name__ == "__main__":
    unittest.main()
