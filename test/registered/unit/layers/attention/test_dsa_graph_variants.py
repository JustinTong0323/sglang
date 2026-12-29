"""Unit tests for layers/attention/graph_variants: the ROCm DSA dense/sparse decode graphs."""

import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.layers.attention import graph_variants
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestDsaGraphVariants(CustomTestCase):
    def _create(self, *, hip: bool, dp_attention: bool):
        with (
            mock.patch("sglang.srt.utils.is_hip", return_value=hip),
            mock.patch(
                "sglang.srt.configs.model_config.is_deepseek_dsa", return_value=True
            ),
            mock.patch(
                "sglang.srt.configs.model_config.get_dsa_index_kpool", return_value=1
            ),
            mock.patch(
                "sglang.srt.configs.model_config.get_dsa_index_topk", return_value=2048
            ),
            mock.patch(
                "sglang.srt.layers.dp_attention.is_dp_attention_enabled",
                return_value=dp_attention,
            ),
        ):
            return graph_variants.create_attention_graph_variants(SimpleNamespace())

    def test_rocm_captures_dense_and_sparse_graphs(self):
        variants = self._create(hip=True, dp_attention=False)
        self.assertIsInstance(variants, graph_variants.DsaGraphVariants)
        self.assertEqual(variants.index_topk, 2048)

    def test_attention_dp_captures_only_the_sparse_graph(self):
        # Each DP rank would select from its own batch, so an idle rank and a
        # rank with short requests replayed different graphs.
        self.assertIsNone(self._create(hip=True, dp_attention=True))

    def test_cuda_has_no_dsa_variants(self):
        self.assertIsNone(self._create(hip=False, dp_attention=False))

    def test_select_reads_the_host_lengths(self):
        variants = graph_variants.DsaGraphVariants(index_topk=2048)
        batch = SimpleNamespace(seq_lens_cpu=torch.tensor([100, 2048]), seq_lens=None)
        self.assertEqual(variants.select(batch), graph_variants.DSA_DENSE)
        batch = SimpleNamespace(seq_lens_cpu=torch.tensor([100, 2049]), seq_lens=None)
        self.assertEqual(variants.select(batch), graph_variants.DSA_SPARSE)
        empty = SimpleNamespace(seq_lens_cpu=None, seq_lens=None)
        self.assertEqual(variants.select(empty), graph_variants.DSA_SPARSE)


if __name__ == "__main__":
    unittest.main()
