"""CPU unit tests for auto-sized host-backed routed expert placement and guards."""

from __future__ import annotations

import logging
import sys
from contextlib import ExitStack, nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch.overrides import TorchFunctionMode
from transformers import PretrainedConfig

from sglang.srt.configs.ergo import ErgoConfig
from sglang.srt.configs.load_config import LoadConfig
from sglang.srt.configs.model_config import ModelConfig
from sglang.srt.layers import moe as moe_mod
from sglang.srt.layers.moe import host_backed_experts as hbe_mod
from sglang.srt.layers.moe.host_backed_experts import (
    _MIN_FREE_GPU_FRACTION,
    compute_ergo_host_backed_plan,
    estimate_ergo_memory_bytes,
    host_backed_empty,
    host_backed_like,
    resolve_ergo_host_backed_plan,
    validate_host_memory_for_experts,
)
from sglang.srt.layers.moe.utils import MoeA2ABackend, MoeRunnerBackend
from sglang.srt.layers.quantization import (
    fp4_utils,
)
from sglang.srt.layers.quantization import fp8 as fp8_mod
from sglang.srt.layers.quantization import (
    fp8_utils,
)
from sglang.srt.layers.quantization import unquant as unquant_mod
from sglang.srt.layers.quantization.fp8 import Fp8Config, Fp8MoEMethod
from sglang.srt.layers.quantization.mxfp4 import _UE8M0_ONE, Mxfp4Config
from sglang.srt.model_loader.utils import set_default_torch_dtype
from sglang.srt.models import ergo as emod
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.srt.weight_cache import daemon as daemon_mod
from sglang.srt.weight_cache.daemon import WeightCacheDaemon
from sglang.srt.weight_cache.ipc_loader import WeightCacheModelLoader
from sglang.srt.weight_cache.protocol import (
    UnsupportedQuantForIPCError,
    check_ipc_quant_support,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

_GIB = 1 << 30


class _SimulatedCudaTensor(torch.Tensor):
    @staticmethod
    def __new__(cls, base: torch.Tensor):
        return torch.Tensor._make_subclass(cls, base, require_grad=False)

    @property
    def is_cuda(self) -> bool:
        return True

    @property
    def device(self) -> torch.device:
        return torch.device("cuda:0")


class _SimCudaAllocator(TorchFunctionMode):
    """Intercept CUDA tensor constructors on CPU-only hosts and record allocations."""

    def __init__(self) -> None:
        self.gpu_allocations: list[tuple[tuple[int, ...], torch.dtype]] = []
        self.pinned_cpu_bytes: list[int] = []

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = {} if kwargs is None else dict(kwargs)
        if func in (torch.empty, torch.zeros, torch.ones, torch.full):
            dev = kwargs.get("device")
            resolved = torch.get_default_device() if dev is None else torch.device(dev)
            if resolved.type == "cuda":
                if func is torch.full:
                    shape = tuple(args[0])
                elif len(args) == 1 and isinstance(args[0], (tuple, list)):
                    shape = tuple(args[0])
                else:
                    shape = tuple(args)
                dtype = kwargs.get("dtype") or torch.get_default_dtype()
                self.gpu_allocations.append((shape, dtype))
                kwargs["device"] = "cpu"
                return _SimulatedCudaTensor(func(*args, **kwargs))
            if func is torch.empty and kwargs.get("pin_memory"):
                size = args[0]
                self.pinned_cpu_bytes.append(
                    int(size[0] if isinstance(size, (tuple, list)) else size)
                )
                kwargs["pin_memory"] = False
                return func(*args, **kwargs)
        return func(*args, **kwargs)


def _small_ergo_config() -> ErgoConfig:
    return ErgoConfig(
        vocab_size=256,
        num_hidden_layers=4,
        num_dense_blocks=1,
        num_experts=4,
        num_experts_per_tok=2,
        hidden_size=64,
        intermediate_size=128,
        first_dense_intermediate_size=128,
        moe_intermediate_size=64,
        shared_intermediate_size=64,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        architectures=["ErgoForCausalLM"],
    )


def _full_ergo_config() -> ErgoConfig:
    return ErgoConfig(
        vocab_size=262144,
        num_hidden_layers=64,
        num_dense_blocks=1,
        num_experts=256,
        num_experts_per_tok=8,
        hidden_size=8192,
        intermediate_size=32768,
        first_dense_intermediate_size=32768,
        moe_intermediate_size=4096,
        shared_intermediate_size=8192,
        num_attention_heads=64,
        num_key_value_heads=8,
        head_dim=128,
        architectures=["ErgoForCausalLM"],
    )


def _runtime_ctx(
    ep_rank: int = 1,
    ep_size: int = 2,
    *,
    mem_fraction_static: float = 0.85,
    enable_shared_experts_attn_tp: bool = False,
):
    stack = ExitStack()
    stack.enter_context(
        get_context().override_server_args(
            tp_size=ep_size,
            ep_size=ep_size,
            mem_fraction_static=mem_fraction_static,
            moe_runner_backend="deep_gemm",
            moe_a2a_backend="none",
        )
    )
    stack.enter_context(
        get_parallel().override(
            tp_rank=ep_rank,
            tp_size=ep_size,
            attn_tp_rank=ep_rank,
            attn_tp_size=ep_size,
            moe_tp_rank=0,
            moe_tp_size=1,
            moe_ep_rank=ep_rank,
            moe_ep_size=ep_size,
            ep_join_rank_offset=0,
            enable_shared_experts_attn_tp=enable_shared_experts_attn_tp,
        )
    )
    return stack


def _moe_stub_patches() -> ExitStack:
    stack = ExitStack()
    stack.enter_context(
        patch.object(
            emod, "get_moe_runner_backend", return_value=MoeRunnerBackend.DEEP_GEMM
        )
    )
    stack.enter_context(
        patch.object(emod, "get_moe_a2a_backend", return_value=MoeA2ABackend.NONE)
    )
    stack.enter_context(
        patch(
            "sglang.srt.layers.moe.fused_moe_triton.layer.create_moe_dispatcher",
            return_value=SimpleNamespace(),
        )
    )
    for target in (
        "sglang.srt.layers.quantization.unquant.UnquantizedFusedMoEMethod.create_moe_runner",
        "sglang.srt.layers.quantization.fp8.Fp8MoEMethod.create_moe_runner",
        "sglang.srt.layers.quantization.mxfp4.Mxfp4MoEMethod.create_moe_runner",
    ):
        stack.enter_context(
            patch(target, lambda self, layer, cfg: setattr(self, "runner", None))
        )
    stack.enter_context(
        patch.object(
            emod._lin, "ColumnParallelLinear", lambda *a, **k: torch.nn.Identity()
        )
    )
    stack.enter_context(
        patch.object(
            emod._lin, "RowParallelLinear", lambda *a, **k: torch.nn.Identity()
        )
    )
    stack.enter_context(patch.object(emod, "TopK", lambda **k: torch.nn.Identity()))
    return stack


def _sim_as_tensor(owner):
    return _SimulatedCudaTensor(owner.host.view(torch.uint8).reshape(-1))


def test_estimate_ergo_memory_bytes_matches_actual_model_tensors():
    """Byte estimator must match actual ErgoForCausalLM parameter + buffer bytes exactly."""
    cfg = _small_ergo_config()
    for qcfg in (
        None,
        Fp8Config(is_checkpoint_fp8_serialized=True, use_mxfp8=True),
        Mxfp4Config(is_checkpoint_mxfp4_serialized=True),
    ):
        with (
            _runtime_ctx(ep_rank=0, ep_size=2, enable_shared_experts_attn_tp=True),
            patch.object(
                emod, "get_moe_runner_backend", return_value=MoeRunnerBackend.DEEP_GEMM
            ),
            patch.object(emod, "get_moe_a2a_backend", return_value=MoeA2ABackend.NONE),
            patch(
                "sglang.srt.layers.moe.fused_moe_triton.layer.create_moe_dispatcher",
                return_value=SimpleNamespace(),
            ),
            patch(
                "sglang.srt.layers.quantization.unquant.UnquantizedFusedMoEMethod.create_moe_runner",
                lambda self, layer, cfg: setattr(self, "runner", None),
            ),
            patch(
                "sglang.srt.layers.quantization.fp8.Fp8MoEMethod.create_moe_runner",
                lambda self, layer, cfg: setattr(self, "runner", None),
            ),
            patch(
                "sglang.srt.layers.quantization.mxfp4.Mxfp4MoEMethod.create_moe_runner",
                lambda self, layer, cfg: setattr(self, "runner", None),
            ),
            patch.object(emod, "get_rope", lambda *a, **k: None),
            patch.object(emod, "RadixAttention", lambda *a, **k: torch.nn.Identity()),
            patch.object(emod, "LogitsProcessor", lambda *a, **k: torch.nn.Identity()),
            patch.object(emod, "TopK", lambda **k: torch.nn.Identity()),
            set_default_torch_dtype(torch.bfloat16),
            torch.device("meta"),
        ):
            model = emod.ErgoForCausalLM(cfg, quant_config=qcfg)

        actual_routed_weight_bytes = 0
        actual_fixed_bytes = 0
        for name, tensor in list(model.named_parameters()) + list(
            model.named_buffers()
        ):
            nbytes = tensor.numel() * tensor.element_size()
            if name.endswith((".experts.w13_weight", ".experts.w2_weight")):
                actual_routed_weight_bytes += nbytes
            else:
                actual_fixed_bytes += nbytes

        est_per_layer, est_fixed = estimate_ergo_memory_bytes(
            cfg,
            qcfg,
            compute_dtype=torch.bfloat16,
            tp_size=2,
            attn_tp_size=2,
            moe_ep_size=2,
            enable_shared_experts_attn_tp=True,
            enable_dp_lm_head=False,
        )
        assert est_per_layer * 3 == actual_routed_weight_bytes
        assert est_fixed == actual_fixed_bytes


def test_auto_sizing_across_real_ergo_deployments():
    """Auto-sizing keeps all 63 layers on GPU when they fit and offloads only surplus layers."""
    cfg = _full_ergo_config()
    mxfp4 = Mxfp4Config(is_checkpoint_mxfp4_serialized=True)
    mxfp8 = Fp8Config(is_checkpoint_fp8_serialized=True, use_mxfp8=True)
    gb300_total = int(276.6 * _GIB)
    gb300_free = int(270.0 * _GIB)

    # Deployments that fit comfortably in GPU HBM keep all 63 routed layers on GPU.
    for tp, qcfg in ((8, mxfp4), (8, mxfp8), (4, mxfp4)):
        per_layer, fixed = estimate_ergo_memory_bytes(
            cfg,
            qcfg,
            tp_size=tp,
            attn_tp_size=tp,
            moe_ep_size=tp,
            enable_shared_experts_attn_tp=True,
        )
        plan = compute_ergo_host_backed_plan(
            num_routed_layers=63,
            per_layer_weight_bytes=per_layer,
            fixed_gpu_bytes=fixed,
            free_gpu_bytes=gb300_free,
            total_gpu_bytes=gb300_total,
            mem_fraction_static=0.88,
        )
        assert plan.gpu_expert_layers == 63
        assert plan.host_expert_layers == 0

    # Deployments exceeding GPU budget auto-offload only the surplus routed layers.
    for tp, qcfg, expected_per_layer_gib in (
        (4, mxfp8, 4.0),
        (8, None, 4.0),
        (4, None, 8.0),
    ):
        per_layer, fixed = estimate_ergo_memory_bytes(
            cfg,
            qcfg,
            tp_size=tp,
            attn_tp_size=tp,
            moe_ep_size=tp,
            enable_shared_experts_attn_tp=True,
        )
        assert per_layer == int(expected_per_layer_gib * _GIB)
        plan = compute_ergo_host_backed_plan(
            num_routed_layers=63,
            per_layer_weight_bytes=per_layer,
            fixed_gpu_bytes=fixed,
            free_gpu_bytes=gb300_free,
            total_gpu_bytes=gb300_total,
            mem_fraction_static=0.88,
        )
        assert 0 < plan.gpu_expert_layers < 63
        assert plan.gpu_expert_layers + plan.host_expert_layers == 63
        gpu_weights = fixed + plan.gpu_expert_layers * per_layer
        assert gb300_free - gpu_weights >= plan.reserved_gpu_bytes
        assert gb300_free - gpu_weights >= int(gb300_total * _MIN_FREE_GPU_FRACTION)
        # Adding one more GPU layer would cross the static/KV reserve boundary.
        assert gb300_free - (gpu_weights + per_layer) < plan.reserved_gpu_bytes


def test_auto_sizing_mem_fraction_static_sensitivity():
    """Tightening --mem-fraction-static monotonically shifts surplus layers to host."""
    cfg = _full_ergo_config()
    mxfp4 = Mxfp4Config(is_checkpoint_mxfp4_serialized=True)
    gb300_total = int(276.6 * _GIB)
    gb300_free = int(270.0 * _GIB)
    per_layer, fixed = estimate_ergo_memory_bytes(
        cfg,
        mxfp4,
        tp_size=4,
        attn_tp_size=4,
        moe_ep_size=4,
        enable_shared_experts_attn_tp=True,
    )

    plans = [
        compute_ergo_host_backed_plan(
            num_routed_layers=63,
            per_layer_weight_bytes=per_layer,
            fixed_gpu_bytes=fixed,
            free_gpu_bytes=gb300_free,
            total_gpu_bytes=gb300_total,
            mem_fraction_static=mfs,
        )
        for mfs in (0.85, 0.65, 0.50, 0.35)
    ]
    assert plans[0].gpu_expert_layers == 63
    assert plans[0].host_expert_layers == 0
    assert plans[1].gpu_expert_layers == 63
    assert 0 < plans[2].gpu_expert_layers < 63
    assert plans[3].gpu_expert_layers < plans[2].gpu_expert_layers
    for plan in plans:
        used = fixed + plan.gpu_expert_layers * per_layer
        assert gb300_free - used >= int(gb300_total * _MIN_FREE_GPU_FRACTION)


def test_auto_sizing_rank_skew_min_reduction_is_uniform():
    """Skewed per-rank free GPU memory must reduce to one uniform split via MIN."""
    cfg = _full_ergo_config()
    mxfp8 = Fp8Config(is_checkpoint_fp8_serialized=True, use_mxfp8=True)
    total = int(276.6 * _GIB)
    per_rank_free = [int(g * _GIB) for g in (270.0, 210.0, 260.0, 240.0)]
    min_free = min(per_rank_free)

    def _fake_all_reduce(tensor, op, group):
        assert op is torch.distributed.ReduceOp.MIN
        assert tensor.device.type == "cpu"
        assert tensor.dtype == torch.int64
        tensor[0] = min_free
        tensor[1] = total

    plans = []
    for rank, free in enumerate(per_rank_free):
        with (
            _runtime_ctx(
                ep_rank=rank,
                ep_size=4,
                mem_fraction_static=0.88,
                enable_shared_experts_attn_tp=True,
            ),
            get_parallel().override(tp_group=SimpleNamespace(cpu_group=object())),
            patch("torch.cuda.mem_get_info", return_value=(free, total)),
            patch("torch.distributed.is_initialized", return_value=True),
            patch("torch.distributed.all_reduce", side_effect=_fake_all_reduce),
            torch.device("cuda:0"),
        ):
            plans.append(resolve_ergo_host_backed_plan(cfg, mxfp8))

    assert len({p.gpu_expert_layers for p in plans}) == 1
    assert all(p.min_free_gpu_bytes == min_free for p in plans)
    assert plans[0].host_expert_layers > 0


@pytest.mark.parametrize("mode", ["bf16", "mxfp8_static", "mxfp8_online", "mxfp4"])
def test_host_backed_fused_moe_init_never_allocates_gpu_expert_weights(mode: str):
    """Host-backed FusedMoE allocates w13/w2 directly in pinned RAM, never in HBM."""
    if mode == "bf16":
        qcfg = None
        expected_w_dtype = torch.bfloat16
        expected_shape = (2, 64, 64)
    elif mode == "mxfp8_static":
        qcfg = Fp8Config(is_checkpoint_fp8_serialized=True, use_mxfp8=True)
        expected_w_dtype = torch.float8_e4m3fn
        expected_shape = (2, 64, 64)
    elif mode == "mxfp8_online":
        qcfg = Fp8Config(is_checkpoint_fp8_serialized=False, use_mxfp8=True)
        expected_w_dtype = torch.float8_e4m3fn
        expected_shape = (2, 64, 64)
    else:
        qcfg = Mxfp4Config(is_checkpoint_mxfp4_serialized=True)
        expected_w_dtype = torch.uint8
        expected_shape = (2, 64, 32)

    cfg = _small_ergo_config()
    total_bytes = 160 * _GIB

    host_alloc = _SimCudaAllocator()
    with (
        _runtime_ctx(ep_rank=1, ep_size=2),
        _moe_stub_patches(),
        patch("torch.cuda.mem_get_info", return_value=(total_bytes // 2, total_bytes)),
        patch("torch.cuda.device", side_effect=lambda _d: nullcontext()),
        patch("torch.as_tensor", side_effect=_sim_as_tensor),
        set_default_torch_dtype(torch.bfloat16),
        torch.device("cuda:0"),
        host_alloc,
    ):
        ff_host = emod.ErgoMoEFeedForward(
            cfg, lid=2, qcfg=qcfg, prefix="layers.2", host_backed_weights=True
        )

    assert (expected_shape, expected_w_dtype) not in host_alloc.gpu_allocations
    assert len(host_alloc.pinned_cpu_bytes) == 2
    assert ff_host.experts._has_host_backed_weights is True
    assert ff_host.experts.w13_weight.shape == expected_shape
    assert ff_host.experts.w2_weight.shape == expected_shape
    assert ff_host.experts.w13_weight.dtype == expected_w_dtype
    assert ff_host.experts.w2_weight.dtype == expected_w_dtype
    assert ff_host.experts.w13_weight.is_cuda and ff_host.experts.w2_weight.is_cuda
    assert (
        ff_host.experts.w13_weight.data_ptr()
        == ff_host.host_expert_weights["up_proj"].data_ptr()
    )
    assert (
        ff_host.experts.w2_weight.data_ptr()
        == ff_host.host_expert_weights["down_proj"].data_ptr()
    )
    if mode == "mxfp4":
        assert torch.all(ff_host.host_expert_weights["up_proj"] == 0)
        assert torch.all(ff_host.host_expert_weights["down_proj"] == 0)
        assert torch.all(ff_host.experts.w13_weight_scale == _UE8M0_ONE)
        assert ff_host.experts.w13_weight_scale.is_cuda
    elif mode in ("mxfp8_static", "mxfp8_online"):
        assert ff_host.experts.w13_weight_scale_inv.is_cuda
        assert ff_host.experts.w2_weight_scale_inv.is_cuda

    gpu_alloc = _SimCudaAllocator()
    with (
        _runtime_ctx(ep_rank=1, ep_size=2),
        _moe_stub_patches(),
        set_default_torch_dtype(torch.bfloat16),
        torch.device("cuda:0"),
        gpu_alloc,
    ):
        ff_gpu = emod.ErgoMoEFeedForward(
            cfg, lid=2, qcfg=qcfg, prefix="layers.2", host_backed_weights=False
        )

    assert gpu_alloc.gpu_allocations.count((expected_shape, expected_w_dtype)) == 2
    assert gpu_alloc.pinned_cpu_bytes == []
    assert ff_gpu.experts._has_host_backed_weights is False
    assert ff_gpu.host_expert_weights == {}


def test_ergo_model_auto_places_layers_and_logs_on_rank0(caplog):
    """ErgoModel computes one split upfront, puts prefix on GPU and tail on host, and logs once."""
    cfg = _small_ergo_config()  # 1 dense + 3 routed layers (layers 1, 2, 3)
    per_layer, fixed = estimate_ergo_memory_bytes(
        cfg, None, tp_size=2, attn_tp_size=2, moe_ep_size=2
    )
    # Pick free/total so exactly 1 of 3 routed layers fits on GPU at mfs=0.875.
    total = int((fixed + per_layer * 1.5) / (0.875 - _MIN_FREE_GPU_FRACTION))
    free = total

    host_alloc = _SimCudaAllocator()
    with (
        _runtime_ctx(ep_rank=0, ep_size=2, mem_fraction_static=0.875),
        _moe_stub_patches(),
        patch.object(
            emod._vpe, "VocabParallelEmbedding", lambda *a, **k: torch.nn.Identity()
        ),
        patch.object(emod, "ErgoAttention", lambda *a, **k: torch.nn.Identity()),
        patch("torch.cuda.mem_get_info", return_value=(free, total)),
        patch("torch.cuda.device", side_effect=lambda _d: nullcontext()),
        patch("torch.as_tensor", side_effect=_sim_as_tensor),
        set_default_torch_dtype(torch.bfloat16),
        torch.device("cuda:0"),
        host_alloc,
        caplog.at_level(logging.INFO, logger=emod.__name__),
    ):
        model = emod.ErgoModel(cfg, qcfg=None)

    assert model.gpu_expert_layers == 1
    assert model.layers[1].feed_forward.experts._has_host_backed_weights is False
    assert model.layers[2].feed_forward.experts._has_host_backed_weights is True
    assert model.layers[3].feed_forward.experts._has_host_backed_weights is True
    assert len(host_alloc.pinned_cpu_bytes) == 4  # 2 host layers * (w13 + w2)
    assert any(
        "1/3 routed layers on GPU, 2 in pinned host memory" in rec.message
        for rec in caplog.records
    )


def test_host_backed_rejects_mxfp8_block_convert_only_when_offloading():
    """Forced MXFP8 block conversion fails upfront on offload and stays allowed when all-GPU."""
    cfg = _small_ergo_config()
    mxfp8_default = Fp8Config(is_checkpoint_fp8_serialized=True, use_mxfp8=True)
    mxfp8_forced = Fp8Config(is_checkpoint_fp8_serialized=True, use_mxfp8=True)
    mxfp8_forced.convert_mxfp8_to_block_fp8 = True
    mxfp8_disabled = Fp8Config(is_checkpoint_fp8_serialized=True, use_mxfp8=True)
    mxfp8_disabled.convert_mxfp8_to_block_fp8 = False

    per_layer, fixed = estimate_ergo_memory_bytes(
        cfg, mxfp8_default, tp_size=4, attn_tp_size=4, moe_ep_size=4
    )
    # Tight memory forces 0 GPU expert layers (auto-offload active).
    tight_total = fixed + per_layer
    # Ample memory keeps all 3 routed layers on GPU (host-backed inactive).
    ample_total = 160 * _GIB

    with (
        _runtime_ctx(ep_rank=2, ep_size=4),
        patch.object(
            emod, "get_moe_runner_backend", return_value=MoeRunnerBackend.DEEP_GEMM
        ),
        patch.object(emod, "get_moe_a2a_backend", return_value=MoeA2ABackend.DEEPEP_V2),
    ):
        with (
            patch.object(fp8_mod, "_mxfp8_to_block_fp8_required", True),
            patch("torch.cuda.mem_get_info", return_value=(tight_total, tight_total)),
            patch.object(
                emod,
                "ErgoBlock",
                side_effect=AssertionError("must fail before constructing layers"),
            ),
            torch.device("cuda:0"),
        ):
            assert Fp8MoEMethod.will_convert_mxfp8_to_block(mxfp8_default) is True
            assert Fp8MoEMethod(mxfp8_default).convert_mxfp8_to_block is True
            with pytest.raises(
                ValueError, match=r"rank=2, layer=1.*SGLANG_FORCE_MXFP8_BLOCK_CONVERT"
            ):
                emod.ErgoModel(cfg, qcfg=mxfp8_default)

            assert Fp8MoEMethod.will_convert_mxfp8_to_block(mxfp8_disabled) is False
            assert Fp8MoEMethod(mxfp8_disabled).convert_mxfp8_to_block is False
            emod._validate_host_backed_experts(mxfp8_disabled, layer_id=1)

        # When all routed layers fit on GPU, forced MXFP8 block conversion is untouched.
        with (
            patch.object(fp8_mod, "_mxfp8_to_block_fp8_required", True),
            patch("torch.cuda.mem_get_info", return_value=(ample_total, ample_total)),
            patch.object(
                emod._vpe, "VocabParallelEmbedding", lambda *a, **k: torch.nn.Identity()
            ),
            patch.object(emod, "ErgoBlock", lambda *a, **k: torch.nn.Identity()),
            patch.object(emod, "ErgoRMSNorm", lambda *a, **k: torch.nn.Identity()),
            torch.device("cuda:0"),
        ):
            model = emod.ErgoModel(cfg, qcfg=mxfp8_default)
            assert model.gpu_expert_layers == 3

        with patch.object(fp8_mod, "_mxfp8_to_block_fp8_required", False):
            assert Fp8MoEMethod.will_convert_mxfp8_to_block(mxfp8_forced) is True
            assert Fp8MoEMethod(mxfp8_forced).convert_mxfp8_to_block is True
            with pytest.raises(
                ValueError, match=r"rank=2, layer=3.*SGLANG_FORCE_MXFP8_BLOCK_CONVERT"
            ):
                emod._validate_host_backed_experts(mxfp8_forced, layer_id=3)


def test_host_memory_insufficiency_fails_upfront():
    """Insufficient host RAM for auto-offloaded layers raises with rank and GiB context."""
    plan = compute_ergo_host_backed_plan(
        num_routed_layers=63,
        per_layer_weight_bytes=4 * _GIB,
        fixed_gpu_bytes=20 * _GIB,
        free_gpu_bytes=270 * _GIB,
        total_gpu_bytes=int(276.6 * _GIB),
        mem_fraction_static=0.85,
    )
    assert plan.host_expert_layers > 0
    required = plan.host_expert_layers * plan.per_layer_weight_bytes
    with (
        patch.object(
            hbe_mod.psutil,
            "virtual_memory",
            return_value=SimpleNamespace(available=required - 1),
        ),
        pytest.raises(RuntimeError, match=r"rank=3.*pinned host memory"),
    ):
        validate_host_memory_for_experts(plan, rank=3)

    with patch.object(
        hbe_mod.psutil,
        "virtual_memory",
        return_value=SimpleNamespace(available=required),
    ):
        validate_host_memory_for_experts(plan, rank=3)


def _make_ipc_model_config(hf_config, *, quantization=None, dtype=torch.bfloat16):
    return SimpleNamespace(hf_config=hf_config, quantization=quantization, dtype=dtype)


def _run_daemon_ipc_check(
    model_config,
    post_check_sentinel: type[BaseException],
    *,
    tp_size: int = 8,
    ep_size: int = 8,
    mem_fraction_static: float = 0.85,
    device_str: str = "cuda:0",
):
    platform = SimpleNamespace(
        device_type="cuda",
        is_cuda_alike=lambda: True,
        is_npu=lambda: False,
        get_device=lambda gpu_id: torch.device(device_str),
        set_device=lambda _dev: None,
        get_device_uuid=lambda _gpu_id: "cpu-test-uuid",
    )
    with (
        get_context().override_server_args(
            model_path="dummy",
            tp_size=tp_size,
            ep_size=ep_size,
            mem_fraction_static=mem_fraction_static,
        ) as server_args,
        patch.object(daemon_mod, "current_platform", platform),
        patch.object(daemon_mod, "publish"),
        patch.object(
            daemon_mod,
            "create_daemon_transport_backend",
            return_value=SimpleNamespace(),
        ),
        patch.object(
            daemon_mod,
            "check_hip_vmm_support",
            side_effect=post_check_sentinel,
        ),
        patch.object(WeightCacheDaemon, "_assert_ipc_compatible_allocator"),
        patch.object(torch, "set_num_threads"),
        patch.object(moe_mod, "initialize_moe_config"),
        patch.object(fp8_utils, "initialize_fp8_gemm_config"),
        patch.object(fp4_utils, "initialize_fp4_gemm_config"),
        patch.object(unquant_mod, "initialize_bf16_gemm_config"),
        patch.object(ModelConfig, "from_server_args", return_value=model_config),
    ):
        daemon = WeightCacheDaemon(server_args, gpu_id=0, tp_rank=0, pp_rank=0)
        daemon.load()


def test_host_backed_meta_device_and_weight_cache_ipc_gate():
    """Weight-cache IPC allows all-GPU Ergo, rejects auto-offloaded Ergo, and stays meta-safe."""
    ergo_full = _full_ergo_config()
    ergo_dense = ErgoConfig(
        num_hidden_layers=16,
        num_dense_blocks=16,
        num_experts=0,
        architectures=["ErgoForCausalLM"],
    )
    non_ergo = PretrainedConfig(
        model_type="llama",
        architectures=["LlamaForCausalLM"],
        num_hidden_layers=64,
    )
    ergo_malformed = SimpleNamespace(
        model_type="ergo",
        architectures=["ErgoForCausalLM"],
        num_experts=128,
        num_hidden_layers=64,
        num_dense_blocks=1,
    )
    ergo_full_cfg = _make_ipc_model_config(ergo_full)
    ergo_dense_cfg = _make_ipc_model_config(ergo_dense)
    non_ergo_cfg = _make_ipc_model_config(non_ergo)
    ergo_malformed_cfg = _make_ipc_model_config(ergo_malformed)

    gb300_total = int(276.6 * _GIB)
    gb300_free = int(270.0 * _GIB)

    class _ReachedPostCheck(Exception):
        pass

    loader = WeightCacheModelLoader(LoadConfig())
    cuda_dev_cfg = SimpleNamespace(device="cuda:0")

    # 8xGB300 TP8 BF16 (259 GiB > budget) auto-offloads -> rejected on both daemon & client.
    with (
        _runtime_ctx(
            ep_rank=0,
            ep_size=8,
            mem_fraction_static=0.85,
            enable_shared_experts_attn_tp=True,
        ),
        patch("torch.cuda.mem_get_info", return_value=(gb300_free, gb300_total)),
    ):
        for where in ("daemon", "client"):
            with pytest.raises(UnsupportedQuantForIPCError, match="pinned host memory"):
                check_ipc_quant_support(
                    "", None, where=where, model_config=ergo_full_cfg, device="cuda:0"
                )
        with (
            patch.object(
                loader,
                "_fetch_from_cache",
                side_effect=AssertionError("must reject before contacting daemon"),
            ),
            pytest.raises(UnsupportedQuantForIPCError, match="pinned host memory"),
        ):
            loader.load_model(model_config=ergo_full_cfg, device_config=cuda_dev_cfg)

    with (
        patch("torch.cuda.mem_get_info", return_value=(gb300_free, gb300_total)),
        pytest.raises(UnsupportedQuantForIPCError, match="pinned host memory"),
    ):
        _run_daemon_ipc_check(ergo_full_cfg, _ReachedPostCheck, tp_size=8, ep_size=8)

    # 16xGB300 TP16 BF16 (~130 GiB) fits 63/63 on GPU -> allowed on daemon AND on client
    # even after the daemon already holds ~130 GiB in HBM (leaving ~140 GiB free).
    with (
        _runtime_ctx(
            ep_rank=0,
            ep_size=16,
            mem_fraction_static=0.85,
            enable_shared_experts_attn_tp=True,
        ),
        patch("torch.cuda.mem_get_info", return_value=(gb300_free, gb300_total)),
    ):
        check_ipc_quant_support(
            "", None, where="daemon", model_config=ergo_full_cfg, device="cuda:0"
        )
    with (
        _runtime_ctx(
            ep_rank=0,
            ep_size=16,
            mem_fraction_static=0.85,
            enable_shared_experts_attn_tp=True,
        ),
        patch("torch.cuda.mem_get_info", return_value=(140 * _GIB, gb300_total)),
    ):
        check_ipc_quant_support(
            "", None, where="client", model_config=ergo_full_cfg, device="cuda:0"
        )
        with (
            patch.object(loader, "_fetch_from_cache", side_effect=_ReachedPostCheck),
            pytest.raises(_ReachedPostCheck),
        ):
            loader.load_model(model_config=ergo_full_cfg, device_config=cuda_dev_cfg)

    with (
        patch("torch.cuda.mem_get_info", return_value=(gb300_free, gb300_total)),
        pytest.raises(_ReachedPostCheck),
    ):
        _run_daemon_ipc_check(ergo_full_cfg, _ReachedPostCheck, tp_size=16, ep_size=16)

    # Dense Ergo, non-Ergo, and omitted model_config are unaffected and never query CUDA.
    with patch(
        "torch.cuda.mem_get_info",
        side_effect=AssertionError("must not query CUDA for dense/non-Ergo/omitted"),
    ):
        for cfg in (ergo_dense_cfg, non_ergo_cfg, None):
            for where in ("daemon", "client"):
                check_ipc_quant_support(
                    "", None, where=where, model_config=cfg, device="cuda:0"
                )
        for cfg in (ergo_dense_cfg, non_ergo_cfg):
            with (
                patch.object(
                    loader, "_fetch_from_cache", side_effect=_ReachedPostCheck
                ),
                pytest.raises(_ReachedPostCheck),
            ):
                loader.load_model(model_config=cfg, device_config=cuda_dev_cfg)
            with pytest.raises(_ReachedPostCheck):
                _run_daemon_ipc_check(cfg, _ReachedPostCheck, tp_size=8, ep_size=8)

    # Malformed Ergo MoE config fails closed under CUDA IPC.
    with (
        patch("torch.cuda.mem_get_info", return_value=(gb300_free, gb300_total)),
        pytest.raises(UnsupportedQuantForIPCError, match="Cannot verify Ergo"),
    ):
        check_ipc_quant_support(
            "", None, where="daemon", model_config=ergo_malformed_cfg, device="cuda:0"
        )

    # Meta-device construction and IPC check must not call torch.cuda.mem_get_info.
    small_cfg = _small_ergo_config()
    with (
        patch(
            "torch.cuda.mem_get_info",
            side_effect=AssertionError("meta init must not query CUDA memory"),
        ),
        torch.device("meta"),
    ):
        check_ipc_quant_support(
            "", None, where="client", model_config=ergo_full_cfg, device="cuda:0"
        )
        for qcfg in (
            None,
            Fp8Config(is_checkpoint_fp8_serialized=True, use_mxfp8=True),
            Mxfp4Config(is_checkpoint_mxfp4_serialized=True),
        ):
            with (
                _runtime_ctx(ep_rank=0, ep_size=2),
                _moe_stub_patches(),
                patch.object(
                    emod, "ErgoAttention", lambda *a, **k: torch.nn.Identity()
                ),
            ):
                ff = emod.ErgoMoEFeedForward(
                    small_cfg,
                    lid=2,
                    qcfg=qcfg,
                    prefix="layers.2",
                    host_backed_weights=True,
                )
                model = emod.ErgoModel(small_cfg, qcfg=qcfg)

            assert ff.experts.w13_weight.device.type == "meta"
            assert ff.experts.w2_weight.device.type == "meta"
            assert ff.experts._has_host_backed_weights is False
            assert ff.host_expert_weights == {}
            assert model.gpu_expert_layers == 3


def test_host_backed_error_context_for_non_cuda_and_mem_query():
    """Non-CUDA targets, mem_get_info errors, and low headroom carry full context."""
    ctx = "rank=3, layer=7, stack=w13_weight"

    for dev in ("cpu", "meta"):
        sample = torch.empty((2, 4, 8), dtype=torch.bfloat16, device=dev)
        with (
            patch(
                "torch.cuda.mem_get_info",
                side_effect=AssertionError("must reject non-CUDA before mem_get_info"),
            ),
            pytest.raises(ValueError, match=rf"{ctx}.*device={dev}.*128 bytes"),
        ):
            host_backed_like(sample, context=ctx)

    with (
        patch("torch.cuda.mem_get_info", side_effect=RuntimeError("driver busy")),
        pytest.raises(
            RuntimeError, match=rf"{ctx}.*device=cuda:0.*128 bytes.*driver busy"
        ),
    ):
        host_backed_empty((2, 4, 8), dtype=torch.bfloat16, device="cuda:0", context=ctx)

    total = 160 * _GIB
    low_free = int(total * _MIN_FREE_GPU_FRACTION) - 1
    with (
        patch("torch.cuda.mem_get_info", return_value=(low_free, total)),
        pytest.raises(RuntimeError, match=rf"{ctx}.*device=cuda:0.*headroom"),
    ):
        host_backed_empty((2, 4, 8), dtype=torch.bfloat16, device="cuda:0", context=ctx)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
