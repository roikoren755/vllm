# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GLM-5.3-Flash KDA layers on FlashInfer's kernels: the fused decode (conv +
SiLU, the recurrence and the gated RMSNorm in one launch), the CuTe DSL
chunked prefill and the causal conv1d kernels.

Each test runs the same layer, weights, caches and step once on the Triton
path FlashInfer replaces and once on FlashInfer: conv states must match
exactly, recurrent states and outputs within kernel rounding, and null or
unused slots must stay untouched.
"""

from math import prod
from typing import Any

import pytest
import torch
from transformers import Glm5NextTextConfig

from tests.models.glm5next.conv1d_utils import attach_conv1d_metadata
from tests.v1.attention.utils import (
    BatchSpec,
    create_common_attn_metadata,
    create_vllm_config,
)
from vllm.config import SpeculativeConfig, VllmConfig, set_current_vllm_config
from vllm.config.mamba import MambaBackendEnum
from vllm.forward_context import set_forward_context
from vllm.model_executor.layers.linear_attention.conv1d.decode.flashinfer import (
    FlashInferConv1dDecodeKernel,
)
from vllm.model_executor.layers.linear_attention.conv1d.decode.triton import (
    TritonConv1dDecodeKernel,
)
from vllm.model_executor.layers.linear_attention.conv1d.prefill.flashinfer import (
    FlashInferConv1dPrefillKernel,
)
from vllm.model_executor.layers.linear_attention.conv1d.prefill.triton import (
    TritonConv1dPrefillKernel,
)
from vllm.model_executor.layers.mamba.mamba_utils import get_conv_state_layout
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.models.glm5next.common.kda import (
    Glm5NextLinearAttention,
    _is_flashinfer_kda_prefill_supported,
)
from vllm.platforms import current_platform
from vllm.utils.torch_utils import set_default_torch_dtype
from vllm.v1.attention.backends.gdn_attn import (
    GDNAttentionMetadata,
    GDNAttentionMetadataBuilder,
)
from vllm.v1.kv_cache_interface import MambaSpec

if not current_platform.is_cuda():
    pytest.skip("FlashInfer KDA kernels are CUDA-only", allow_module_level=True)

pytestmark = pytest.mark.usefixtures("dist_init")

requires_flashinfer_conv1d = pytest.mark.skipif(
    current_platform.get_device_capability() not in ((10, 0), (10, 3))
    or not FlashInferConv1dPrefillKernel.is_available(),
    reason="FlashInfer conv1d needs compute capability 10.0 or 10.3",
)

HIDDEN = 256
D, W = 128, 4
NUM_SLOTS = 24
PREFIX = "model.layers.0.self_attn"


@pytest.fixture(scope="module")
def model_dir(tmp_path_factory) -> str:
    """A one-layer GLM-5.3-Flash config; the layer needs no checkpoint."""
    path = tmp_path_factory.mktemp("glm5next")
    config = Glm5NextTextConfig(
        hidden_size=HIDDEN, num_hidden_layers=1, layer_types=["linear_attention"]
    )
    config.architectures = ["Glm5NextForCausalLM"]
    config.save_pretrained(path)
    return str(path)


@pytest.fixture
def conv_state_layout(request, monkeypatch):
    monkeypatch.setenv("VLLM_SSM_CONV_STATE_LAYOUT", request.param)
    get_conv_state_layout.cache_clear()
    yield request.param
    get_conv_state_layout.cache_clear()


def _make_layer(
    model_dir: str,
    num_heads: int,
    decode: str = "triton",
    prefill: str = "triton",
    num_spec: int = 0,
    state_dtype: torch.dtype = torch.float32,
    conv1d: tuple[str, str] | None = None,
    num_slots: int = NUM_SLOTS,
) -> tuple[Glm5NextLinearAttention, VllmConfig]:
    """A layer with seeded weights and caches, post-processed as after a load;
    `conv1d` names its conv1d prefill and decode backends."""
    vllm_config = create_vllm_config(
        model_name=model_dir,
        dtype=torch.bfloat16,
        hf_config_override={"linear_num_heads": num_heads},
    )
    vllm_config.cache_config.mamba_ssm_cache_dtype = (
        "float32" if state_dtype == torch.float32 else "bfloat16"
    )
    if conv1d is not None:
        mamba_config = vllm_config.mamba_config
        mamba_config.conv1d_prefill_backend = MambaBackendEnum(conv1d[0])
        mamba_config.conv1d_decode_backend = MambaBackendEnum(conv1d[1])
    vllm_config.additional_config = {
        "kda_decode_backend": decode,
        "kda_prefill_backend": prefill,
    }
    if num_spec:
        vllm_config.speculative_config = SpeculativeConfig(
            method="ngram", num_speculative_tokens=num_spec
        )
    with (
        set_current_vllm_config(vllm_config),
        set_default_torch_dtype(torch.bfloat16),
        torch.device("cuda"),
    ):
        layer = Glm5NextLinearAttention(
            vllm_config.model_config.hf_text_config, vllm_config, PREFIX
        )

    g = torch.Generator(device="cuda").manual_seed(0)
    for param in layer.parameters():
        weight = torch.randn(param.shape, device="cuda", generator=g)
        default_weight_loader(param, weight / param.shape[-1] ** 0.5)
    heads = torch.linspace(1, 16, layer.local_num_heads, device="cuda")
    default_weight_loader(layer.A_log, heads.log().view_as(layer.A_log))
    layer.o_norm.weight.data.add_(1)
    layer.process_weights_after_loading()

    shapes, dtypes = layer.get_state_shape(), layer.get_state_dtype()
    page_bytes = sum(prod(s) * d.itemsize for s, d in zip(shapes, dtypes))
    layer.bind_kv_cache(
        torch.zeros(num_slots, 1, 1, page_bytes, dtype=torch.int8, device="cuda")
    )
    for cache, scale in zip(layer.kv_cache, (1.0, 0.2)):
        cache.copy_(scale * torch.randn(cache.shape, device="cuda", generator=g))
    return layer, vllm_config


def _require_flashinfer_decode(layer: Glm5NextLinearAttention) -> None:
    if layer.kda_decode_backend != "flashinfer":
        pytest.skip("FlashInfer fused KDA decode does not support this config")


def _require_flashinfer_prefill(state_dtype: torch.dtype) -> None:
    if not _is_flashinfer_kda_prefill_supported(D, torch.bfloat16, state_dtype, -5.0):
        pytest.skip("FlashInfer KDA prefill does not support this platform")


def _hidden(num_tokens: int, seed: int = 1) -> torch.Tensor:
    g = torch.Generator(device="cuda").manual_seed(seed)
    return torch.randn(num_tokens, HIDDEN, device="cuda", generator=g).bfloat16()


def _run_layer(
    layer: Glm5NextLinearAttention,
    vllm_config: VllmConfig,
    meta: GDNAttentionMetadata,
    hidden: torch.Tensor,
) -> torch.Tensor:
    positions = torch.arange(hidden.size(0), device="cuda")
    with (
        set_current_vllm_config(vllm_config),
        set_forward_context({PREFIX: meta}, vllm_config),
    ):
        return layer(hidden, positions)


def _forward(
    layer: Glm5NextLinearAttention,
    vllm_config: VllmConfig,
    meta: GDNAttentionMetadata,
    hidden: torch.Tensor,
) -> torch.Tensor:
    """Run the step of hand-built `meta`, with the conv1d objects the metadata
    builder would attach for `layer`."""
    return _run_layer(layer, vllm_config, attach_conv1d_metadata(meta, layer), hidden)


def _prefill_fields(
    qsl_cpu: torch.Tensor,
    num_decodes: int,
    indices: torch.Tensor,
    has_initial_state: torch.Tensor,
) -> dict[str, Any]:
    """The prefill rows' metadata, rebased past the leading decode rows."""
    qsl = qsl_cpu.cuda()
    return dict(
        has_initial_state=has_initial_state,
        prefill_query_start_loc=qsl[num_decodes:] - num_decodes,
        prefill_state_indices=indices[num_decodes:],
        prefill_has_initial_state=has_initial_state[num_decodes:],
    )


def _non_spec_metadata(
    query_lens: list[int],
    num_decodes: int,
    slots: list[int],
    has_state: list[bool],
    block_table_width: int = 1,
) -> GDNAttentionMetadata:
    """Decodes first, then prefills. The slot indices are column 0 of a
    `[N, block_table_width]` block table (a strided view when wider, as with
    speculative decoding)."""
    qsl_cpu = torch.tensor([0, *torch.tensor(query_lens).cumsum(0).tolist()]).int()
    block_table = torch.zeros(
        len(slots), block_table_width, dtype=torch.int32, device="cuda"
    )
    block_table[:, 0] = torch.tensor(slots, dtype=torch.int32)
    indices = block_table[:, 0]
    has_initial_state = torch.tensor(has_state, device="cuda")
    num_tokens = int(qsl_cpu[-1])
    prefill: dict[str, Any] = {}
    if num_decodes < len(query_lens):
        prefill = _prefill_fields(qsl_cpu, num_decodes, indices, has_initial_state)
    return GDNAttentionMetadata(
        num_prefills=len(query_lens) - num_decodes,
        num_prefill_tokens=num_tokens - num_decodes,
        num_decodes=num_decodes,
        num_decode_tokens=num_decodes,
        num_spec_decodes=0,
        num_spec_decode_tokens=0,
        num_actual_tokens=num_tokens,
        non_spec_query_start_loc=qsl_cpu.cuda(),
        non_spec_state_indices_tensor=indices,
        **prefill,
    )


def _spec_metadata(
    num_spec: int,
    accepted: list[int],
    prefill_lens: list[int],
    slots: list[list[int]],
) -> GDNAttentionMetadata:
    """Draft-verify rows first (1 + num_spec tokens each), then prefills."""
    T = 1 + num_spec
    num_spec_rows = len(accepted)
    lens = [T] * num_spec_rows + prefill_lens
    is_spec = torch.tensor([1] * num_spec_rows + [0] * len(prefill_lens)).bool()
    token_is_spec = torch.repeat_interleave(is_spec, torch.tensor(lens))
    prefill: dict[str, Any] = {}
    if prefill_lens:
        qsl_cpu = torch.tensor(
            [0, *torch.tensor(prefill_lens).cumsum(0).tolist()]
        ).int()
        indices = torch.tensor(
            [s[0] for s in slots[num_spec_rows:]], dtype=torch.int32, device="cuda"
        )
        has_initial_state = torch.tensor([False, True], device="cuda")[
            : len(prefill_lens)
        ]
        prefill = _prefill_fields(qsl_cpu, 0, indices, has_initial_state)
        prefill.update(
            non_spec_query_start_loc=prefill["prefill_query_start_loc"],
            non_spec_state_indices_tensor=indices,
        )
    return GDNAttentionMetadata(
        num_prefills=len(prefill_lens),
        num_prefill_tokens=sum(prefill_lens),
        num_decodes=0,
        num_decode_tokens=0,
        num_spec_decodes=num_spec_rows,
        num_spec_decode_tokens=T * num_spec_rows,
        num_actual_tokens=sum(lens),
        spec_query_start_loc=torch.arange(
            0, T * num_spec_rows + 1, T, dtype=torch.int32, device="cuda"
        ),
        spec_state_indices_tensor=torch.tensor(
            slots[:num_spec_rows], dtype=torch.int32, device="cuda"
        ),
        spec_sequence_masks=is_spec.cuda(),
        spec_token_indx=token_is_spec.nonzero().flatten().cuda(),
        non_spec_token_indx=(~token_is_spec).nonzero().flatten().cuda(),
        num_accepted_tokens=torch.tensor(accepted, dtype=torch.int32, device="cuda"),
        **prefill,
    )


def _run_both(
    flashinfer: tuple[Glm5NextLinearAttention, VllmConfig],
    triton: tuple[Glm5NextLinearAttention, VllmConfig],
    meta: GDNAttentionMetadata,
    hidden: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Runs the step on both layers. Both run the same conv kernels, so the
    conv states must match exactly. Returns the outputs and recurrent states
    (FlashInfer's first)."""
    out_t = _forward(*triton, meta, hidden)
    out_f = _forward(*flashinfer, meta, hidden)
    (conv_t, state_t), (conv_f, state_f) = triton[0].kv_cache, flashinfer[0].kv_cache
    torch.testing.assert_close(conv_f, conv_t, atol=0, rtol=0)
    return out_f, out_t, state_f, state_t


@torch.inference_mode()
def test_backend_selection(model_dir):
    """`auto` runs GLM-5.3's decode shapes (64 heads at TP1, 16 at TP4) on
    FlashInfer on SM10x, keeps Triton for 8-head draft-verify rows, and an
    explicit `flashinfer` fails at startup where it is unsupported."""
    if not current_platform.is_device_capability_family(100):
        with pytest.raises(RuntimeError, match="SM10x"):
            _make_layer(model_dir, 64, decode="flashinfer")
        with pytest.raises(RuntimeError, match="SM100/SM103/SM107"):
            _make_layer(model_dir, 64, prefill="flashinfer")
        return
    for num_heads in (16, 64):
        layer, _ = _make_layer(model_dir, num_heads, decode="auto")
        assert layer.kda_decode_backend == "flashinfer"
        layer, _ = _make_layer(model_dir, num_heads, decode="auto", num_spec=2)
        assert layer.kda_decode_backend == "flashinfer"
    layer, _ = _make_layer(model_dir, 8, decode="auto", num_spec=2)
    assert layer.kda_decode_backend == "triton"
    with pytest.raises(RuntimeError, match="SM10x"):
        _make_layer(model_dir, 8, decode="flashinfer", num_spec=2)
    layer, _ = _make_layer(model_dir, 64, prefill="flashinfer")
    assert layer.kda_prefill_backend == "flashinfer"


@pytest.mark.parametrize("conv_state_layout", ["SD", "DS"], indirect=True)
@pytest.mark.parametrize(
    "state_dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"]
)
@pytest.mark.parametrize("num_heads", [16, 64])
@torch.inference_mode()
def test_decode_step_matches_triton(
    model_dir, num_heads, state_dtype, conv_state_layout
):
    flashinfer = _make_layer(model_dir, num_heads, "auto", state_dtype=state_dtype)
    _require_flashinfer_decode(flashinfer[0])
    triton = _make_layer(model_dir, num_heads, state_dtype=state_dtype)
    before = [cache.clone() for cache in triton[0].kv_cache]
    # Null rows (slot 0, also CUDA-graph padding) must not touch any cache.
    slots = [3, 0, 7, 11, 0, 19, 1, 22]
    meta = _non_spec_metadata([1] * len(slots), len(slots), slots, [True] * 8)
    out_f, out_t, state_f, state_t = _run_both(
        flashinfer, triton, meta, _hidden(len(slots))
    )
    tol = 2e-2 if state_dtype == torch.bfloat16 else 2e-3
    torch.testing.assert_close(state_f, state_t, atol=tol, rtol=tol)
    live = torch.tensor(slots) > 0
    torch.testing.assert_close(out_f[live], out_t[live], atol=3e-2, rtol=3e-2)
    untouched = [s for s in range(NUM_SLOTS) if s not in slots or s == 0]
    for cache, original in zip(flashinfer[0].kv_cache, before):
        torch.testing.assert_close(
            cache[untouched], original[untouched], atol=0, rtol=0
        )


@pytest.mark.parametrize("prefill", ["triton", "flashkda", "flashinfer"])
@torch.inference_mode()
def test_mixed_step_matches_triton(model_dir, workspace_init, prefill):
    """The decode rows of a mixed step go through the fused decode; the
    prefill rows (fresh and continued) and their states do not change."""
    num_heads = 16
    if prefill == "flashinfer":
        _require_flashinfer_prefill(torch.float32)
    # FlashKDA is the ``auto`` prefill backend where it is available.
    requested = "auto" if prefill == "flashkda" else prefill
    flashinfer = _make_layer(model_dir, num_heads, "auto", requested)
    _require_flashinfer_decode(flashinfer[0])
    if flashinfer[0].kda_prefill_backend != prefill:
        pytest.skip("FlashKDA is not available")
    triton = _make_layer(model_dir, num_heads, "triton", requested)
    decode_slots = [5, 2, 20, 9]
    n = len(decode_slots)
    query_lens = [1] * n + [37, 1, 130]
    slots = decode_slots + [12, 14, 17]
    meta = _non_spec_metadata(query_lens, n, slots, [True] * n + [False, True, True])
    out_f, out_t, state_f, state_t = _run_both(
        flashinfer, triton, meta, _hidden(sum(query_lens))
    )
    # Without the fused decode, FlashInfer's prefill also runs the decode rows
    # (as one-token sequences), and it is not batch invariant.
    tol = 1e-2 if prefill == "flashinfer" else 0
    torch.testing.assert_close(out_f[n:], out_t[n:], atol=tol, rtol=tol)
    prefill_slots = slots[n:]
    torch.testing.assert_close(
        state_f[prefill_slots], state_t[prefill_slots], atol=tol, rtol=tol
    )
    # The Triton path runs a mixed step's decode rows through the chunked
    # kernel, so they differ by chunked-vs-recurrent rounding.
    torch.testing.assert_close(out_f[:n], out_t[:n], atol=3e-2, rtol=3e-2)
    torch.testing.assert_close(
        state_f[decode_slots], state_t[decode_slots], atol=2e-2, rtol=2e-2
    )


@pytest.mark.parametrize("with_prefill", [False, True], ids=["verify", "mixed"])
@pytest.mark.parametrize(
    "state_dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"]
)
@torch.inference_mode()
def test_spec_decode_matches_triton(model_dir, state_dtype, with_prefill):
    num_heads, num_spec = 64, 2
    flashinfer = _make_layer(
        model_dir, num_heads, "auto", "triton", num_spec, state_dtype
    )
    _require_flashinfer_decode(flashinfer[0])
    triton = _make_layer(
        model_dir, num_heads, "triton", "triton", num_spec, state_dtype
    )
    # Three verify rows (the third a null row), then a fresh and a continued
    # prefill.
    slots = [[1, 2, 3], [4, 5, 6], [0, 0, 0], [9, 9, 9], [10, 10, 10]]
    meta = _spec_metadata(num_spec, [1, 3, 1], [21, 6] if with_prefill else [], slots)
    out_f, out_t, state_f, state_t = _run_both(
        flashinfer, triton, meta, _hidden(meta.num_actual_tokens)
    )
    tol = 2e-2 if state_dtype == torch.bfloat16 else 2e-3
    torch.testing.assert_close(state_f, state_t, atol=tol, rtol=tol)
    live = torch.ones(meta.num_actual_tokens, dtype=torch.bool)
    live[6:9] = False
    torch.testing.assert_close(out_f[live], out_t[live], atol=3e-2, rtol=3e-2)


@pytest.mark.parametrize(
    "query_lens", [[40, 1, 17, 3, 96], [1]], ids=["chunked", "one-token"]
)
@pytest.mark.parametrize(
    "state_dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"]
)
@torch.inference_mode()
def test_prefill_step_matches_triton(model_dir, state_dtype, query_lens):
    """FlashInfer's prefill updates the state pool in place at the slot
    indices, so it zeroes fresh sequences' slots itself and leaves other slots
    alone. A step whose only prefill row is one token takes the recurrent
    kernel (FlashInfer's prefill needs two tokens)."""
    _require_flashinfer_prefill(state_dtype)
    num_heads = 64
    # Fresh and continued sequences across the 16-token chunk boundary.
    slots = [3, 5, 8, 13, 21][: len(query_lens)]
    has_state = [False, True, True, False, True][: len(query_lens)]
    meta = _non_spec_metadata(query_lens, 0, slots, has_state)
    flashinfer = _make_layer(
        model_dir, num_heads, prefill="flashinfer", state_dtype=state_dtype
    )
    before = flashinfer[0].kv_cache[1].clone()
    triton = _make_layer(model_dir, num_heads, state_dtype=state_dtype)
    out_f, out_t, state_f, state_t = _run_both(
        flashinfer, triton, meta, _hidden(sum(query_lens))
    )
    tol = 3e-2 if state_dtype == torch.bfloat16 else 1e-2
    torch.testing.assert_close(state_f[slots], state_t[slots], atol=tol, rtol=tol)
    # Different chunked kernels: compare in norm.
    assert (out_f - out_t).float().norm() < 1e-2 * out_t.float().norm()
    # Only the sequences' slots (and the null slot 0) may change.
    untouched = [s for s in range(1, NUM_SLOTS) if s not in slots]
    torch.testing.assert_close(state_f[untouched], before[untouched], atol=0, rtol=0)


@torch.inference_mode()
def test_prefill_with_spec_rows(model_dir):
    """With draft-verify rows in the step, FlashInfer's prefill writes the
    prefill rows to their own buffer, scattered by `non_spec_token_indx`."""
    _require_flashinfer_prefill(torch.float32)
    num_heads, num_spec = 32, 2
    slots = [[1, 2, 3], [4, 5, 6], [7, 8, 9], [11, 11, 11], [14, 14, 14]]
    meta = _spec_metadata(num_spec, [1, 2, 3], [25, 9], slots)
    out_f, out_t, state_f, state_t = _run_both(
        _make_layer(model_dir, num_heads, "triton", "flashinfer", num_spec),
        _make_layer(model_dir, num_heads, "triton", "triton", num_spec),
        meta,
        _hidden(meta.num_actual_tokens),
    )
    assert (out_f - out_t).float().norm() < 1e-2 * out_t.float().norm()
    torch.testing.assert_close(state_f[1:], state_t[1:], atol=1e-2, rtol=1e-2)


@torch.inference_mode()
def test_prefill_syncs_once_per_step(model_dir):
    """FlashInfer's few-sequence prefill reads the int64 offsets to the host,
    memoized by tensor identity. The KDA layers of a step share one int64 copy
    of the offsets, so only the first layer blocks the host."""
    _require_flashinfer_prefill(torch.float32)
    first, second = (_make_layer(model_dir, 16, prefill="flashinfer") for _ in range(2))
    # As the builder does, before the step: both layers select the same kernels.
    meta = attach_conv1d_metadata(
        _non_spec_metadata([40, 17], 0, [3, 5], [False, True]), first[0]
    )
    hidden = _hidden(57)
    _run_layer(*first, meta, hidden)
    torch.cuda.set_sync_debug_mode("error")
    try:
        _run_layer(*second, meta, hidden)
    finally:
        torch.cuda.set_sync_debug_mode("default")


@pytest.mark.parametrize("num_decodes", [0, 3], ids=["prefill", "mixed"])
@torch.inference_mode()
def test_block_table_column_state_indices(model_dir, num_decodes):
    """A step without draft rows in an MTP deployment: the builder's slot
    indices are column 0 of the [N, 1 + num_spec] block table, a strided view.
    It matches the same step with contiguous indices."""
    _require_flashinfer_prefill(torch.float32)
    num_heads, num_spec = 32, 2
    query_lens = [1] * num_decodes + [40, 17, 96]
    slots = [2, 4, 6][:num_decodes] + [9, 12, 15]
    has_state = [True] * num_decodes + [False, True, True]
    hidden = _hidden(sum(query_lens))
    out = {}
    for width in (1, 1 + num_spec):
        meta = _non_spec_metadata(query_lens, num_decodes, slots, has_state, width)
        layer = _make_layer(model_dir, num_heads, "triton", "flashinfer", num_spec)
        out[width] = (_forward(*layer, meta, hidden), layer[0].kv_cache)
    assert meta.non_spec_state_indices_tensor is not None
    assert not meta.non_spec_state_indices_tensor.is_contiguous()
    torch.testing.assert_close(out[3][0], out[1][0], atol=0, rtol=0)
    for strided, contiguous in zip(out[3][1], out[1][1], strict=True):
        torch.testing.assert_close(strided, contiguous, atol=0, rtol=0)


def _refit(layer: Glm5NextLinearAttention, seed: int) -> None:
    """New conv and norm weights through their weight loaders, then the
    post-load hook, as a weight reload runs them."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    shard_shape = (layer.local_projection_size, 1, W)
    for shard_id in range(3):
        weight = 0.5 * torch.randn(shard_shape, device="cuda", generator=g)
        layer.conv1d.weight.weight_loader(layer.conv1d.weight, weight, shard_id)
    norm = 1 + 0.1 * torch.randn(D, device="cuda", generator=g)
    default_weight_loader(layer.o_norm.weight, norm)
    layer.process_weights_after_loading()


@torch.inference_mode()
def test_decode_cuda_graph_replay(model_dir):
    """A captured fused decode step replays with new inputs, slots and
    refitted weights: FlashInfer's conv and norm weights are refilled in place,
    at the addresses the graph captured."""
    num_heads, n = 32, 6
    captured = _make_layer(model_dir, num_heads, "auto")
    _require_flashinfer_decode(captured[0])
    eager = _make_layer(model_dir, num_heads, "auto")
    meta = _non_spec_metadata([1] * n, n, [1, 2, 3, 4, 5, 6], [True] * n)
    hidden = _hidden(n, seed=1)
    _forward(*captured, meta, hidden)
    _forward(*eager, meta, hidden)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = _forward(*captured, meta, hidden)

    new_hidden = _hidden(n, seed=2)
    hidden.copy_(new_hidden)
    slots = [7, 0, 9, 10, 11, 12]
    assert meta.non_spec_state_indices_tensor is not None
    meta.non_spec_state_indices_tensor.copy_(torch.tensor(slots))
    for layer, _ in (captured, eager):
        _refit(layer, seed=3)
    graph.replay()
    expected = _forward(*eager, meta, new_hidden)
    live = torch.tensor(slots) > 0
    torch.testing.assert_close(out[live], expected[live], atol=0, rtol=0)
    for replayed, reference in zip(captured[0].kv_cache, eager[0].kv_cache):
        torch.testing.assert_close(replayed, reference, atol=0, rtol=0)


@pytest.mark.parametrize(
    "conv1d",
    [
        None,
        pytest.param(("flashinfer", "flashinfer"), marks=requires_flashinfer_conv1d),
    ],
    ids=["default", "flashinfer"],
)
@pytest.mark.parametrize("num_spec", [0, 2])
@torch.inference_mode()
def test_glm5next_kda_conv1d_selection(model_dir, conv1d, num_spec):
    """The layer selects Triton's conv1d kernels by default and FlashInfer's
    when asked; its own fused paths (the planar prefill conv and FlashInfer's
    fused decode) resolve as they do with Triton's, and the fused decode runs
    a mixed step's decodes only without speculative decoding."""
    layer, _ = _make_layer(model_dir, 16, "auto", num_spec=num_spec, conv1d=conv1d)
    kernels = (layer.conv_prefill_kernel, layer.conv_decode_kernel)
    if conv1d is None:
        assert kernels == (TritonConv1dPrefillKernel, TritonConv1dDecodeKernel)
    else:
        assert kernels == (FlashInferConv1dPrefillKernel, FlashInferConv1dDecodeKernel)
    assert layer.fuses_mixed_step_decodes == (
        layer.kda_decode_backend == "flashinfer" and num_spec == 0
    )
    if conv1d is not None:
        triton, _ = _make_layer(model_dir, 16, "auto", num_spec=num_spec)
        for option in ("kda_prefill_conv", "kda_decode_backend"):
            assert getattr(layer, option) == getattr(triton, option)
        assert layer.fuses_mixed_step_decodes == triton.fuses_mixed_step_decodes


# (decode rows, prefill lengths, speculative tokens). The first prefill is
# fresh, the others continue. FlashInfer's conv1d prefill handles up to 32
# sequences in one launch variant and more in another.
CONV1D_STEPS = {
    "prefill": (0, [300, 40], 0),
    "mixed": (3, [64, 5], 0),
    "mixed_over_32_seqs": (40, [33, 7], 0),
    "decode": (4, [], 0),
    "spec_verify": (3, [21], 2),
}
CONV1D_NUM_SLOTS = 48


def _builder_step(
    layer: Glm5NextLinearAttention,
    vllm_config: VllmConfig,
    num_decodes: int,
    prefill_lens: list[int],
    num_spec: int,
) -> GDNAttentionMetadata:
    """The step's metadata from GDN's metadata builder, without prefix caching
    and so without prefill checkpoints. Each request's `1 + num_spec` state
    slots follow the null slot 0 and the requests before it."""
    vllm_config.cache_config.enable_prefix_caching = False
    device = torch.device("cuda")
    batch = BatchSpec(
        seq_lens=[64] * num_decodes
        + [n + 37 * (i > 0) for i, n in enumerate(prefill_lens)],
        query_lens=[1 + num_spec] * num_decodes + prefill_lens,
    )
    width = 1 + num_spec
    common = create_common_attn_metadata(batch, 16, device)
    common = common.replace(
        block_table_tensor=1
        + torch.arange(batch.batch_size * width, dtype=torch.int32, device=device).view(
            batch.batch_size, width
        )
    )
    builder = GDNAttentionMetadataBuilder(
        MambaSpec(
            block_size=16,
            shapes=tuple(cache.shape[1:] for cache in layer.kv_cache),
            dtypes=tuple(cache.dtype for cache in layer.kv_cache),
        ),
        [PREFIX],
        vllm_config,
        device,
    )
    kwargs: dict[str, Any] = {}
    if num_spec:
        kwargs["num_decode_draft_tokens_cpu"] = torch.tensor(
            [num_spec] * num_decodes + [-1] * len(prefill_lens), dtype=torch.int32
        )
        kwargs["num_accepted_tokens"] = torch.tensor(
            [1 + i % width for i in range(batch.batch_size)],
            dtype=torch.int32,
            device=device,
        )
    with set_current_vllm_config(vllm_config):
        return builder.build(0, common, **kwargs)


@requires_flashinfer_conv1d
@pytest.mark.parametrize("step", list(CONV1D_STEPS))
@torch.inference_mode()
def test_flashinfer_conv1d_matches_triton_in_glm5next_kda_layer(
    model_dir, workspace_init, step
):
    """A layer asked for FlashInfer's conv1d runs it for prefills, mixed steps,
    decodes and draft-verify rows, matching Triton's conv1d. Both layers run
    the recurrence on Triton."""
    num_decodes, prefill_lens, num_spec = CONV1D_STEPS[step]
    outputs, caches = [], []
    for conv1d in (("triton", "triton"), ("flashinfer", "flashinfer")):
        layer, vllm_config = _make_layer(
            model_dir,
            16,
            num_spec=num_spec,
            conv1d=conv1d,
            num_slots=CONV1D_NUM_SLOTS,
        )
        # The selected prefill kernel, not the planar conv, whatever the step.
        layer.kda_prefill_conv = "causal_conv1d"
        meta = _builder_step(layer, vllm_config, num_decodes, prefill_lens, num_spec)
        hidden = _hidden(meta.num_actual_tokens)
        outputs.append(_run_layer(layer, vllm_config, meta, hidden))
        caches.append(layer.kv_cache)
    assert layer.conv_prefill_kernel is FlashInferConv1dPrefillKernel
    assert layer.conv_decode_kernel is FlashInferConv1dDecodeKernel

    (conv_t, state_t), (conv_f, state_f) = caches
    torch.testing.assert_close(conv_f, conv_t, atol=0, rtol=0)
    torch.testing.assert_close(outputs[1], outputs[0], atol=6e-2, rtol=6e-2)
    torch.testing.assert_close(state_f, state_t, atol=6e-2, rtol=6e-2)


@requires_flashinfer_conv1d
@pytest.mark.parametrize("step", ["mixed", "mixed_over_32_seqs"])
@torch.inference_mode()
def test_flashinfer_conv1d_prefill_with_fused_decode_matches_triton(
    model_dir, workspace_init, step
):
    """In a mixed step whose decodes FlashInfer's fused KDA decode runs, the
    selected conv1d prefill kernel gets only the prefill rows, so it never
    advances a decode row's conv state a second time: FlashInfer's conv1d
    matches Triton's on every slot, and the null slot stays as it was."""
    num_decodes, prefill_lens, _ = CONV1D_STEPS[step]
    outputs, caches = [], []
    for conv1d in (("triton", "triton"), ("flashinfer", "triton")):
        layer, vllm_config = _make_layer(
            model_dir, 16, "auto", conv1d=conv1d, num_slots=CONV1D_NUM_SLOTS
        )
        assert layer.kda_decode_backend == "flashinfer"
        layer.kda_prefill_conv = "causal_conv1d"
        null_slot = [cache[0].clone() for cache in layer.kv_cache]
        meta = _builder_step(layer, vllm_config, num_decodes, prefill_lens, 0)
        assert meta.conv1d_prefill is None
        assert meta.conv1d_prefill_no_decodes is not None
        hidden = _hidden(meta.num_actual_tokens)
        outputs.append(_run_layer(layer, vllm_config, meta, hidden))
        caches.append(layer.kv_cache)
        for cache, before in zip(layer.kv_cache, null_slot):
            torch.testing.assert_close(cache[0], before, atol=0, rtol=0)
    assert layer.conv_prefill_kernel is FlashInferConv1dPrefillKernel

    (conv_t, state_t), (conv_f, state_f) = caches
    torch.testing.assert_close(conv_f, conv_t, atol=0, rtol=0)
    torch.testing.assert_close(outputs[1], outputs[0], atol=6e-2, rtol=6e-2)
    torch.testing.assert_close(state_f, state_t, atol=6e-2, rtol=6e-2)
