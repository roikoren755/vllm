# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GDP prefill (the mixer's `gdp_prefill`) and FlashInfer's decode/verify
kernel in the mixer's argument layout, against the recurrence: per token the
state decays once, takes `num_householder` beta-gated delta steps, and is read
out with the query."""

import pytest
import torch
import torch.nn.functional as F

from tests.v1.attention.utils import (
    BatchSpec,
    create_common_attn_metadata,
    create_vllm_config,
)
from vllm.config import get_current_vllm_config, set_current_vllm_config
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
from vllm.models.nemotron_shortcut.nvidia.gdp import (
    NemotronShortcutGDPMixer,
    gdp_prefill,
    missing_gdp_kernels,
)
from vllm.platforms import current_platform
from vllm.utils.torch_utils import set_default_torch_dtype
from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadataBuilder
from vllm.v1.kv_cache_interface import MambaSpec

from .utils import build, make_config

pytestmark = pytest.mark.skipif(
    not current_platform.is_cuda()
    or not any(current_platform.is_device_capability(cap) for cap in (90, 100, 103))
    or bool(missing_gdp_kernels()),
    reason="needs FlashInfer's GDP kernels on SM90 or SM10x",
)
KEY, VALUE = 128, 64  # the head widths the decode kernel serves


@pytest.fixture(autouse=True)
def _forward_context(dist_init, workspace_init):
    with torch.inference_mode(), set_forward_context(None, get_current_vllm_config()):
        yield


def _mixer(heads: int) -> NemotronShortcutGDPMixer:
    config = make_config(
        gdp_num_heads=heads,
        gdp_num_groups=heads,
        gdp_head_dim=VALUE,
        gdp_key_head_dim=KEY,
    )
    return build(lambda: NemotronShortcutGDPMixer(config, prefix="gdp"))


def _normalize(x: torch.Tensor) -> torch.Tensor:
    x = x.float()
    return x * torch.rsqrt(x.square().sum(-1, keepdim=True) + 1e-6)


def _step(mixer, state, q, k, v, a, b, l2norm: bool = True):
    """One token of the recurrence over `state` [rows, heads, VALUE, KEY]."""
    norm = _normalize if l2norm else torch.Tensor.float
    decay = (-mixer.A_log.exp() * F.softplus(a.float() + mixer.dt_bias)).exp()
    state *= decay[:, :, None, None]
    for j in range(mixer.num_householder):
        key = norm(k[:, j])
        residual = v[:, j].float() - (state * key[:, :, None]).sum(-1)
        beta = b[:, j].float().sigmoid()[:, :, None]
        state += (beta * residual)[:, :, :, None] * key[:, :, None]
    return (state * norm(q)[:, :, None]).sum(-1) / KEY**0.5


@pytest.mark.parametrize("heads", [4, 10, 24])
@pytest.mark.parametrize("width", [1, 4, 8, 16])
@pytest.mark.parametrize("batch", [1, 8])
def test_decode_kernel_matches_recurrence_and_scatter(width, batch, heads):
    """Decode and verify keep every accepted token's state snapshot, skip
    unallocated (-1) slots and leave the other slots alone, also in a graph."""
    from flashinfer.cake_gdp import cake_gated_delta_product_mtp

    mixer = _mixer(heads)
    device = mixer.A_log.device
    torch.manual_seed(123)
    heads, n = mixer.num_heads, mixer.num_householder
    q = torch.randn(batch, width, heads, KEY, device=device, dtype=torch.bfloat16)
    k = torch.randn(batch, width, n, heads, KEY, device=device, dtype=q.dtype)
    v = torch.randn(batch, width, n, heads, VALUE, device=device, dtype=q.dtype)
    a = torch.randn(batch, width, heads, device=device, dtype=q.dtype)
    b = torch.randn(batch, width, n, heads, device=device, dtype=q.dtype)
    pool = torch.randn(batch * (width + 1) + 1, heads, VALUE, KEY, device=device)
    original = pool.clone()
    read = torch.arange(1, batch + 1, device=device, dtype=torch.int32)
    slots = torch.arange(
        batch + 1, batch * (width + 1) + 1, device=device, dtype=torch.int32
    ).reshape(batch, width)
    slots[-1, -1] = -1  # an unallocated snapshot, as in a ragged window
    state = original[read.long()].clone()
    expected_pool = original.clone()
    expected = torch.empty_like(v[:, :, 0], dtype=torch.float32)
    for t in range(width):
        expected[:, t] = _step(
            mixer, state, q[:, t], k[:, t], v[:, t], a[:, t], b[:, t]
        )
        valid = slots[:, t] >= 0
        expected_pool[slots[valid, t].long()] = state[valid]

    def run(out):
        return cake_gated_delta_product_mtp(
            q,
            k,
            v,
            pool,
            read,
            mixer.A_log.float(),
            a,
            mixer.dt_bias.float(),
            b,
            output=out,
            ssm_state_indices=slots,
            disable_state_update=False,
            use_qk_l2norm=True,
        )

    out = torch.full_like(v[:, :, 0], float("nan"))
    actual, returned_pool = run(out)
    assert actual.data_ptr() == out.data_ptr()
    assert returned_pool.data_ptr() == pool.data_ptr()
    torch.testing.assert_close(actual.float(), expected, atol=2e-3, rtol=2e-2)
    torch.testing.assert_close(pool, expected_pool, atol=2e-4, rtol=2e-3)
    torch.testing.assert_close(pool[0], original[0], atol=0, rtol=0)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run(out)
    pool.copy_(original)
    graph.replay()
    torch.accelerator.synchronize()
    torch.testing.assert_close(out.float(), expected, atol=2e-3, rtol=2e-2)
    torch.testing.assert_close(pool, expected_pool, atol=2e-4, rtol=2e-3)


@pytest.mark.parametrize("heads", [4, 24])
@pytest.mark.parametrize("lengths", [(1,), (7, 130), (64, 1, 200)])
def test_prefill_kernel_matches_recurrence(lengths, heads):
    """Prefill over packed sequences of different lengths, from initial
    states, with each token's Householder steps on dim 1."""
    mixer = _mixer(heads)
    device = mixer.A_log.device
    torch.manual_seed(7)
    heads, n, tokens = mixer.num_heads, mixer.num_householder, sum(lengths)
    q = _normalize(torch.randn(tokens, heads, KEY, device=device)).bfloat16()
    k = _normalize(torch.randn(tokens, n, heads, KEY, device=device)).bfloat16()
    v = torch.randn(tokens, n, heads, VALUE, device=device, dtype=torch.bfloat16)
    a = torch.randn(tokens, heads, device=device, dtype=torch.bfloat16)
    b = torch.randn(tokens, n, heads, device=device, dtype=torch.bfloat16)
    initial = torch.randn(len(lengths), heads, VALUE, KEY, device=device) * 0.1
    starts = torch.tensor([0, *lengths], device=device).cumsum(0).to(torch.int32)
    decay = -mixer.A_log.float().exp() * F.softplus(a.float() + mixer.dt_bias)
    out, last = gdp_prefill(
        q, k, v, decay, b.float().sigmoid(), initial.clone(), starts
    )
    expected = torch.empty(tokens, heads, VALUE, device=device)
    for request, (start, stop) in enumerate(zip(starts[:-1], starts[1:])):
        state = initial[request : request + 1].clone()
        for t in range(int(start), int(stop)):
            row = slice(t, t + 1)
            expected[row] = _step(
                mixer, state, q[row], k[row], v[row], a[row], b[row], l2norm=False
            )
        # The kernel sums in chunks, the reference token by token: over 200
        # tokens a few state entries drift by ~2.5e-3.
        torch.testing.assert_close(last[request], state[0], atol=5e-3, rtol=2e-2)
    torch.testing.assert_close(out.float(), expected, atol=2e-2, rtol=2e-2)


def _conv1d_arm(conv1d_backend, batch):
    """A GDP mixer selecting this conv1d backend, with seeded state pools and
    its metadata for `batch`; block 0 is the null slot."""
    block_size = 16
    cfg = create_vllm_config(
        model_name="Qwen/Qwen3.5-0.8B", block_size=block_size, dtype="bfloat16"
    )
    cfg.cache_config.enable_prefix_caching = False
    cfg.mamba_config.conv1d_prefill_backend = conv1d_backend
    cfg.mamba_config.conv1d_decode_backend = conv1d_backend
    config = make_config(
        gdp_num_heads=4, gdp_num_groups=4, gdp_head_dim=VALUE, gdp_key_head_dim=KEY
    )
    with set_current_vllm_config(cfg), set_default_torch_dtype(torch.bfloat16):
        mixer = build(
            lambda: NemotronShortcutGDPMixer(
                config,
                model_config=cfg.model_config,
                cache_config=cfg.cache_config,
                prefix="gdp",
            )
        )
    device = torch.device("cuda")
    common = create_common_attn_metadata(
        batch, block_size, device, arange_block_indices=True
    )
    common = common.replace(block_table_tensor=common.block_table_tensor + 1)
    pool_size = int(common.block_table_tensor.max().item()) + 1
    generator = torch.Generator(device=device).manual_seed(1)
    shapes, dtypes = tuple(mixer.get_state_shape()), mixer.get_state_dtype()
    mixer.kv_cache = tuple(
        torch.randn(pool_size, *shape, dtype=dtype, device=device, generator=generator)
        * 0.05
        for shape, dtype in zip(shapes, dtypes)
    )
    builder = GDNAttentionMetadataBuilder(
        MambaSpec(block_size=block_size, shapes=shapes, dtypes=dtypes),
        [mixer.prefix],
        cfg,
        device,
    )
    with set_current_vllm_config(cfg):
        meta = builder.build(0, common)
    return cfg, mixer, meta


def test_gdp_selects_triton_conv1d_by_default():
    _, mixer, _ = _conv1d_arm(None, BatchSpec(seq_lens=[8], query_lens=[8]))
    assert mixer.conv_prefill_kernel is TritonConv1dPrefillKernel
    assert mixer.conv_decode_kernel is TritonConv1dDecodeKernel


@pytest.mark.skipif(
    current_platform.get_device_capability() not in ((10, 0), (10, 3))
    or not FlashInferConv1dPrefillKernel.is_available(),
    reason="FlashInfer conv1d needs compute capability 10.0 or 10.3",
)
@pytest.mark.parametrize(
    "num_decodes,prefill_lens",
    [(0, [512, 300]), (3, [64, 5]), (40, [33, 7]), (4, [])],
    ids=["prefill", "mixed", "mixed_over_32_seqs", "decode"],
)
def test_flashinfer_conv1d_matches_triton_in_gdp_mixer(num_decodes, prefill_lens):
    """A GDP mixer asked for FlashInfer's conv1d runs it for its prefills,
    decodes and mixed steps, matching the Triton conv."""
    batch = BatchSpec(
        seq_lens=[64] * num_decodes + [length + 37 for length in prefill_lens],
        query_lens=[1] * num_decodes + list(prefill_lens),
    )
    outputs, states = [], []
    for backend in (None, MambaBackendEnum.FLASHINFER):
        cfg, mixer, meta = _conv1d_arm(backend, batch)
        generator = torch.Generator(device="cuda").manual_seed(2)
        projected = (
            torch.randn(
                batch.compute_num_tokens(),
                mixer.in_proj.output_size_per_partition,
                dtype=torch.bfloat16,
                device="cuda",
                generator=generator,
            )
            * 0.1
        )
        with set_forward_context({mixer.prefix: meta}, cfg):
            outputs.append(mixer.forward_projected(projected))
        states.append(mixer.kv_cache)
    assert mixer.conv_prefill_kernel is FlashInferConv1dPrefillKernel
    assert mixer.conv_decode_kernel is FlashInferConv1dDecodeKernel

    torch.testing.assert_close(states[1][0], states[0][0], atol=0, rtol=0)
    torch.testing.assert_close(outputs[1], outputs[0], atol=6e-2, rtol=6e-2)
    torch.testing.assert_close(states[1][1], states[0][1], atol=6e-2, rtol=6e-2)
