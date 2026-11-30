# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kimi's in-tree KDA layer on the per-layer causal conv1d kernels."""

import pytest
import torch

from tests.v1.attention.utils import (
    BatchSpec,
    create_common_attn_metadata,
    create_vllm_config,
)
from vllm.config import set_current_vllm_config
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
from vllm.model_executor.layers.mamba.gdn.kimi_gdn_linear_attn import (
    KimiGatedDeltaNetAttention,
)
from vllm.platforms import current_platform
from vllm.transformers_utils.configs.kimi_linear import KimiLinearConfig
from vllm.utils.torch_utils import set_default_torch_dtype
from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadataBuilder
from vllm.v1.kv_cache_interface import MambaSpec

pytestmark = pytest.mark.skipif(
    not current_platform.is_cuda(), reason="KDA layer kernels require CUDA"
)

BLOCK_SIZE = 16
HEADS, HEAD_DIM = 4, 128
PROJECTION = HEADS * HEAD_DIM


def _build_layer(conv1d_backend):
    cfg = create_vllm_config(
        model_name="Qwen/Qwen3.5-0.8B", block_size=BLOCK_SIZE, dtype="bfloat16"
    )
    cfg.cache_config.enable_prefix_caching = False
    cfg.mamba_config.conv1d_prefill_backend = conv1d_backend
    cfg.mamba_config.conv1d_decode_backend = conv1d_backend
    config = KimiLinearConfig(
        hidden_size=64,
        linear_attn_config={
            "kda_layers": [1],
            "full_attn_layers": [],
            "head_dim": HEAD_DIM,
            "num_heads": HEADS,
            "short_conv_kernel_size": 4,
        },
    )
    with (
        set_current_vllm_config(cfg),
        torch.device("cuda"),
        set_default_torch_dtype(torch.bfloat16),
    ):
        layer = KimiGatedDeltaNetAttention(config, cfg, prefix="model.layers.0.attn")
    return cfg, layer


def _step(layer, cfg, batch, pools, weights):
    """Load the weights and state pools into `layer` and build its metadata for
    `batch`, with block 0 the null slot."""
    device = torch.device("cuda")
    layer.conv1d.weight.data.copy_(weights[0])
    layer.A_log.data.copy_(weights[1])
    layer.dt_bias.data.copy_(weights[2])
    layer.o_norm.weight.data.copy_(weights[3])
    layer.kv_cache = tuple(pool.clone() for pool in pools)
    common = create_common_attn_metadata(
        batch, BLOCK_SIZE, device, arange_block_indices=True
    )
    common = common.replace(block_table_tensor=common.block_table_tensor + 1)
    builder = GDNAttentionMetadataBuilder(
        MambaSpec(
            block_size=BLOCK_SIZE,
            shapes=tuple(pool.shape[1:] for pool in pools),
            dtypes=tuple(pool.dtype for pool in pools),
        ),
        [layer.prefix],
        cfg,
        device,
    )
    with set_current_vllm_config(cfg):
        return builder.build(0, common)


def _forward(layer, cfg, meta, projected, g1, g2):
    """Run the layer's attention on q/k/v and beta rows of `projected`, as its
    projection lays them out."""
    out = torch.zeros(
        1, projected.shape[0], HEADS, HEAD_DIM, dtype=torch.bfloat16, device="cuda"
    )
    mixed_qkv, beta, _ = projected.split([3 * PROJECTION, HEADS, HEAD_DIM], dim=-1)
    with set_current_vllm_config(cfg), set_forward_context({layer.prefix: meta}, cfg):
        layer._forward(mixed_qkv, g1, g2, beta.unsqueeze(0), out)
    return out


def _inputs(layer, batch):
    torch.manual_seed(0)
    device = torch.device("cuda")
    num_tokens = batch.compute_num_tokens()
    pool_size = 2 + len(batch.seq_lens) * (-(-max(batch.seq_lens) // BLOCK_SIZE) + 1)
    pools = tuple(
        torch.randn(pool_size, *shape, dtype=dtype, device=device) * 0.05
        for shape, dtype in zip(layer.get_state_shape(), layer.get_state_dtype())
    )
    weights = (
        torch.randn_like(layer.conv1d.weight) * 0.1,
        torch.randn_like(layer.A_log) * 0.1,
        torch.randn_like(layer.dt_bias) * 0.1,
        torch.randn_like(layer.o_norm.weight),
    )
    projected = (
        torch.randn(
            num_tokens,
            3 * PROJECTION + HEADS + HEAD_DIM,
            dtype=torch.bfloat16,
            device=device,
        )
        * 0.1
    )
    g1 = torch.randn(1, num_tokens, HEADS, HEAD_DIM, device=device) * 0.1
    g2 = torch.randn(num_tokens, HEADS, HEAD_DIM, device=device) * 0.1
    return pools, weights, projected, g1.bfloat16(), g2.bfloat16()


def test_kimi_kda_selects_triton_conv1d_by_default(dist_init):
    _, layer = _build_layer(None)
    assert layer.conv_prefill_kernel is TritonConv1dPrefillKernel
    assert layer.conv_decode_kernel is TritonConv1dDecodeKernel


@pytest.mark.skipif(
    not (
        current_platform.is_cuda()
        and current_platform.get_device_capability() in ((10, 0), (10, 3))
        and FlashInferConv1dPrefillKernel.is_available()
    ),
    reason="FlashInfer conv1d needs compute capability 10.0 or 10.3",
)
@pytest.mark.parametrize(
    "num_decodes,prefill_lens",
    [(0, [512, 300]), (3, [64, 5]), (40, [33, 7]), (4, [])],
    ids=["prefill", "mixed", "mixed_over_32_seqs", "decode"],
)
@torch.inference_mode()
def test_flashinfer_conv1d_matches_triton_in_kimi_kda_layer(
    dist_init, num_decodes, prefill_lens
):
    """A Kimi KDA layer asked for FlashInfer's conv1d runs it for its prefills
    (on the q, k and v views of its packed state), decodes and mixed steps,
    matching the Triton conv."""
    batch = BatchSpec(
        seq_lens=[64] * num_decodes + [length + 37 for length in prefill_lens],
        query_lens=[1] * num_decodes + list(prefill_lens),
    )
    outputs, conv_states, ssm_states = [], [], []
    for backend in (None, MambaBackendEnum.FLASHINFER):
        cfg, layer = _build_layer(backend)
        pools, weights, projected, g1, g2 = _inputs(layer, batch)
        meta = _step(layer, cfg, batch, pools, weights)
        outputs.append(_forward(layer, cfg, meta, projected, g1, g2))
        conv_states.append(layer.kv_cache[0])
        ssm_states.append(layer.kv_cache[1])
    assert layer.conv_prefill_kernel is FlashInferConv1dPrefillKernel
    assert layer.conv_decode_kernel is FlashInferConv1dDecodeKernel

    torch.testing.assert_close(conv_states[1], conv_states[0], atol=0, rtol=0)
    torch.testing.assert_close(outputs[1], outputs[0], atol=6e-2, rtol=6e-2)
    torch.testing.assert_close(ssm_states[1], ssm_states[0], atol=6e-2, rtol=6e-2)


@torch.inference_mode()
def test_kimi_kda_decode_leaves_beta_and_gates_intact(dist_init):
    """Triton's decode conv writes its output over the q/k/v rows of the
    projection; the beta and gate columns next to them stay as they were."""
    batch = BatchSpec(seq_lens=[64] * 4, query_lens=[1] * 4)
    cfg, layer = _build_layer(None)
    pools, weights, projected, g1, g2 = _inputs(layer, batch)
    meta = _step(layer, cfg, batch, pools, weights)
    siblings = projected[:, 3 * PROJECTION :].clone()

    _forward(layer, cfg, meta, projected, g1, g2)

    torch.testing.assert_close(projected[:, 3 * PROJECTION :], siblings, atol=0, rtol=0)
