# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Bailing-V3's KDA layer on the per-layer causal conv1d kernels."""

import pytest
import torch
from transformers import PreTrainedConfig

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
from vllm.model_executor.models.bailing_moe_v3 import BailingMoeV3KimiDeltaAttention
from vllm.platforms import current_platform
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
    config = PreTrainedConfig(
        hidden_size=64,
        head_dim=HEAD_DIM,
        num_attention_heads=HEADS,
        short_conv_kernel_size=4,
        rms_norm_eps=1e-6,
        no_kda_lora=True,
    )
    with (
        set_current_vllm_config(cfg),
        torch.device("cuda"),
        set_default_torch_dtype(torch.bfloat16),
    ):
        layer = BailingMoeV3KimiDeltaAttention(
            config,
            prefix="model.layers.0.attention",
            model_config=cfg.model_config,
            cache_config=cfg.cache_config,
        )
    return cfg, layer


def _inputs(layer, batch):
    torch.manual_seed(0)
    device = torch.device("cuda")
    num_tokens = batch.compute_num_tokens()
    pool_size = 2 + len(batch.seq_lens) * (-(-max(batch.seq_lens) // BLOCK_SIZE) + 1)
    pools = tuple(
        torch.randn(pool_size, *shape, dtype=dtype, device=device) * 0.05
        for shape, dtype in zip(layer.get_state_shape(), layer.get_state_dtype())
    )
    weights = tuple(
        torch.randn_like(conv.weight) * 0.1
        for conv in (layer.q_conv1d, layer.k_conv1d, layer.v_conv1d)
    )
    # q, k, v and beta logits, as the qkvb projection lays them out.
    projected = (
        torch.randn(
            num_tokens, 3 * PROJECTION + HEADS, dtype=torch.bfloat16, device=device
        )
        * 0.1
    )
    g1 = -torch.rand(1, num_tokens, HEADS, HEAD_DIM, device=device) * 0.5
    return pools, weights, projected, g1


def _step(layer, cfg, batch, pools, weights):
    """Load the conv weights and state pools into `layer` and build its metadata
    for `batch`, with block 0 the null slot."""
    device = torch.device("cuda")
    for conv, weight in zip((layer.q_conv1d, layer.k_conv1d, layer.v_conv1d), weights):
        conv.weight.data.copy_(weight)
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


def _forward(layer, cfg, meta, projected, g1):
    out = torch.zeros(
        1, projected.shape[0], HEADS, HEAD_DIM, dtype=torch.bfloat16, device="cuda"
    )
    q, k, v, beta_logits = projected.split([PROJECTION] * 3 + [HEADS], dim=-1)
    beta = beta_logits.float().sigmoid().unsqueeze(0)
    with set_current_vllm_config(cfg), set_forward_context({layer.prefix: meta}, cfg):
        layer._forward(q, k, v, g1, beta, out)
    return out


def test_bailing_v3_kda_selects_triton_conv1d_by_default(dist_init):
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
def test_flashinfer_conv1d_matches_triton_in_bailing_v3_kda_layer(
    dist_init, num_decodes, prefill_lens
):
    """A Bailing-V3 KDA layer asked for FlashInfer's conv1d runs it on the q, k
    and v chunks of its state, for prefills, decodes and mixed steps, matching
    the Triton conv."""
    batch = BatchSpec(
        seq_lens=[64] * num_decodes + [length + 37 for length in prefill_lens],
        query_lens=[1] * num_decodes + list(prefill_lens),
    )
    outputs, conv_states, ssm_states = [], [], []
    for backend in (None, MambaBackendEnum.FLASHINFER):
        cfg, layer = _build_layer(backend)
        pools, weights, projected, g1 = _inputs(layer, batch)
        meta = _step(layer, cfg, batch, pools, weights)
        outputs.append(_forward(layer, cfg, meta, projected, g1))
        conv_states.append(layer.kv_cache[0])
        ssm_states.append(layer.kv_cache[1])
    assert layer.conv_prefill_kernel is FlashInferConv1dPrefillKernel
    assert layer.conv_decode_kernel is FlashInferConv1dDecodeKernel

    torch.testing.assert_close(conv_states[1], conv_states[0], atol=0, rtol=0)
    torch.testing.assert_close(outputs[1], outputs[0], atol=6e-2, rtol=6e-2)
    torch.testing.assert_close(ssm_states[1], ssm_states[0], atol=6e-2, rtol=6e-2)
