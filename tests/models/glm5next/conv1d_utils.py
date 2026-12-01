# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GDN metadata built by hand for a GLM-5.3-Flash KDA layer, given the conv1d
objects the metadata builder would attach for the layer's kernels."""

from dataclasses import replace

from vllm.models.glm5next.common.kda import Glm5NextLinearAttention
from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata


def attach_conv1d_metadata(
    meta: GDNAttentionMetadata, layer: Glm5NextLinearAttention
) -> GDNAttentionMetadata:
    """`meta` with `layer`'s conv1d objects, built as `GDNAttentionMetadataBuilder`
    builds them for an unpadded step, without decode buffers."""
    prefill_kernel, decode_kernel = layer.conv_prefill_kernel, layer.conv_decode_kernel
    assert prefill_kernel is not None and decode_kernel is not None
    conv1d_prefill = conv1d_prefill_no_decodes = conv1d_decode = None
    spec = meta.spec_sequence_masks is not None
    if meta.num_prefills > 0:
        if (
            layer.fuses_mixed_step_decodes
            and not spec
            and meta.num_decodes > 0
            and meta.checkpoint is None
        ):
            assert meta.prefill_query_start_loc is not None
            assert meta.prefill_state_indices is not None
            assert meta.prefill_has_initial_state is not None
            conv1d_prefill_no_decodes = prefill_kernel.prepare_metadata(
                meta.prefill_query_start_loc,
                meta.prefill_query_start_loc.cpu(),
                meta.prefill_state_indices,
                meta.prefill_has_initial_state,
            )
        else:
            assert meta.non_spec_query_start_loc is not None
            assert meta.non_spec_state_indices_tensor is not None
            assert meta.has_initial_state is not None
            conv1d_prefill = prefill_kernel.prepare_metadata(
                meta.non_spec_query_start_loc,
                meta.non_spec_query_start_loc.cpu(),
                meta.non_spec_state_indices_tensor,
                meta.has_initial_state,
            )
    if spec:
        assert meta.spec_state_indices_tensor is not None
        conv1d_decode = decode_kernel.prepare_metadata(
            None,
            meta.spec_state_indices_tensor[:, 0],
            meta.spec_query_start_loc,
            meta.num_accepted_tokens,
            False,
        )
    elif meta.num_prefills == 0 and meta.num_decodes > 0:
        assert meta.non_spec_state_indices_tensor is not None
        conv1d_decode = decode_kernel.prepare_metadata(
            None,
            meta.non_spec_state_indices_tensor[: meta.num_actual_tokens],
            None,
            None,
            False,
        )
    return replace(
        meta,
        conv1d_prefill=conv1d_prefill,
        conv1d_prefill_no_decodes=conv1d_prefill_no_decodes,
        conv1d_decode=conv1d_decode,
    )
