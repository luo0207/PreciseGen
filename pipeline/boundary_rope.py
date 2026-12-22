"""Shared Boundary RoPE operations for training and generation."""
import math

import torch
import torch.nn.functional as F


def rotate_query_spatial_offset(q, delta_h, delta_w, inv_freq):
    """Q is already rotated, [B,H,P,D]; retain sequence-position channels.

    Follow the existing non-interleaved half-pair convention. FP32 angles and
    rotation limit roundoff from applying a second rotation to BF16 Q.
    """
    q_t, q_hw = q.chunk(2, dim=-1)
    q_h, q_w = q_hw.chunk(2, dim=-1)
    if q_h.shape[-1] != 2 * inv_freq.numel():
        raise ValueError("boundary RoPE requires full spatial rotary dimensions")
    dtype = torch.float64 if q.dtype == torch.float64 else torch.float32

    def rotate(part, offsets):
        angles = offsets.to(dtype)[:, None] * inv_freq.to(device=q.device, dtype=dtype)[None, :]
        cos, sin = angles.cos(), angles.sin()
        first, second = part.to(dtype).chunk(2, dim=-1)
        return torch.cat((first * cos - second * sin, first * sin + second * cos), dim=-1)

    return torch.cat((q_t.to(dtype), rotate(q_h, delta_h), rotate(q_w, delta_w)), dim=-1)


def build_boundary_rope_correction(q, k, boundary_info, inv_freq):
    """Differentiable sparse score corrections, not a dense S-by-S matrix.

    Reuse each object's caption K across its queries rather than materializing
    a separate copy for every boundary pair. GQA repeats only selected keys.
    """
    groups, max_caption_len = boundary_info
    scale = 1.0 / math.sqrt(q.shape[-1])
    corrections = []
    # Disable autocast so the small correction matmuls keep FP32 precision.
    with torch.autocast(device_type=q.device.type, enabled=False):
        for queries, keys, delta_h, delta_w in groups:
            normal_q = q.index_select(2, queries)
            boundary_q = rotate_query_spatial_offset(normal_q, delta_h, delta_w, inv_freq)
            # t is unchanged and contributes exactly zero to the correction.
            spatial_start = q.shape[-1] // 2
            delta_q = boundary_q[..., spatial_start:] - normal_q[..., spatial_start:].to(boundary_q.dtype)
            caption_k = k.index_select(2, keys)[..., spatial_start:].to(delta_q.dtype)
            caption_k = caption_k.repeat_interleave(q.shape[1] // k.shape[1], dim=1)
            correction = (delta_q @ caption_k.transpose(-1, -2)) * scale
            corrections.append(F.pad(correction, (0, max_caption_len - keys.numel())))
        correction = torch.cat(corrections, dim=2)
    return correction


def apply_sparse_boundary_rope_correction(
    base_output, base_lse, q, k, v, block_mask, boundary_info, correction, scale,
):
    """Update base attention using only the boundary/caption score changes.

    If a base attention probability is p and its score changes by delta, the
    unnormalized weight changes by p * expm1(delta). Accumulate those changes
    for the affected queries and renormalize. All operations remain autograd
    differentiable, including the base attention log-sum-exp.
    """
    groups, _ = boundary_info
    batch, heads, seq_len, _ = q.shape
    head_repeat = heads // k.shape[1]
    query_indices = []
    value_changes = []
    normalizer_changes = []
    pair_offset = 0
    batch_index = torch.arange(batch, device=q.device)[:, None, None, None]
    head_index = torch.arange(heads, device=q.device)[None, :, None, None]
    for queries, keys, _, _ in groups:
        num_queries, num_keys = queries.numel(), keys.numel()
        q_group = q.index_select(2, queries).float()
        k_group = k.index_select(2, keys).repeat_interleave(head_repeat, dim=1).float()
        v_group = v.index_select(2, keys).repeat_interleave(head_repeat, dim=1).float()
        correction_group = correction[:, :,
            pair_offset:pair_offset + num_queries, :num_keys
        ]
        logits = (q_group @ k_group.transpose(-1, -2)) * scale
        allowed = block_mask.mask_mod(
            batch_index, head_index,
            queries[None, None, :, None], keys[None, None, None, :],
        )
        lse_group = base_lse.index_select(2, queries).float().unsqueeze(-1)
        lse_group = torch.where(torch.isfinite(lse_group), lse_group, 0.0)
        log_probability = torch.where(allowed, logits - lse_group, 0.0)
        weights = torch.where(
            allowed, torch.exp(log_probability) * torch.expm1(correction_group), 0.0,
        )
        query_indices.append(queries)
        value_changes.append(weights @ v_group)
        normalizer_changes.append(weights.sum(-1, keepdim=True))
        pair_offset += num_queries
    all_queries = torch.cat(query_indices)
    numerator_delta = torch.zeros_like(base_output, dtype=torch.float32).index_add(
        2, all_queries, torch.cat(value_changes, dim=2),
    )
    denominator_delta = torch.zeros(
        (batch, heads, seq_len, 1), device=q.device, dtype=torch.float32,
    ).index_add(2, all_queries, torch.cat(normalizer_changes, dim=2))
    return ((base_output.float() + numerator_delta) / (1.0 + denominator_delta)).to(
        base_output.dtype
    )


def build_routing_boundary_rope_info(
    text_object_ids, image_ids, pos_h, pos_w,
    object_image_ids, float_bboxes, padlen,
):
    """Metadata in full packed-sequence order, including dummy/padding tokens.

    Use bbox grid coordinates directly (no half-cell offset). Only edges
    strictly inside a cell change that axis. Two opposite edges in one cell
    use their midpoint. No coverage factor is applied to attention.
    """
    text_object_ids = text_object_ids.reshape(-1)
    image_ids = image_ids.reshape(-1)
    pos_h, pos_w = pos_h.reshape(-1), pos_w.reshape(-1)
    if not (text_object_ids.numel() == image_ids.numel() == pos_h.numel() == pos_w.numel()):
        raise ValueError("boundary RoPE metadata must match the packed sequence")
    if float_bboxes.shape[0] == 0:
        return None
    text_object_ids = F.pad(text_object_ids, (0, padlen), value=-1)
    image_ids = F.pad(image_ids, (0, padlen), value=-1)
    pos_h = F.pad(pos_h, (0, padlen), value=-1)
    pos_w = F.pad(pos_w, (0, padlen), value=-1)
    num_objects = float_bboxes.shape[0]
    x, y = pos_w.float(), pos_h.float()
    groups = []
    max_caption_len = 0
    for obj in range(num_objects):
        keys = torch.nonzero(text_object_ids == obj, as_tuple=True)[0]
        if keys.numel() == 0:
            continue
        left, top, right, bottom = float_bboxes[obj].float().unbind()
        valid = (right > left) & (bottom > top)
        overlaps = (x < right) & (x + 1 > left) & (y < bottom) & (y + 1 > top)
        cross_l = (x < left) & (left < x + 1)
        cross_r = (x < right) & (right < x + 1)
        cross_t = (y < top) & (top < y + 1)
        cross_b = (y < bottom) & (bottom < y + 1)
        edge = valid & overlaps & (cross_l | cross_r | cross_t | cross_b)
        edge = edge & (image_ids > 0) & (image_ids == object_image_ids[obj])
        queries = torch.nonzero(edge, as_tuple=True)[0]
        if queries.numel() == 0:
            continue
        boundary_w = torch.where(cross_l, left, torch.where(cross_r, right, x))
        boundary_w = torch.where(cross_l & cross_r, (left + right) / 2, boundary_w)
        boundary_h = torch.where(cross_t, top, torch.where(cross_b, bottom, y))
        boundary_h = torch.where(cross_t & cross_b, (top + bottom) / 2, boundary_h)
        groups.append((queries, keys, (boundary_h - y)[queries], (boundary_w - x)[queries]))
        max_caption_len = max(max_caption_len, keys.numel())
    if not groups:
        return None
    return tuple(groups), max_caption_len
