import torch
import torch.nn.functional as F
from .boundary_rope import (
    apply_sparse_boundary_rope_correction as apply_boundary_correction,
    build_boundary_rope_correction as build_boundary_correction,
    build_routing_boundary_rope_info as build_boundary_info,
)


def make_metadata(text_ids, boxes, original_size, token_h, token_w):
    image_len = token_h * token_w
    text_len = text_ids.numel()
    total = text_len + image_len
    device = text_ids.device
    object_ids = F.pad(text_ids, (0, image_len), value=-1)
    image_ids = torch.full((total,), -1, device=device, dtype=torch.long)
    image_ids[:image_len] = 1
    y = torch.full_like(image_ids, -1)
    x = torch.full_like(image_ids, -1)
    indices = torch.arange(image_len, device=device)
    y[:image_len] = indices // token_w
    x[:image_len] = indices % token_w
    scaled = boxes.float() * boxes.new_tensor([token_w / original_size[0], token_h / original_size[1]] * 2)
    info = build_boundary_info(
        object_ids,
        image_ids,
        y,
        x,
        torch.ones(len(boxes), device=device, dtype=torch.long),
        scaled,
        0,
    )
    return info


def install_adapter(model):
    from sensenova_u1.models.neo_unify import modeling_neo_chat as chat
    from sensenova_u1.models.neo_unify import modeling_qwen3 as qwen

    original_builder = chat.build_t2i_routing_block_mask
    original_attention = qwen._compiled_flex_attention
    state = {}
    inv_freq = model.language_model.model.layers[0].self_attn.rotary_emb_hw.inv_freq

    def builder(text_ids, boxes, **kwargs):
        mask = original_builder(text_ids, boxes, **kwargs)
        info = make_metadata(
            text_ids, boxes, kwargs["original_size"], kwargs["token_h"], kwargs["token_w"]
        )
        state.update(mask=mask, boundary_info=info)
        return mask

    def attention(q, k, v, **kwargs):
        if kwargs.get("block_mask") is not state.get("mask"):
            return original_attention(q, k, v, **kwargs)
        output, lse = original_attention(q, k, v, **kwargs, return_lse=True)
        scale = kwargs["scale"]
        if state["boundary_info"] is not None:
            assert abs(scale - q.shape[-1] ** -0.5) < 1e-8
            correction = build_boundary_correction(q, k, state["boundary_info"], inv_freq)
            return apply_boundary_correction(
                output,
                lse,
                q,
                k,
                v,
                state["mask"],
                state["boundary_info"],
                correction,
                scale,
            )
        return output

    chat.build_t2i_routing_block_mask = builder
    qwen._compiled_flex_attention = attention
