import types

import torch
import torch.nn.functional as F
from torch.nn.attention.flex_attention import create_block_mask
from .boundary_rope import (
    apply_sparse_boundary_rope_correction as apply_boundary_correction,
    build_boundary_rope_correction as build_boundary_correction,
    build_routing_boundary_rope_info as build_boundary_info,
)


def region_gate(object_ids, object_images, grid_boxes, image_ids, y, x, q, k):
    obj = object_ids[k]
    safe = obj.clamp(min=0)
    box = grid_boxes[safe]
    same = image_ids[q] == object_images[safe]
    inside = (x[q] >= box[..., 0]) & (x[q] < box[..., 2]) & (y[q] >= box[..., 1]) & (y[q] < box[..., 3])
    return (image_ids[q] < 1) | (obj < 0) | (same & inside)


def make_prefix_mask(ids, indexes, source_tokens, object_images, boxes, *, compile_mask=True):
    n = ids.numel()
    image_ids = torch.where(source_tokens, 1, -1)
    y, x = indexes[1], indexes[2]
    t = indexes[0]

    def mask(b, h, q, k):
        # The training causal predicate uses temporal positions; visual tokens
        # from the same image share a temporal position and see one another.
        return (t[q] >= t[k]) & region_gate(ids, object_images, boxes, image_ids, y, x, q, k)

    block = create_block_mask(
        mask, B=None, H=None, Q_LEN=n, KV_LEN=n, BLOCK_SIZE=128, device=str(ids.device), _compile=compile_mask
    )
    return block


def make_target_mask(prefix_ids, object_images, boxes, token_h, token_w, *, compile_mask=True):
    prefix_len = prefix_ids.numel()
    image_len = token_h * token_w
    rounded = torch.stack((boxes[:, 0].floor(), boxes[:, 1].floor(), boxes[:, 2].ceil(), boxes[:, 3].ceil()), -1).long()

    # Generation queries are local [0, image_len); keys are cached prefix then
    # current image. Before-caption keys are blocked for target-image queries.
    def mask(b, h, q, k):
        safe_k = k.clamp(max=prefix_len - 1)
        obj = prefix_ids[safe_k]
        safe_obj = obj.clamp(min=0)
        box = rounded[safe_obj]
        qy, qx = q // token_w, q % token_w
        inside = (qx >= box[..., 0]) & (qx < box[..., 2]) & (qy >= box[..., 1]) & (qy < box[..., 3])
        return (k >= prefix_len) | (obj < 0) | ((object_images[safe_obj] == 2) & inside)

    block = create_block_mask(
        mask,
        B=None,
        H=None,
        Q_LEN=image_len,
        KV_LEN=prefix_len + image_len,
        BLOCK_SIZE=128,
        device=str(prefix_ids.device),
        _compile=compile_mask,
    )
    # Boundary correction metadata uses local query indices and absolute key
    # indices; the training function's independent arrays support that layout.
    all_ids = F.pad(prefix_ids, (0, image_len), value=-1)
    image_ids = torch.full_like(all_ids, -1)
    image_ids[:image_len] = 2
    y = torch.full_like(all_ids, -1)
    x = torch.full_like(all_ids, -1)
    positions = torch.arange(image_len, device=prefix_ids.device)
    y[:image_len] = positions // token_w
    x[:image_len] = positions % token_w
    info = build_boundary_info(all_ids, image_ids, y, x, object_images, boxes, 0)
    return block, info


class EditingRouting:
    def __init__(self, model):
        from sensenova_u1.models.neo_unify import modeling_qwen3 as qwen

        self.original_inputs = model._build_it2i_inputs
        self.original_predict = model._t2i_predict_v
        self.original_eager = qwen.eager_attention_forward
        self.original_flex = qwen._compiled_flex_attention
        self.mask_info = {}
        self.inv_freq = model.language_model.model.layers[0].self_attn.rotary_emb_hw.inv_freq
        self.plan = None
        self.target_mask = None
        model._build_it2i_inputs = types.MethodType(self.build_inputs, model)
        model._t2i_predict_v = types.MethodType(self.predict, model)
        qwen.eager_attention_forward = self.eager
        qwen._compiled_flex_attention = self.flex

    def configure(self, plan, source_size, target_size):
        self.plan = plan
        self.prompt = "".join(s["text"] for s in plan["segments"])
        self.source_size = source_size
        self.target_size = target_size
        self.target_mask = None
        self.mask_info.clear()
        return self.prompt

    def build_inputs(self, model, tokenizer, query, pixel_values=None, grid_hw=None):
        # Only the full text+image condition contains the plan. Image-only CFG
        # retains the public prefix implementation and source image input.
        if "The source image regions before editing are:" not in query:
            return self.original_inputs(tokenizer, query, pixel_values, grid_hw)
        assert grid_hw.shape[0] == 1
        token_count = int(grid_hw[0, 0] * grid_hw[0, 1] * model.downsample_ratio**2)
        visual_text = "<img>" + "<IMG_CONTEXT>" * token_count + "</img>"
        segments = [dict(s, text=s["text"].replace("<image>", visual_text)) for s in self.plan["segments"]]
        expanded = "".join(s["text"] for s in segments)
        input_ids, _, _, object_ids = model._build_t2i_routing_text_inputs(tokenizer, query, expanded, segments)
        indexes = model.get_thw_indexes(input_ids[0], grid_hw)
        embeds = model.language_model.get_input_embeddings()(input_ids)
        selected = input_ids[0] == model.img_context_token_id
        assert int(selected.sum()) == token_count
        features = model.extract_feature(pixel_values, grid_hw=grid_hw)
        embeds[0, selected] = features.reshape(-1, embeds.shape[-1]).to(embeds.dtype)
        object_images = torch.tensor(self.plan["object_image_ids"], device=model.device, dtype=torch.long) + 1
        boxes = torch.tensor(self.plan["bboxes"], device=model.device, dtype=torch.float32)
        merge = int(1 / model.downsample_ratio)
        source_h, source_w = map(int, (grid_hw[0] // merge).tolist())
        target_h = self.target_size[1] // (model.patch_size * merge)
        target_w = self.target_size[0] // (model.patch_size * merge)
        dimensions = torch.tensor(
            [self.source_size if i == 1 else self.target_size for i in object_images.tolist()], device=model.device
        )
        grid_dimensions = torch.tensor(
            [[source_w, source_h] if i == 1 else [target_w, target_h] for i in object_images.tolist()],
            device=model.device,
        )
        float_boxes = boxes * (grid_dimensions / dimensions).repeat(1, 2)
        rounded = torch.stack(
            (float_boxes[:, 0].floor(), float_boxes[:, 1].floor(), float_boxes[:, 2].ceil(), float_boxes[:, 3].ceil()),
            -1,
        ).long()
        prefix_mask = make_prefix_mask(object_ids, indexes, selected, object_images, rounded)
        # Boundary coordinates remain fractional; the mask uses floor/ceil.
        prefix_images = torch.where(selected, 1, -1)
        prefix_info = build_boundary_info(
            object_ids, prefix_images, indexes[1], indexes[2], object_images, float_boxes, 0
        )
        self.mask_info[id(prefix_mask)] = prefix_info
        self.target_mask, target_info = make_target_mask(object_ids, object_images, float_boxes, target_h, target_w)
        self.mask_info[id(self.target_mask)] = target_info
        self.prefix_tokens = object_ids.numel()
        return embeds, indexes, {"full_attention": prefix_mask}

    def eager(self, module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
        if id(attention_mask) not in self.mask_info:
            return self.original_eager(module, query, key, value, attention_mask, scaling, dropout, **kwargs)
        output = self.corrected(query, key, value, attention_mask, scaling)
        return output.transpose(1, 2).contiguous(), None

    def flex(self, q, k, v, **kwargs):
        mask = kwargs.get("block_mask")
        if id(mask) not in self.mask_info:
            return self.original_flex(q, k, v, **kwargs)
        return self.corrected(q, k, v, mask, kwargs["scale"])

    def corrected(self, q, k, v, mask, scale):
        info = self.mask_info[id(mask)]
        output, lse = self.original_flex(
            q.contiguous(), k, v, block_mask=mask, scale=scale, enable_gqa=q.shape[1] != k.shape[1], return_lse=True
        )
        if info is None:
            return output
        correction = build_boundary_correction(q, k, info, self.inv_freq)
        return apply_boundary_correction(output, lse, q, k, v, mask, info, correction, scale)

    def predict(self, model, input_embeds, indexes_image, attn_mask, past_key_values, t, z, **kwargs):
        # Calls occur full-condition first, then image-only CFG. Match cache
        # length to the full condition; no guidance branch receives region text.
        assert self.target_mask is not None
        if past_key_values.get_seq_length() == self.prefix_tokens:
            attn_mask = {"full_attention": self.target_mask}
            kwargs["routing_scale_mode"] = "infer-default"
        return self.original_predict(input_embeds, indexes_image, attn_mask, past_key_values, t, z, **kwargs)
