import json
from typing import Any


def prepare_t2i(prompt: str, objects: list, width: int, height: int):
    if not isinstance(objects, list) or not objects:
        raise ValueError("routing prompt must contain a non-empty object list")
    segments: list[dict[str, Any]] = [{"text": prompt.rstrip(), "object_id": -1}]
    bboxes: list[list[float]] = []
    for object_id, obj in enumerate(objects):
        if not isinstance(obj, dict) or "bbox" not in obj:
            raise ValueError(f"object {object_id} is missing bbox")
        bbox = obj["bbox"]
        if not isinstance(bbox, list) or len(bbox) != 4:
            raise ValueError(f"object {object_id} has invalid bbox: {bbox!r}")
        bboxes.append([float(value) for value in bbox])
        segments.append(
            {
                "text": json.dumps(obj, ensure_ascii=False),
                "object_id": object_id,
            }
        )
    transformed = "".join(segment["text"] for segment in segments)
    return transformed, {
        "segments": segments,
        "bboxes": bboxes,
        "original_size": [int(width), int(height)],
    }


def prepare_it2i(instruction, changes):
    if not changes:
        raise ValueError("Provide at least one change for image editing")
    before_blocks = []
    after_blocks = []
    before_bboxes = []
    after_bboxes = []
    layers = []

    for change_index, change in enumerate(changes):
        if not isinstance(change, dict):
            raise ValueError(
                f"routing IT2I change {change_index} must be an object"
            )

        layer = change.get("layer", 0)
        layers.append(layer)
        before_bbox = change["before_bbox"]
        after_bbox = change["after_bbox"]
        before_blocks.append(
            {
                "index": change["index"],
                "semantic_label": change["semantic_label"],
                "change_type": change["change_type"],
                "before_caption": change["before_caption"],
                "before_bbox": before_bbox,
                "layer": layer,
            }
        )
        after_blocks.append(
            {
                "index": change["index"],
                "semantic_label": change["semantic_label"],
                "change_type": change["change_type"],
                "after_caption": change["after_caption"],
                "after_bbox": after_bbox,
                "layer": layer,
            }
        )
        before_bboxes.append(before_bbox)
        after_bboxes.append(after_bbox)

    num_changes = len(changes)
    segments = [
        {
            "text": (
                instruction
                + "\n\nThe source image regions before editing are:\n["
            ),
            "object_id": -1,
        }
    ]
    for object_id, before_block in enumerate(before_blocks):
        prefix = "," if object_id > 0 else ""
        segments.append(
            {
                "text": prefix
                + json.dumps(
                    before_block,
                    ensure_ascii=False,
                    separators=(",", ":"),
                ),
                "object_id": object_id,
            }
        )

    segments.append(
        {
            "text": (
                "]\n<image>\n\n"
                "The target image regions after editing are:\n["
            ),
            "object_id": -1,
        }
    )
    for change_index, after_block in enumerate(after_blocks):
        prefix = "," if change_index > 0 else ""
        segments.append(
            {
                "text": prefix
                + json.dumps(
                    after_block,
                    ensure_ascii=False,
                    separators=(",", ":"),
                ),
                "object_id": num_changes + change_index,
            }
        )
    segments.append({"text": "]", "object_id": -1})

    return {
        "segments": segments,
        "bboxes": before_bboxes + after_bboxes,
        "layers": layers + layers,
        "object_image_ids": [0] * num_changes + [1] * num_changes,
    }
