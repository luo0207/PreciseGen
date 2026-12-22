"""Check shared routing metadata with python -m unittest discover -s tests."""
import json
import unittest
from pathlib import Path

from pipeline.prompts import prepare_it2i

DEMO = Path(__file__).resolve().parents[1] / "demo"


class EditingRoutingTest(unittest.TestCase):
    def check_plan(self, changes):
        plan = prepare_it2i("Edit the image.", changes)
        n = len(changes)
        self.assertEqual(plan["object_image_ids"], [0] * n + [1] * n)
        self.assertEqual(plan["bboxes"], [
            change[key] for key in ("before_bbox", "after_bbox") for change in changes
        ])
        self.assertEqual(plan["layers"], [c.get("layer", 0) for c in changes] * 2)

    def test_training_and_inference_examples(self):
        for path in (DEMO / "train/it2i.jsonl", DEMO / "it2i.jsonl"):
            for i, line in enumerate(path.read_text().splitlines()):
                with self.subTest(path=path, row=i):
                    row = json.loads(line)
                    if "changes" in row:
                        changes = row["changes"]
                    else:
                        prompt = next(c["value"] for c in row["conversations"] if c["from"] == "human")
                        changes = json.loads(prompt.split("The changes between the original and target images are:\n", 1)[1])
                    self.check_plan(changes)

    def test_layer_order_and_default(self):
        changes = [{"index": i, "semantic_label": "box", "change_type": "move",
                    "before_caption": "left", "after_caption": "right",
                    "before_bbox": [0, 0, 4, 4], "after_bbox": [4, 0, 8, 4]}
                   for i in range(2)]
        changes[1]["layer"] = 3
        self.check_plan(changes)
