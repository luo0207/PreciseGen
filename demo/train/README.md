# PreciseGen training examples

This subset contains 10 text-to-image records and 10 editing pairs. Each JSONL row retains the upstream sample ID, original conversation and image dimensions. Paths are relative to `images/`. The editing list is ordered as source, then target. The training loader reads `metadata.json` and samples the two tasks with equal weights.

The annotations come from [PreciseGen360K](https://huggingface.co/datasets/yawenluo/PreciseGen360K/tree/3655343d98e2032e878297d68e84b82f39ba3398). The training images were recovered using the image mappings and recovery tool from that revision.

| Task | Upstream images | Preprocessing |
| --- | --- | --- |
| Text to image | [ma-xu/fine-t2i](https://huggingface.co/datasets/ma-xu/fine-t2i/tree/28fdd5663ee202b5cafc01d6ed08a03f14957854) | Apply EXIF orientation, resize and center crop to the annotated canvas |
| Editing | [inclusionAI/ConceptEdit-12M](https://huggingface.co/datasets/inclusionAI/ConceptEdit-12M/tree/1484b91237f643aac249fdb748dede3b8aa62393) | Resize both images to the recorded dimensions |

Images are re-encoded as JPEG. Consult the respective dataset terms for image use. The code license does not grant rights to third-party images.
