"""Offline preparation only. Produce the validation pack from unmodified COCO sources."""

import json
import zipfile
from collections import defaultdict
from pathlib import Path


def build(root, ann_zip, chair, retrieval, refs):
    import numpy as np
    from PIL import Image
    from pycocotools import mask

    gt = defaultdict(list)
    for ann in json.loads(refs.read_bytes())["annotations"]:
        gt[ann["image_id"]].append(ann["caption"])
    assert len(gt) == 5000
    caps = json.loads(retrieval.read_bytes())
    objects = defaultdict(lambda: defaultdict(list))
    with zipfile.ZipFile(ann_zip) as z:
        for split in ("val", "train"):
            data = json.load(z.open(f"annotations/instances_{split}2017.json"))
            names = {r["id"]: r["name"] for r in data["categories"]}
            dims = {r["id"]: (r["width"], r["height"]) for r in data["images"]}
            for a in data["annotations"]:
                k = a["image_id"]
                if k not in gt:
                    continue
                w, h = dims[k]
                label = names[a["category_id"]]
                seg = a["segmentation"]
                if isinstance(seg, list):
                    rle = mask.merge(mask.frPyObjects(seg, h, w))
                elif isinstance(seg["counts"], list):
                    rle = mask.frPyObjects(seg, h, w)
                else:
                    rle = seg
                im = Image.fromarray(mask.decode(rle))
                W, H = 224 * w // min(w, h), 224 * h // min(w, h)
                x, y = round((W - 224) / 2), round((H - 224) / 2)
                roi = im.resize((W, H), Image.Resampling.NEAREST).crop(
                    (x, y, x + 224, y + 224)
                )
                grid = (
                    np.asarray(roi).reshape(7, 32, 7, 32).sum((1, 3)).ravel().tolist()
                )
                objects[k][label].append((a["area"] / (w * h), grid))
            del data
    rows = []
    for k in sorted(gt):
        areas, tiles = {}, {}
        for label, items in objects[k].items():
            areas[label] = max(a for a, _ in items)
            tiles[label] = [min(sum(v), 1024) for v in zip(*(t for _, t in items))]
        rows.append(
            {
                "id": k,
                "gt": gt[k],
                "retrieval": caps[str(k)][:4],
                "areas": areas,
                "tiles": tiles,
            }
        )
    aliases = {}
    for line in chair.read_text().splitlines():
        terms = [t.strip() for t in line.split(",")]
        if terms[0] in names.values():
            aliases.update({t: terms[0] for t in terms if t})
    for name in names.values():
        aliases[name] = name
    # Inflection coverage for COCO nouns. No new categories or concept labels.
    for w, c in list(aliases.items()):
        suffix = "es" if w.endswith(("sh", "ch", "s", "x", "z")) else "s"
        aliases.setdefault(w + suffix, c)
        if w.endswith("y"):
            aliases.setdefault(w[:-1] + "ies", c)
        if w.endswith("fe"):
            aliases.setdefault(w[:-2] + "ves", c)
    (root / "val.json").write_text(
        json.dumps({"rows": rows, "aliases": aliases}), encoding="utf-8"
    )


def prepare_crops(root, sources):
    """Convert a local COCO image directory to the same pixels as the masked validation set."""
    from PIL import Image

    items = json.loads((root / "val.json").read_bytes())["rows"]
    dst = root / "crops"
    dst.mkdir(exist_ok=True)
    for item in items:
        name = f"{item['id']:012d}.jpg"
        src = next(p / name for p in sources if (p / name).is_file())
        with Image.open(src) as raw:
            w, h = raw.size
            W, H = 224 * w // min(w, h), 224 * h // min(w, h)
            x, y = round((W - 224) / 2), round((H - 224) / 2)
            roi = (
                raw.convert("RGB")
                .resize((W, H), Image.Resampling.BICUBIC)
                .crop((x, y, x + 224, y + 224))
            )
            (dst / f"{item['id']}.rgb").write_bytes(roi.tobytes())


def pack_crops(root):
    import numpy as np

    items = json.loads((root / "val.json").read_bytes())["rows"]
    dst = np.lib.format.open_memmap(
        root / "rgb.npy", mode="w+", dtype="uint8", shape=(len(items), 224, 224, 3)
    )
    for i, item in enumerate(items):
        dst[i] = np.fromfile(
            root / "crops" / f"{item['id']}.rgb", dtype="uint8"
        ).reshape(224, 224, 3)
    dst.flush()


if __name__ == "__main__":
    import sys

    directory, instances, synonyms, retrieved, *sources = map(Path, sys.argv[1:])
    directory.mkdir(parents=True, exist_ok=True)
    build(
        directory,
        instances,
        synonyms,
        retrieved,
        Path("coco-caption/annotations/captions_valKarpathy.json"),
    )
    if sources:
        prepare_crops(directory, sources)
    pack_crops(directory)
