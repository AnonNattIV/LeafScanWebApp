"""Build the 'Unknown' class (train/val/test) from out-of-scope images.

Sources (download them first, see training/README.md):
  * PlantVillage parquet (HF: DScomp380/plant_village, CC0): other crops + Background_without_leaves.
    Tomato/Potato/Pepper classes are skipped because they are in scope.
  * DTD textures (robots.ox.ac.uk/~vgg/data/dtd): non-leaf surfaces. 'veined' is skipped.

usage: python build_unknown.py <raw_dir> <out_dir>
"""
import io
import json
import random
import sys
from pathlib import Path

import pyarrow.parquet as pq
from PIL import Image

PER_PV_CLASS = 120
DTD_TOTAL = 1500
SPLIT = (0.7, 0.15, 0.15)
IN_SCOPE = ("Tomato", "Potato", "Pepper")


def main(raw: Path, out: Path) -> None:
    rng = random.Random(42)
    items: list[tuple[str, bytes | Path]] = []

    files = sorted(raw.glob("train-*.parquet"))
    meta = json.loads(pq.read_metadata(files[0]).metadata[b"huggingface"])
    label_names = meta["info"]["features"]["label"]["names"]
    by_label: dict[int, list[bytes]] = {}
    for f in files:
        t = pq.read_table(f)
        for img, lab in zip(t.column("image").to_pylist(), t.column("label").to_pylist()):
            by_label.setdefault(lab, []).append(img["bytes"])
    for lab, imgs in sorted(by_label.items()):
        name = label_names[lab]
        if name.startswith(IN_SCOPE):
            continue
        take = imgs if name == "Background_without_leaves" else rng.sample(imgs, min(PER_PV_CLASS, len(imgs)))
        items += [(f"pv{lab}", b) for b in take]
        print(f"{name:45s} {len(take)}")

    dtd = sorted(p for p in (raw / "dtd" / "images").rglob("*.jpg") if p.parent.name != "veined")
    dtd = rng.sample(dtd, min(DTD_TOTAL, len(dtd)))
    items += [("dtd", p) for p in dtd]
    print(f"{'DTD textures':45s} {len(dtd)}")

    rng.shuffle(items)
    n = len(items)
    cuts = (int(n * SPLIT[0]), int(n * (SPLIT[0] + SPLIT[1])))
    for i, (src, data) in enumerate(items):
        split = "train" if i < cuts[0] else "val" if i < cuts[1] else "test"
        dst = out / split / "Unknown"
        dst.mkdir(parents=True, exist_ok=True)
        im = Image.open(io.BytesIO(data) if isinstance(data, bytes) else data).convert("RGB")
        im.thumbnail((512, 512))
        im.save(dst / f"{src}_{i:05d}.jpg", quality=90)
    print("total", n)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
