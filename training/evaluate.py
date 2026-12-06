"""Evaluate a checkpoint on the test splits: clean, with synthetic shadows, and Unknown rejection.

usage: python training/evaluate.py <checkpoint.pth> [--unknown /path/to/unknown_split]
"""
import argparse
import random
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "training"))
from model import PlantDiseaseModel  # noqa: E402
from shadow import add_random_shadow  # noqa: E402

EVAL = [transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])]


class SeededShadow:
    def __init__(self) -> None:
        self.rng = random.Random(0)

    def __call__(self, img):
        return add_random_shadow(img, self.rng)


@torch.inference_mode()
def predict_all(model, folder: Path, tf, device):
    ds = datasets.ImageFolder(folder, transform=transforms.Compose(tf))
    preds, ys = [], []
    for x, y in DataLoader(ds, batch_size=128, num_workers=8):
        preds.append(model(x.to(device)).argmax(1).cpu())
        ys.append(y)
    return torch.cat(preds), torch.cat(ys)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("--known", type=Path, default=ROOT / "dataset_split")
    ap.add_argument("--unknown", type=Path)
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    m = PlantDiseaseModel(args.checkpoint, labels_path=ROOT / "class_names.json", device=device)
    n_out = len(m.class_names)
    has_unknown = n_out == 16
    print(f"checkpoint {args.checkpoint.name}: {n_out} outputs")

    for name, tf in [("clean", EVAL), ("shadow", [SeededShadow()] + EVAL)]:
        p, y = predict_all(m.model, args.known / "test", tf, device)
        acc = (p == y).float().mean().item()
        line = f"  known test ({name:6s}) accuracy {acc:.2%}"
        if has_unknown:
            line += f"   wrongly rejected as Unknown {(p == 15).float().mean().item():.2%}"
        print(line)

    if args.unknown:
        p, _ = predict_all(m.model, args.unknown / "test", EVAL, device)
        if has_unknown:
            print(f"  unknown test: correctly rejected {(p == 15).float().mean().item():.2%} of {len(p)}")
        else:
            # old model has no Unknown output: count how often it would pass the 70% warning
            print("  (15-class model cannot output Unknown)")


if __name__ == "__main__":
    main()
