"""Evaluate a checkpoint: accuracy, per-class precision/recall/F1 and confusion pairs.

Evaluates the in-scope classes (clean and with synthetic shadows) and, when --unknown is given,
the Unknown class as well. Use --split val while tuning; report --split test only once at the end.

usage: python training/evaluate.py <checkpoint.pth> --unknown unknown_split [--split test] [--tta]
"""
import argparse
import json
import random
import sys
from pathlib import Path

import torch
from sklearn.metrics import classification_report
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "training"))
from model import PlantDiseaseModel  # noqa: E402
from shadow import add_random_shadow  # noqa: E402

EVAL = [transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])]
UNKNOWN = "Unknown"


class SeededShadow:
    def __init__(self) -> None:
        self.rng = random.Random(0)

    def __call__(self, img):
        return add_random_shadow(img, self.rng)


@torch.inference_mode()
def predict_all(model, folder: Path, tf, device, tta: bool):
    ds = datasets.ImageFolder(folder, transform=transforms.Compose(tf))
    preds, ys = [], []
    for x, y in DataLoader(ds, batch_size=128, num_workers=8):
        x = x.to(device)
        logits = model(x).softmax(1)
        if tta:
            logits = (logits + model(torch.flip(x, dims=[3])).softmax(1)) / 2
        preds.append(logits.argmax(1).cpu())
        ys.append(y)
    return torch.cat(preds), torch.cat(ys)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("--known", type=Path, default=ROOT / "dataset_split")
    ap.add_argument("--unknown", type=Path)
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--tta", action="store_true", help="average with a horizontally flipped copy")
    ap.add_argument("--json", type=Path, help="write the metrics to this file")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    m = PlantDiseaseModel(args.checkpoint, device=device)
    n_out = m.model.classifier[1].out_features
    names = json.loads((ROOT / "class_names.json").read_text(encoding="utf-8-sig"))
    names = [n for n in names if n != UNKNOWN]
    has_unknown = n_out == len(names) + 1
    unk = len(names)
    out = {"checkpoint": args.checkpoint.name, "split": args.split, "tta": args.tta, "outputs": n_out}
    print(f"{args.checkpoint.name}: {n_out} outputs, split={args.split}, tta={args.tta}")

    p, y = predict_all(m.model, args.known / args.split, EVAL, device, args.tta)
    out["known_clean_acc"] = (p == y).float().mean().item()
    out["known_n"] = len(y)
    print(f"  in-scope clean : {out['known_clean_acc']:.2%}  ({(p != y).sum().item()} errors of {len(y)})")
    if has_unknown:
        out["known_rejected"] = (p == unk).float().mean().item()
        print(f"  in-scope wrongly answered Unknown: {out['known_rejected']:.2%}")
    ps, ys = predict_all(m.model, args.known / args.split, [SeededShadow()] + EVAL, device, args.tta)
    out["known_shadow_acc"] = (ps == ys).float().mean().item()
    print(f"  in-scope shadow: {out['known_shadow_acc']:.2%}")

    all_p, all_y = p, y
    if args.unknown and has_unknown:
        pu, _ = predict_all(m.model, args.unknown / args.split, EVAL, device, args.tta)
        out["unknown_rejected"] = (pu == unk).float().mean().item()
        out["unknown_n"] = len(pu)
        print(f"  unknown images answered Unknown: {out['unknown_rejected']:.2%} of {len(pu)}")
        all_p = torch.cat([p, pu])
        all_y = torch.cat([y, torch.full((len(pu),), unk)])
        out["overall_acc"] = (all_p == all_y).float().mean().item()
        print(f"  overall (16 classes): {out['overall_acc']:.2%}")

    labels = names + ([UNKNOWN] if has_unknown else [])
    rep = classification_report(all_y, all_p, labels=list(range(len(labels))), target_names=labels,
                                digits=4, zero_division=0, output_dict=True)
    out["macro_f1"] = rep["macro avg"]["f1-score"]
    out["per_class"] = {k: v for k, v in rep.items() if k in labels}
    print(f"  macro F1: {out['macro_f1']:.4f}")
    print(classification_report(all_y, all_p, labels=list(range(len(labels))), target_names=labels,
                                digits=4, zero_division=0))
    pairs = {}
    for t, q in zip(all_y.tolist(), all_p.tolist()):
        if t != q:
            key = f"{labels[t]} -> {labels[q] if q < len(labels) else q}"
            pairs[key] = pairs.get(key, 0) + 1
    out["confusions"] = dict(sorted(pairs.items(), key=lambda kv: -kv[1]))
    print("  confusions (true -> predicted):")
    for k, v in out["confusions"].items():
        print(f"    {v:3d}  {k}")
    if args.json:
        args.json.write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
