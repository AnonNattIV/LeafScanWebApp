"""Fine-tune the bundled EfficientNet-B0 with an extra 'Unknown' class and shadow augmentation.

The 15 disease/healthy classes keep their indices (0-14); 'Unknown' is appended as index 15,
so the head is initialised from the existing checkpoint plus one new row.

usage:
  python training/train.py --known dataset_split --unknown /path/to/unknown_split \
      --init efficientnet_b0_plant_disease.pth --out efficientnet_b0_plant_disease.pth
"""
import argparse
import json
import random
import sys
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import ConcatDataset, DataLoader
from torchvision import datasets, transforms
from torchvision.models import efficientnet_b0

sys.path.insert(0, str(Path(__file__).resolve().parent))
from shadow import add_random_shadow  # noqa: E402

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
UNKNOWN = "Unknown"


class RandomShadow:
    def __init__(self, p: float = 0.5) -> None:
        self.p = p

    def __call__(self, img):
        return add_random_shadow(img) if random.random() < self.p else img


def train_transform(scale_min: float) -> transforms.Compose:
    return transforms.Compose([
        RandomShadow(0.5),
        transforms.RandomResizedCrop(224, scale=(scale_min, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(30),
        transforms.ColorJitter(brightness=0.35, contrast=0.3, saturation=0.25, hue=0.02),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])


EVAL_TF = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])


def split_dataset(known: Path, unknown: Path, split: str, tf, num_known: int):
    k = datasets.ImageFolder(known / split, transform=tf)
    assert len(k.classes) == num_known, k.classes
    u = datasets.ImageFolder(unknown / split, transform=tf, target_transform=lambda _: num_known)
    assert u.classes == [UNKNOWN], u.classes
    return ConcatDataset([k, u])


def build_model(init: Path, num_known: int) -> nn.Module:
    state = torch.load(init, map_location="cpu", weights_only=True)
    old_w, old_b = state["classifier.1.weight"], state["classifier.1.bias"]
    assert old_w.shape[0] == num_known, old_w.shape
    model = efficientnet_b0(weights=None)
    model.classifier[1] = nn.Linear(old_w.shape[1], num_known)
    model.load_state_dict(state)
    new_head = nn.Linear(old_w.shape[1], num_known + 1)
    with torch.no_grad():
        new_head.weight[:num_known] = old_w
        new_head.bias[:num_known] = old_b
        new_head.weight[num_known].normal_(0, 0.01)
        new_head.bias[num_known] = 0.0
    model.classifier[1] = new_head
    return model


@torch.inference_mode()
def evaluate(model, loader, device, num_known):
    model.eval()
    correct = total = 0
    for x, y in loader:
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            pred = model(x.to(device, non_blocking=True)).argmax(1).cpu()
        correct += (pred == y).sum().item()
        total += len(y)
    return correct / total


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--known", type=Path, default=Path("dataset_split"))
    ap.add_argument("--unknown", type=Path, required=True)
    ap.add_argument("--labels", type=Path, default=Path("class_names.json"))
    ap.add_argument("--init", type=Path, default=Path("efficientnet_b0_plant_disease.pth"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--scale-min", type=float, default=0.7, help="smallest random crop, as a fraction of the image")
    ap.add_argument("--smoothing", type=float, default=0.05, help="label smoothing")
    ap.add_argument("--ema", type=float, default=0.999, help="weight-averaging decay; 0 disables it")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    labels = json.loads(args.labels.read_text(encoding="utf-8-sig"))
    labels = [l for l in labels if l != UNKNOWN]
    num_known = len(labels)

    train_ds = split_dataset(args.known, args.unknown, "train", train_transform(args.scale_min), num_known)
    val_ds = split_dataset(args.known, args.unknown, "val", EVAL_TF, num_known)
    kw = dict(num_workers=args.workers, pin_memory=True, persistent_workers=True)
    train_dl = DataLoader(train_ds, batch_size=args.batch, shuffle=True, drop_last=True, **kw)
    val_dl = DataLoader(val_ds, batch_size=128, **kw)

    model = build_model(args.init, num_known).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.epochs * len(train_dl),
                                                pct_start=0.15)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=args.smoothing)
    # Exponential moving average of the weights: the averaged model is what gets evaluated and saved.
    ema = None
    if args.ema > 0:
        ema = torch.optim.swa_utils.AveragedModel(
            model, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(args.ema), use_buffers=True)

    best = -1.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        running = n = 0
        for x, y in train_dl:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                loss = loss_fn(model(x), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            if ema is not None:
                ema.update_parameters(model)
            running += loss.item() * len(y)
            n += len(y)
        eval_model = ema.module if ema is not None else model
        acc = evaluate(eval_model, val_dl, device, num_known)
        print(f"epoch {epoch}/{args.epochs}  train_loss {running / n:.4f}  val_acc {acc:.4%}", flush=True)
        if acc >= best:  # on ties keep the later (better averaged) epoch
            best = acc
            torch.save(eval_model.state_dict(), args.out)
    print(f"best val_acc {best:.4%} -> {args.out}")
    print("class order:", json.dumps(labels + [UNKNOWN]))


if __name__ == "__main__":
    main()
