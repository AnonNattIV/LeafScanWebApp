# Training

The model is EfficientNet-B0 with 16 outputs: the 15 tomato/potato/pepper classes in
`class_names.json` plus **Unknown** (index 15) for photos that are not a supported leaf.

## Data
The images are not stored in git. Download them from the GitHub release:

```bash
python training/get_data.py     # creates dataset_split/ and unknown_split/
```

- `dataset_split/` – PlantVillage tomato/potato/pepper subset, train/val/test.
- `unknown_split/` – 5,403 out-of-scope images built by `build_unknown.py`:
  other PlantVillage crops (apple, grape, corn, …, 120 per class), PlantVillage
  `Background_without_leaves`, and 1,500 DTD texture photos. To rebuild it from the
  sources, download `DScomp380/plant_village` (Hugging Face, CC0) and
  [DTD](https://www.robots.ox.ac.uk/~vgg/data/dtd/) and run
  `python training/build_unknown.py <raw_dir> unknown_split`.

## Train
Needs a CUDA GPU (about 5 min on an RTX 3090, ~8 GB VRAM).

```bash
pip install -r requirements.txt pyarrow
python training/train.py --unknown unknown_split \
    --init efficientnet_b0_plant_disease.pth --out efficientnet_b0_plant_disease.pth
python training/evaluate.py efficientnet_b0_plant_disease.pth --unknown unknown_split
```

`train.py` fine-tunes from an existing 15- or 16-class checkpoint (the original was trained with
`plant_disease_training.ipynb`). Augmentation includes random crops, flips, rotation, colour jitter
and synthetic cast shadows (`shadow.py`) so leaves photographed in partial shade are still recognised.

## Results (test split)

| Model | Clean | With synthetic shadow | Unknown images rejected | Real leaves wrongly rejected |
|---|---|---|---|---|
| Original 15-class | 99.76% | 98.62% | – (cannot say "unknown") | – |
| 16-class + shadows | 99.44% | 99.32% | 99.88% | 0.24% |

### Why not grayscale?
Converting photos to grayscale was tested as a way to reduce lighting/shadow effects. With the
original model, grayscale input drops accuracy from 99.76% to 44.60%: colour (yellowing,
brown/black lesions, mosaic patterns) is one of the strongest disease cues. Shadow robustness is
handled with training-time shadow augmentation instead.

### Known limits
Both test sets come from lab-style photos (PlantVillage, DTD). Field photos with busy
backgrounds, or non-leaf objects very unlike the Unknown set, may still be misclassified; the app
shows a low-confidence warning below 70%.
