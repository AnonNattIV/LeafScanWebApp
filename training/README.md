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
Needs a CUDA GPU (about 12 min on an RTX 3090, ~6 GB VRAM).

```bash
pip install -r requirements.txt pyarrow scikit-learn
# start from the original 15-class checkpoint (a release asset)
curl -LO https://github.com/AnonNattIV/LeafScanWebApp/releases/download/dataset-v1/efficientnet_b0_plant_disease_15class_original.pth
python training/train.py --unknown unknown_split --init efficientnet_b0_plant_disease_15class_original.pth \
    --out efficientnet_b0_plant_disease.pth --scale-min 0.8 --smoothing 0.0
python training/evaluate.py efficientnet_b0_plant_disease.pth --unknown unknown_split --split val --tta
```

`train.py` fine-tunes an existing 15- or 16-class checkpoint (the original was trained with
`plant_disease_training.ipynb`) for 20 epochs with AdamW, a one-cycle learning-rate schedule and an
exponential moving average of the weights. Augmentation: random crops, flips, rotation, colour jitter
and synthetic cast shadows (`shadow.py`), so leaves photographed in partial shade are still recognised.

### How the bundled model was chosen
Three settings (crop scale 0.6/0.7/0.8, label smoothing 0.1/0.05/0) were compared **on the validation
split only**, with and without flip test-time augmentation (TTA: average the prediction with a mirrored
copy). They were within a few images of each other; crop 0.8 / no smoothing / TTA was best or tied on
overall accuracy and macro F1. The test split was then scored once. The app applies the same TTA.

## Results (test split, 4,128 in-scope + 811 unknown images)

| Model | Clean | Synthetic shadow | Unknown images rejected | Real leaves answered Unknown |
|---|---|---|---|---|
| Original 15-class | 99.76% | 98.62% | cannot say "unknown" | – |
| Bundled 16-class + shadows + TTA | 99.54% | 99.56% | 100% (811/811) | 0.15% |

Macro F1 over 16 classes: 0.9956. Full per-class numbers and confusions: `results_test.json`
(regenerate with `evaluate.py --split test --tta --json ...`). The same numbers were reproduced by
sending every test image through the app's own `PlantDiseaseModel.predict()`.

The 16-class model makes 9 more mistakes on clean lab photos than the original (19 vs 10 of 4,128);
6 of its errors are real leaves answered "Unknown". That is the price of being able to refuse
non-leaf photos, and it is more accurate than the original once shadows are present.

### Why not grayscale?
Converting photos to grayscale was tested as a way to reduce lighting/shadow effects. With the
original model, grayscale input drops accuracy from 99.76% to 44.60%: colour (yellowing,
brown/black lesions, mosaic patterns) is one of the strongest disease cues. Shadow robustness is
handled with training-time shadow augmentation instead. A grayscale photo is now answered "Unknown".

### Known limits
All test images are lab-style photos (PlantVillage, DTD). Field photos with busy backgrounds, or
non-leaf objects very unlike the Unknown set, may still be misclassified; the app shows a
low-confidence warning below 70%. Collecting and labelling real field photos is the most useful next
step for real-world accuracy.
