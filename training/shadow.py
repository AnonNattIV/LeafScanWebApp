"""Synthetic cast-shadow augmentation (used for training and for robustness tests)."""
import random

from PIL import Image, ImageDraw, ImageFilter


def add_random_shadow(img: Image.Image, rng: random.Random | None = None,
                      strength=(0.35, 0.7)) -> Image.Image:
    """Darken a random polygon of the image with a soft edge, like a hand/plant shadow."""
    rng = rng or random
    w, h = img.size
    mask = Image.new("L", (w, h), 0)
    # polygon anchored on one or two image edges, covering ~20-60% of the frame
    pts = [(rng.uniform(-0.2, 1.2) * w, rng.uniform(-0.2, 1.2) * h) for _ in range(rng.randint(3, 6))]
    ImageDraw.Draw(mask).polygon(pts, fill=255)
    mask = mask.filter(ImageFilter.GaussianBlur(radius=rng.uniform(2, 0.06 * min(w, h))))
    darkness = rng.uniform(*strength)
    dark = img.point(lambda v: int(v * (1 - darkness)))
    return Image.composite(dark, img, mask)
