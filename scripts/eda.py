import math
import os
from multiprocessing.pool import ThreadPool

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from scripts.dataset import small_image_path

BLUE, ORANGE, GREEN, GRAY = "#257de0", "#f47230", "#00b894", "#8a8a8a"


def set_style():
    plt.rcParams.update({
        "figure.dpi": 90, "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": "#e6e6e6", "axes.axisbelow": True, "axes.titlesize": 10,
        "axes.titlelocation": "left", "legend.frameon": False,
    })


def check_images(dishes, cfg):
    """Открывает все исходные фото, считает размер и яркость."""
    def check(dish_id):
        path = os.path.join(cfg.DATA_DIR, "images", dish_id, "rgb.png")
        try:
            with Image.open(path) as image:
                gray = np.asarray(image.convert("L"))
            return dish_id, True, f"{gray.shape[1]}x{gray.shape[0]}", gray.mean(), gray.std()
        except (OSError, SyntaxError):
            return dish_id, False, None, np.nan, np.nan

    with ThreadPool(4) as pool:
        rows = pool.map(check, dishes["dish_id"])
    return pd.DataFrame(rows, columns=["dish_id", "opened", "size", "brightness", "contrast"])


def short(text, limit=34):
    return text if len(text) <= limit else text[:limit - 3].rsplit(",", 1)[0] + ", ..."


def show_dishes(dishes, cfg, cols=4, titles=None):
    """Сетка фото с подписями."""
    rows = math.ceil(len(dishes) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(3.1 * cols, 2.9 * rows), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for i, (ax, (_, row)) in enumerate(zip(axes.flat, dishes.iterrows())):
        ax.imshow(Image.open(small_image_path(row["dish_id"], cfg)))
        title = titles[i] if titles else (
            f"{row['total_calories']:.0f} ккал, {row['total_mass']:.0f} г\n{short(row['text'])}")
        ax.set_title(title, fontsize=9)
    plt.tight_layout()
    plt.show()
