import os

import albumentations as A
import numpy as np
import pandas as pd
import torch
from albumentations.pytorch import ToTensorV2
from PIL import Image
from sklearn.model_selection import GroupShuffleSplit
from torch.utils.data import DataLoader, Dataset

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def load_dishes(cfg):
    """Таблица блюд с названиями ингредиентов и номером серии снимков."""
    dishes = pd.read_csv(os.path.join(cfg.DATA_DIR, "dish.csv"))
    ingredients = pd.read_csv(os.path.join(cfg.DATA_DIR, "ingredients.csv"))
    names = dict(zip(ingredients["id"], ingredients["ingr"]))

    ids = dishes["ingredients"].str.split(";").apply(lambda items: [int(i.split("_")[1]) for i in items])
    dishes["ingr_list"] = ids.apply(lambda items: [names[i] for i in items])
    dishes["text"] = dishes["ingr_list"].str.join(", ")
    dishes["n_ingr"] = ids.str.len()

    # в dish_id записано время съемки. Если следующий снимок сделан почти сразу
    # и к составу только добавили еду, это та же тарелка
    dishes["time"] = dishes["dish_id"].str.split("_").str[1].astype(int)
    dishes = dishes.sort_values(["time", "dish_id"]).reset_index(drop=True)
    sets = [set(items) for items in dishes["ingr_list"]]
    series, current = [], 0
    for i in range(len(dishes)):
        if i > 0:
            close = dishes["time"][i] - dishes["time"][i - 1] < cfg.SERIES_GAP
            grows = sets[i - 1] <= sets[i]
            current += not (close and grows)
        series.append(current)
    dishes["series"] = series
    return dishes


def split_dishes(dishes, cfg):
    """Отделяет val от train целыми сериями, test не трогает."""
    test = dishes[dishes["split"] == "test"]
    pool = dishes[dishes["split"] == "train"]
    # минус ошибки разметки и тарелки, которые есть в test
    pool = pool[~pool["dish_id"].isin(cfg.DROP_TRAIN)]
    pool = pool[~pool["series"].isin(test["series"])]

    splitter = GroupShuffleSplit(n_splits=1, test_size=cfg.VAL_SIZE, random_state=cfg.SEED)
    train_idx, val_idx = next(splitter.split(pool, groups=pool["series"]))
    parts = {"train": pool.iloc[train_idx], "val": pool.iloc[val_idx], "test": test}
    return {name: part.reset_index(drop=True) for name, part in parts.items()}


def small_image_path(dish_id, cfg):
    """Путь к копии 320x240, при первом обращении создает ее."""
    small_path = os.path.join(cfg.CACHE_DIR, f"{dish_id}.jpg")
    if not os.path.exists(small_path):
        os.makedirs(cfg.CACHE_DIR, exist_ok=True)
        img_path = os.path.join(cfg.DATA_DIR, "images", str(dish_id), "rgb.png")
        image = Image.open(img_path).convert("RGB")
        image.resize((320, 240), Image.Resampling.LANCZOS).save(small_path, quality=95)
    return small_path


def get_transforms(cfg, train):
    """Без кропа и масштаба, иначе по фото не понять размер порции."""
    height, width = cfg.IMAGE_SIZE
    steps = [A.Resize(height, width)]
    if train:
        steps += [
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.Rotate(limit=30, p=0.7),
            A.RandomBrightnessContrast(brightness_limit=0.15, contrast_limit=0.15, p=0.5),
            A.HueSaturationValue(hue_shift_limit=5, sat_shift_limit=15, val_shift_limit=0, p=0.3),
        ]
    steps += [A.Normalize(IMAGENET_MEAN, IMAGENET_STD), ToTensorV2()]
    return A.Compose(steps, seed=cfg.SEED)


class DishDataset(Dataset):
    def __init__(self, dishes, cfg, train=False):
        self.dishes = dishes.reset_index(drop=True)
        self.cfg = cfg
        self.train = train
        self.transforms = get_transforms(cfg, train)
        self.rng = np.random.default_rng(cfg.SEED)

    def __len__(self):
        return len(self.dishes)

    def __getitem__(self, idx):
        row = self.dishes.iloc[idx]
        image = np.array(Image.open(small_image_path(row["dish_id"], self.cfg)))
        ingredients = list(row["ingr_list"])
        if self.train:
            self.rng.shuffle(ingredients)
        return {
            "dish_id": row["dish_id"],
            "image": self.transforms(image=image)["image"],
            "text": ", ".join(ingredients),
            "mass": np.float32(row["total_mass"]),
            "calories": np.float32(row["total_calories"]),
        }


def collate_fn(batch, tokenizer, max_tokens):
    # длина кратна 32, чтобы MPS не копил память под каждую новую длину
    tokens = tokenizer(
        [item["text"] for item in batch],
        padding=True, pad_to_multiple_of=32, truncation=True, max_length=max_tokens, return_tensors="pt",
    )
    return {
        "dish_id": [item["dish_id"] for item in batch],
        "image": torch.stack([item["image"] for item in batch]),
        "input_ids": tokens["input_ids"],
        "attention_mask": tokens["attention_mask"],
        "mass": torch.tensor([item["mass"] for item in batch]),
        "calories": torch.tensor([item["calories"] for item in batch]),
    }


def make_loader(dishes, cfg, collate, train=False):
    generator = torch.Generator().manual_seed(cfg.SEED)
    return DataLoader(
        DishDataset(dishes, cfg, train), batch_size=cfg.BATCH_SIZE, shuffle=train,
        drop_last=train, num_workers=cfg.NUM_WORKERS, collate_fn=collate, generator=generator,
    )
