import os
import random
import time
from functools import partial
from types import SimpleNamespace

import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
import torchmetrics
import yaml
from timm.utils import ModelEmaV3
from torch.optim import AdamW
from transformers import AutoConfig, AutoModel, AutoTokenizer

from scripts.dataset import collate_fn, load_dishes, make_loader, split_dishes


def load_config(path="config.yaml", **changes):
    """Конфиг из yaml, отдельные поля можно поменять через changes."""
    with open(path, encoding="utf-8") as file:
        values = yaml.safe_load(file)
    assert set(changes) <= set(values), "такого поля в конфиге нет"
    return SimpleNamespace(**{**values, **changes})


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True


def get_device(cfg):
    if cfg.DEVICE != "auto":
        return torch.device(cfg.DEVICE)
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def get_collate(cfg):
    tokenizer = AutoTokenizer.from_pretrained(cfg.TEXT_MODEL)
    return partial(collate_fn, tokenizer=tokenizer, max_tokens=cfg.MAX_TOKENS)


class CalorieModel(nn.Module):
    """Фото через CNN, состав через BERT, на выходе одно число."""

    def __init__(self, cfg, pretrained=True):
        super().__init__()
        self.use_image, self.use_text, self.use_mass = cfg.USE_IMAGE, cfg.USE_TEXT, cfg.USE_MASS
        self.mass_scale = cfg.MASS_SCALE
        size = 0
        if self.use_image:
            self.image_encoder = timm.create_model(cfg.IMAGE_MODEL, pretrained=pretrained, num_classes=0)
            self.image_projection = nn.Linear(self.image_encoder.num_features, cfg.HIDDEN_DIM)
            size += cfg.HIDDEN_DIM
        if self.use_text:
            if pretrained:
                self.text_encoder = AutoModel.from_pretrained(cfg.TEXT_MODEL, add_pooling_layer=False)
            else:
                text_config = AutoConfig.from_pretrained(cfg.TEXT_MODEL)
                self.text_encoder = AutoModel.from_config(text_config, add_pooling_layer=False)
            if cfg.FREEZE_EMBEDDINGS:
                self.text_encoder.embeddings.requires_grad_(False)
            # тип у всех токенов один, учить тут нечего
            self.text_encoder.embeddings.token_type_embeddings.requires_grad_(False)
            self.text_projection = nn.Linear(self.text_encoder.config.hidden_size, cfg.HIDDEN_DIM)
            size += cfg.HIDDEN_DIM
        if self.use_mass:
            size += 1
        self.classifier = nn.Sequential(
            nn.Dropout(cfg.DROPOUT),
            nn.Linear(size, cfg.HIDDEN_DIM),
            nn.GELU(),
            nn.Dropout(cfg.DROPOUT),
            nn.Linear(cfg.HIDDEN_DIM, 1),
        )

    def embed_words(self, input_ids):
        # с обычным nn.Embedding два одинаковых запуска на MPS расходились: градиенты повторяющихся
        # токенов складываются в случайном порядке. С one-hot все считается одинаково
        table = self.text_encoder.get_input_embeddings().weight
        unique, places = input_ids.cpu().unique(return_inverse=True)
        places = nn.functional.one_hot(places, len(unique)).to(table.device, table.dtype)
        return places @ table[unique.to(table.device)]

    def forward(self, image, input_ids, attention_mask, mass):
        parts = []
        if self.use_image:
            parts.append(self.image_projection(self.image_encoder(image)))
        if self.use_text:
            words = self.embed_words(input_ids)
            hidden = self.text_encoder(inputs_embeds=words, attention_mask=attention_mask).last_hidden_state
            mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
            parts.append(self.text_projection((hidden * mask).sum(1) / mask.sum(1)))
        # сеть выдает ккал на грамм. Если масса выключена, вместо нее везде MASS_SCALE
        scale = torch.full_like(mass, self.mass_scale)
        if self.use_mass:
            parts.append(torch.log(mass / self.mass_scale).unsqueeze(1))
            scale = mass
        return self.classifier(torch.cat(parts, dim=1)).squeeze(1) * scale


def make_optimizer(model, cfg):
    rates = {
        "text_encoder": cfg.TEXT_LR,
        "image_encoder": cfg.IMAGE_LR,
        "text_projection": cfg.CLASSIFIER_LR,
        "image_projection": cfg.CLASSIFIER_LR,
        "classifier": cfg.CLASSIFIER_LR,
    }
    groups = [
        {"params": [p for p in getattr(model, name).parameters() if p.requires_grad], "lr": lr, "name": name}
        for name, lr in rates.items() if hasattr(model, name)
    ]
    # ничего обучаемого не забыл?
    in_optimizer = {id(p) for group in groups for p in group["params"]}
    trainable = {id(p) for p in model.parameters() if p.requires_grad}
    assert in_optimizer == trainable, "часть весов не попала в оптимизатор"
    return AdamW(groups, weight_decay=cfg.WEIGHT_DECAY)


def lr_factor(step, total_steps, warmup):
    """Разогрев, потом косинус до нуля."""
    warmup_steps = max(1, int(total_steps * warmup))
    if step < warmup_steps:
        return (step + 1) / warmup_steps
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return 0.5 * (1 + np.cos(np.pi * progress))


def forward_batch(model, batch, device):
    inputs = {k: batch[k].to(device) for k in ("image", "input_ids", "attention_mask", "mass")}
    return model(**inputs)


@torch.no_grad()
def predict(model, loader, device):
    """Таблица с предсказаниями и MAE."""
    model.eval()
    metric = torchmetrics.MeanAbsoluteError()
    rows = []
    for batch in loader:
        pred = forward_batch(model, batch, device).float().cpu()
        metric.update(pred, batch["calories"])
        rows += zip(batch["dish_id"], batch["calories"].tolist(), pred.tolist())
    return pd.DataFrame(rows, columns=["dish_id", "calories", "pred"]), metric.compute().item()


def save_model(model, path):
    """Сохраняет веса в половинной точности, так файл вдвое меньше."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    state = {k: v.cpu().half() if v.is_floating_point() else v.cpu() for k, v in model.state_dict().items()}
    torch.save(state, path)


def load_model(cfg, device):
    """Модель с обученными весами из MODEL_PATH."""
    model = CalorieModel(cfg, pretrained=False)
    model.load_state_dict(torch.load(cfg.MODEL_PATH, map_location="cpu", weights_only=True))
    return model.to(device).eval()


def train(cfg):
    """Обучение по конфигу, сохраняет лучшую по val эпоху."""
    set_seed(cfg.SEED)
    device = get_device(cfg)
    parts = split_dishes(load_dishes(cfg), cfg)
    if cfg.LIMIT:
        parts = {name: part.head(cfg.LIMIT) for name, part in parts.items()}
    collate = get_collate(cfg)
    train_loader = make_loader(parts["train"], cfg, collate, train=True)
    val_loader = make_loader(parts["val"], cfg, collate)

    model = CalorieModel(cfg).to(device)
    # усредненная копия весов, с ней val меньше прыгает
    ema = ModelEmaV3(model, decay=cfg.EMA_DECAY)
    optimizer = make_optimizer(model, cfg)
    total_steps = cfg.EPOCHS * len(train_loader)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, partial(lr_factor, total_steps=total_steps, warmup=cfg.WARMUP))
    criterion = nn.L1Loss()

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"device {device}, train {len(parts['train'])}, val {len(parts['val'])}, "
          f"обучаемых весов {n_params / 1e6:.1f} млн")
    print("в оптимизаторе: " + ", ".join(
        f"{g['name']} (lr {g['initial_lr']:g})" for g in optimizer.param_groups), flush=True)

    history, best = [], float("inf")
    train_metric = torchmetrics.MeanAbsoluteError()
    for epoch in range(1, cfg.EPOCHS + 1):
        start = time.time()
        model.train()
        train_metric.reset()
        for batch in train_loader:
            optimizer.zero_grad()
            pred = forward_batch(model, batch, device)
            loss = criterion(pred, batch["calories"].to(device))
            loss.backward()
            optimizer.step()
            scheduler.step()
            ema.update(model)
            train_metric.update(pred.detach().cpu(), batch["calories"])

        train_mae = train_metric.compute().item()
        val_mae = predict(ema.module, val_loader, device)[1]
        note = ""
        if val_mae < best:
            best, note = val_mae, "  сохранил"
            save_model(ema.module, cfg.MODEL_PATH)
        seconds = time.time() - start
        history.append({"epoch": epoch, "train_mae": train_mae, "val_mae": val_mae, "seconds": seconds})
        print(f"эпоха {epoch:2d}/{cfg.EPOCHS}  train MAE {train_mae:6.1f}  val MAE {val_mae:6.1f}  "
              f"{seconds:4.0f} с{note}", flush=True)

    history = pd.DataFrame(history)
    os.makedirs(os.path.dirname(cfg.HISTORY_PATH), exist_ok=True)
    history.to_csv(cfg.HISTORY_PATH, index=False)
    print(f"лучшая val MAE {best:.1f}, время {history['seconds'].sum() / 60:.1f} мин")
    return history


if __name__ == "__main__":
    train(load_config())
