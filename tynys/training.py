"""
Generic training loop shared by the cough detector and the TB cough model.

One epoch = we draw as many clips as the training set has, using balanced
sampling (see data.balanced_weights), augment them, and update the weights
with the AdamW optimiser to minimise binary cross-entropy:
    loss = -[y*log(p) + (1-y)*log(1-p)],  p = sigmoid(logit).
The learning rate follows a cosine curve from 1e-3 down to almost 0.
"""
from __future__ import annotations

import time

import numpy as np
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

from . import config as C
from .data import ClipDataset, balanced_weights
from .metrics import auroc
from .models import TynysNet, pick_device


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def predict_logits(model: TynysNet, clips: np.ndarray, device=None, batch=256) -> np.ndarray:
    """Run the model on many clips (no augmentation) and return one logit each."""
    device = device or next(model.parameters()).device
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(clips), batch):
            x = torch.from_numpy(np.asarray(clips[i:i + batch], dtype=np.float32)).to(device)
            out.append(model(x).squeeze(1).float().cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0, dtype=np.float32)


def train_net(clips: np.ndarray, meta, epochs: int, val_clips=None, val_labels=None,
              lr=C.LEARNING_RATE, batch_size=C.BATCH_SIZE, seed=C.SEED,
              device=None, log=print, background=None) -> tuple[TynysNet, list[dict]]:
    """Train a fresh TynysNet on `clips` with labels meta['label'].

    `meta` must contain participant_id and label (used for balanced sampling).
    `background` (optional): non-cough clips mixed in as background sound
    during augmentation (the cough detector uses its training non-coughs).
    If validation data is given, the clip-level AUROC is printed after every
    epoch - for monitoring only, it is NOT used to pick the epoch (that would
    leak information from the test people into the model).
    """
    set_seed(seed)
    device = device or pick_device()
    model = TynysNet().to(device)
    labels = meta["label"].to_numpy().astype(np.float32)
    dataset = ClipDataset(clips, labels, train=True, seed=seed, sounds=background)
    weights = balanced_weights(meta)
    sampler = WeightedRandomSampler(torch.as_tensor(weights, dtype=torch.double),
                                    num_samples=len(dataset), replacement=True,
                                    generator=torch.Generator().manual_seed(seed))
    loader = DataLoader(dataset, batch_size=batch_size, sampler=sampler, num_workers=0)
    optimiser = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=C.WEIGHT_DECAY)
    steps = max(1, epochs * len(loader))
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, max_lr=lr, total_steps=steps,
                                                   pct_start=0.1, anneal_strategy="cos")
    loss_fn = torch.nn.BCEWithLogitsLoss()
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        t0, total, count = time.time(), 0.0, 0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            optimiser.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            optimiser.step()
            schedule.step()
            total += float(loss.detach()) * len(x)
            count += len(x)
        row = {"epoch": epoch, "train_loss": total / max(1, count), "seconds": time.time() - t0}
        if val_clips is not None and len(val_clips):
            row["val_clip_auroc"] = auroc(val_labels, predict_logits(model, val_clips, device))
        history.append(row)
        log("  epoch %2d  loss %.4f%s  (%.0fs)" % (
            epoch, row["train_loss"],
            "  val clip AUROC %.3f" % row["val_clip_auroc"] if "val_clip_auroc" in row else "",
            row["seconds"]))
    model.eval()
    return model, history


def save_checkpoint(model: TynysNet, path, extra: dict | None = None) -> None:
    torch.save({"state_dict": model.state_dict(), "extra": extra or {}}, path)


def load_checkpoint(path, device="cpu") -> tuple[TynysNet, dict]:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = TynysNet().to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt.get("extra", {})
