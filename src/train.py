from dataclasses import dataclass
from pathlib import Path
import time
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR, ReduceLROnPlateau


@dataclass
class TrainConfig:
    epochs: int = 1
    lr: float = 1e-3
    weight_decay: float = 1e-4
    scheduler: str = "plateau"  # "plateau" | "cosine"
    loss_type: str = "bce"      # "bce" (num_classes=1) | "ce" (num_classes=2)
    grad_clip: float = 1.0
    checkpoint_dir: str = "checkpoints"


def get_criterion(loss_type: str) -> nn.Module:
    if loss_type == "bce":
        return nn.BCEWithLogitsLoss()
    if loss_type == "ce":
        return nn.CrossEntropyLoss()
    raise ValueError(f"Unsupported loss_type: {loss_type}")


def get_scheduler(optimizer, cfg: TrainConfig):
    if cfg.scheduler == "plateau":
        return ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)
    if cfg.scheduler == "cosine":
        return CosineAnnealingLR(optimizer, T_max=max(cfg.epochs, 1), eta_min=1e-6)
    raise ValueError(f"Unsupported scheduler: {cfg.scheduler}")


def _compute_loss_and_correct(logits: torch.Tensor, targets: torch.Tensor, criterion: nn.Module, loss_type: str):
    if loss_type == "bce":
        logits_1d = logits.squeeze(-1)
        targets_f = targets.float()
        loss = criterion(logits_1d, targets_f)
        preds = (torch.sigmoid(logits_1d) >= 0.5).float()
        correct = (preds == targets_f).sum().item()
        total = targets_f.numel()
        return loss, correct, total

    targets_l = targets.long()
    loss = criterion(logits, targets_l)
    preds = logits.argmax(dim=-1)
    correct = (preds == targets_l).sum().item()
    total = targets_l.numel()
    return loss, correct, total


def run_epoch(model, loader, criterion, device: torch.device, cfg: TrainConfig, optimizer=None):
    is_train = optimizer is not None
    model.train() if is_train else model.eval()

    running_loss = 0.0
    correct = 0
    total = 0

    context = torch.enable_grad() if is_train else torch.no_grad()
    with context:
        for batch in loader:
            x = batch[0].to(device, non_blocking=True)
            y = batch[1].to(device, non_blocking=True)

            if is_train:
                optimizer.zero_grad(set_to_none=True)

            logits = model(x)
            loss, batch_correct, batch_total = _compute_loss_and_correct(logits, y, criterion, cfg.loss_type)

            if is_train:
                loss.backward()
                if cfg.grad_clip > 0:
                    nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                optimizer.step()

            running_loss += loss.item() * batch_total
            correct += batch_correct
            total += batch_total

    return {
        "loss": running_loss / max(total, 1),
        "acc": correct / max(total, 1),
    }


def fit(model, loaders: dict, device: torch.device, cfg: TrainConfig):
    criterion = get_criterion(cfg.loss_type)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = Adam(trainable_params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = get_scheduler(optimizer, cfg)

    ckpt_dir = Path(cfg.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_val_loss = float("inf")
    history = []

    for epoch in range(1, cfg.epochs + 1):
        t0 = time.perf_counter()
        train_metrics = run_epoch(model, loaders["train"], criterion, device, cfg, optimizer=optimizer)
        val_metrics = run_epoch(model, loaders["val"], criterion, device, cfg, optimizer=None)

        if isinstance(scheduler, ReduceLROnPlateau):
            scheduler.step(val_metrics["loss"])
        else:
            scheduler.step()

        current_lr = optimizer.param_groups[0]["lr"]
        elapsed = time.perf_counter() - t0

        row = {
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "train_acc": train_metrics["acc"],
            "val_loss": val_metrics["loss"],
            "val_acc": val_metrics["acc"],
            "lr": current_lr,
            "sec": elapsed,
        }
        history.append(row)

        print(
            f"Epoch {epoch:02d}/{cfg.epochs:02d} | "
            f"train_loss: {train_metrics['loss']:.4f}, train_acc: {train_metrics['acc']:.4f} | "
            f"val_loss: {val_metrics['loss']:.4f}, val_acc: {val_metrics['acc']:.4f} | "
            f"lr: {current_lr:.2e} | {elapsed:.1f}s"
        )

        if val_metrics["loss"] < best_val_loss:
            best_val_loss = val_metrics["loss"]
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_loss": best_val_loss,
                    "config": cfg.__dict__,
                },
                ckpt_dir / "resnet50_best.pt",
            )

    return history
