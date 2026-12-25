"""Shared training loop with validation-only checkpoint selection."""
from __future__ import annotations
import copy
import itertools
import math
import time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from sklearn.metrics import f1_score
from ecgstudy.data.labels import AAMI_CLASSES, AAMI_MACRO_CLASSES

def inverse_frequency_weights(
    labels, num_classes: int = 5, clip: float = 20.0,
    normal_cap: int | None = None, normal_class_id: int = 0,
) -> torch.Tensor:
    """Compute inverse frequencies from the effective, epoch-capped sampler distribution."""
    values = np.asarray(labels, dtype=np.int64)
    counts = np.bincount(values, minlength=num_classes).astype(np.float64)
    if normal_cap is not None:
        if normal_cap < 0 or not 0 <= normal_class_id < num_classes:
            raise ValueError("Invalid normal class cap or class index")
        counts[normal_class_id] = min(counts[normal_class_id], normal_cap)
    weights = np.zeros(num_classes, dtype=np.float64)
    present = counts > 0
    if not np.any(present):
        raise ValueError("Training labels are empty")
    weights[present] = 1.0 / counts[present]
    weights[present] /= weights[present].mean()
    weights = np.clip(weights, 0.0, clip)
    return torch.tensor(weights, dtype=torch.float32)

def _unpack_batch(batch):
    x, y = batch[0], batch[1]
    metadata = batch[2] if len(batch) > 2 else None
    center = metadata.get("center_sample") if isinstance(metadata, dict) else None
    rr_features = metadata.get("rr_features") if isinstance(metadata, dict) else None
    return x, y, center, rr_features


def _forward_model(model, x, center, rr_features):
    if rr_features is None:
        return model(x, center_sample=center)
    return model(x, center_sample=center, rr_features=rr_features)

class Trainer:
    def __init__(
        self, model: nn.Module, learning_rate: float = 5e-4,
        weight_decay: float = 0.01, class_weights: torch.Tensor | None = None,
        device: str | torch.device = "auto", gradient_clip: float = 1.0,
        accumulation_steps: int = 1, warmup_fraction: float = 0.05,
        precision: str = "auto",
    ):
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.model = model.to(self.device)
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=learning_rate, weight_decay=weight_decay
        )
        self.class_weights = (
            class_weights.to(self.device) if class_weights is not None else None
        )
        self.criterion = nn.CrossEntropyLoss(
            weight=self.class_weights, reduction="sum"
        )
        self.gradient_clip = float(gradient_clip)
        self.accumulation_steps = max(1, int(accumulation_steps))
        self.warmup_fraction = float(warmup_fraction)
        if precision not in {"auto", "fp32", "bf16", "fp16"}:
            raise ValueError("precision must be auto, fp32, bf16, or fp16")
        self.precision_mode = self._select_precision(precision)
        self.scaler = torch.amp.GradScaler(
            "cuda", enabled=self.device.type == "cuda" and self.precision_mode == "fp16"
        )

    def _supports_native_bf16(self) -> bool:
        """Return True only when the active GPU has native BF16 hardware support.

        torch.cuda.is_bf16_supported() may report emulated support on older
        architectures. Turing GPUs such as the Tesla T4 (SM 7.5) do not have
        native BF16 Tensor Core support, so capability 8.0 or newer is required.
        """
        if self.device.type != "cuda":
            return False
        major, _minor = torch.cuda.get_device_capability(self.device)
        return major >= 8 and bool(torch.cuda.is_bf16_supported())

    def _select_precision(self, requested: str) -> str:
        if self.device.type != "cuda" or requested == "fp32":
            return "fp32"
        native_bf16 = self._supports_native_bf16()
        if requested == "bf16":
            if not native_bf16:
                capability = torch.cuda.get_device_capability(self.device)
                raise RuntimeError(
                    "bf16 was requested but this GPU does not provide native "
                    f"BF16 support (compute capability {capability[0]}.{capability[1]})."
                )
            return "bf16"
        if requested == "fp16":
            return "fp16"
        return "bf16" if native_bf16 else "fp16"

    def _autocast(self):
        if self.device.type != "cuda" or self.precision_mode == "fp32":
            return torch.autocast(device_type="cpu", enabled=False)
        dtype = torch.bfloat16 if self.precision_mode == "bf16" else torch.float16
        return torch.autocast(device_type="cuda", dtype=dtype)

    @torch.no_grad()
    def _validate(self, loader) -> tuple[float, float]:
        self.model.eval()
        loss_numerator, loss_denominator = 0.0, 0.0
        targets, predictions = [], []
        for batch in loader:
            x, y, center, rr_features = _unpack_batch(batch)
            x = x.to(self.device, non_blocking=True)
            y = y.to(self.device, non_blocking=True)
            if center is not None:
                center = center.to(self.device, non_blocking=True)
            if rr_features is not None:
                rr_features = rr_features.to(self.device, non_blocking=True)
            with self._autocast():
                logits = _forward_model(self.model, x, center, rr_features)
                loss_sum = self.criterion(logits.float(), y)
            loss_numerator += float(loss_sum.item())
            denominator = (
                float(self.class_weights[y].sum().item())
                if self.class_weights is not None else float(y.numel())
            )
            loss_denominator += denominator
            targets.append(y.cpu().numpy())
            predictions.append(logits.argmax(dim=-1).cpu().numpy())
        y_true = np.concatenate(targets)
        y_pred = np.concatenate(predictions)
        class_ids = [AAMI_CLASSES.index(name) for name in AAMI_MACRO_CLASSES]
        score = f1_score(y_true, y_pred, labels=class_ids, average="macro", zero_division=0)
        return loss_numerator / max(loss_denominator, 1e-12), float(score)

    def fit(
        self, train_loader, validation_loader, epochs: int = 60,
        patience: int = 10, checkpoint_path: str | Path | None = None,
    ) -> dict:
        if len(train_loader) == 0:
            raise ValueError("Training loader has no batches")
        batches_per_epoch = len(train_loader)
        updates_per_epoch = math.ceil(batches_per_epoch / self.accumulation_steps)
        total_steps = max(1, epochs * updates_per_epoch)
        warmup_steps = max(1, int(total_steps * self.warmup_fraction))

        def schedule(step):
            if step < warmup_steps:
                return float(step + 1) / warmup_steps
            progress = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
            return 0.5 * (1.0 + math.cos(math.pi * progress))

        scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, schedule)
        best_score, best_epoch, stale = -float("inf"), 0, 0
        best_state = None
        history = []
        start_time = time.perf_counter()
        epoch_times = []
        train_epoch_times = []
        samples_per_epoch = []
        for epoch in range(int(epochs)):
            epoch_start = time.perf_counter()
            sampler = getattr(train_loader, "sampler", None)
            if hasattr(sampler, "set_epoch"):
                sampler.set_epoch(epoch)
            self.model.train()
            train_epoch_start = time.perf_counter()
            self.optimizer.zero_grad(set_to_none=True)
            loss_numerator, loss_denominator = 0.0, 0.0
            epoch_samples = 0
            batches = len(train_loader)
            iterator = iter(train_loader)
            for group_start in range(0, batches, self.accumulation_steps):
                group_size = min(self.accumulation_steps, batches - group_start)
                group = list(itertools.islice(iterator, group_size))
                if not group:
                    break
                group_targets = torch.cat([item[1].reshape(-1) for item in group]).to(self.device)
                normalizer = (
                    self.class_weights[group_targets].sum()
                    if self.class_weights is not None
                    else torch.tensor(float(group_targets.numel()), device=self.device)
                )
                for batch in group:
                    x, y, center, rr_features = _unpack_batch(batch)
                    x = x.to(self.device, non_blocking=True)
                    y = y.to(self.device, non_blocking=True)
                    if center is not None:
                        center = center.to(self.device, non_blocking=True)
                    if rr_features is not None:
                        rr_features = rr_features.to(self.device, non_blocking=True)
                    with self._autocast():
                        logits = _forward_model(self.model, x, center, rr_features)
                        loss_sum = self.criterion(logits.float(), y)
                        scaled_loss = loss_sum / normalizer
                    self.scaler.scale(scaled_loss).backward()
                    loss_numerator += float(loss_sum.item())
                    epoch_samples += int(y.shape[0])
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.gradient_clip)
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                loss_denominator += float(normalizer.item())
            train_epoch_time = time.perf_counter() - train_epoch_start
            val_loss, val_f1 = self._validate(validation_loader)
            epoch_time = time.perf_counter() - epoch_start
            epoch_times.append(epoch_time)
            train_epoch_times.append(train_epoch_time)
            samples_per_epoch.append(epoch_samples)
            row = {
                "epoch": epoch + 1, "train_loss": loss_numerator / max(loss_denominator, 1e-12),
                "val_loss": val_loss, "val_macro_f1": val_f1,
                "learning_rate": self.optimizer.param_groups[0]["lr"],
                "epoch_time_s": epoch_time,
                "train_epoch_time_s": train_epoch_time,
                "train_samples": epoch_samples,
                "train_throughput_sps": epoch_samples / max(train_epoch_time, 1e-12),
            }
            history.append(row)
            if val_f1 > best_score:
                best_score, best_epoch, stale = val_f1, epoch + 1, 0
                best_state = copy.deepcopy(self.model.state_dict())
                if checkpoint_path is not None:
                    target = Path(checkpoint_path)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    temporary = target.with_suffix(target.suffix + ".tmp")
                    torch.save({
                        "model_state_dict": best_state, "best_epoch": best_epoch,
                        "best_val_macro_f1": best_score,
                    }, temporary)
                    temporary.replace(target)
            else:
                stale += 1
            if stale >= patience:
                break
        if best_state is None:
            raise RuntimeError("Training did not produce a finite validation checkpoint")
        self.model.load_state_dict(best_state)
        return {
            "history": history, "best_epoch": best_epoch, "best_val_macro_f1": best_score,
            "epochs_run": len(history), "train_time_s": time.perf_counter() - start_time,
            "mean_epoch_time_s": float(np.mean(epoch_times)) if epoch_times else float("nan"),
            "mean_train_epoch_time_s": (
                float(np.mean(train_epoch_times)) if train_epoch_times else float("nan")
            ),
            "mean_samples_per_epoch": float(np.mean(samples_per_epoch)) if samples_per_epoch else 0.0,
            "mean_train_throughput_sps": (
                float(np.mean([
                    samples / max(duration, 1e-12)
                    for samples, duration in zip(samples_per_epoch, train_epoch_times)
                ])) if train_epoch_times else 0.0
            ),
            "precision_mode": self.precision_mode,
        }
