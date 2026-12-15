"""PTB-XL multilabel trainer with validation-only threshold selection."""
from __future__ import annotations

import copy
import itertools
import math
import time
from pathlib import Path

import numpy as np
import torch

from ecgstudy.metrics import multilabel_metrics, select_f1_thresholds


class PTBXLTrainer:
    """Select checkpoints by validation macro AUROC, never by test results."""

    def __init__(
        self, model, learning_rate=5e-4, weight_decay=0.01, device="auto",
        gradient_clip=1.0, precision="auto", accumulation_steps=1,
        warmup_fraction=0.05,
    ):
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.model = model.to(self.device)
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=learning_rate, weight_decay=weight_decay
        )
        self.criterion = torch.nn.BCEWithLogitsLoss(reduction="sum")
        self.gradient_clip = float(gradient_clip)
        self.accumulation_steps = max(1, int(accumulation_steps))
        self.warmup_fraction = float(warmup_fraction)
        if self.device.type != "cuda" or precision == "fp32":
            self.precision_mode = "fp32"
        elif precision == "bf16" or (
            precision == "auto" and torch.cuda.is_bf16_supported()
        ):
            if not torch.cuda.is_bf16_supported():
                raise RuntimeError("bf16 requested but unsupported by this GPU")
            self.precision_mode = "bf16"
        elif precision in {"auto", "fp16"}:
            self.precision_mode = "fp16"
        else:
            raise ValueError("precision must be auto, fp32, bf16, or fp16")
        self.scaler = torch.amp.GradScaler(
            "cuda",
            enabled=self.device.type == "cuda" and self.precision_mode == "fp16",
        )

    def _autocast(self):
        if self.precision_mode == "fp32":
            return torch.autocast(device_type="cpu", enabled=False)
        dtype = torch.bfloat16 if self.precision_mode == "bf16" else torch.float16
        return torch.autocast(device_type="cuda", dtype=dtype)

    @torch.no_grad()
    def evaluate(self, loader, thresholds=None):
        self.model.eval()
        targets, probabilities = [], []
        loss_numerator, loss_denominator = 0.0, 0
        for x, y, _metadata in loader:
            x, y = x.to(self.device), y.to(self.device).float()
            with self._autocast():
                logits = self.model(x)
                loss_sum = self.criterion(logits.float(), y)
            targets.append(y.cpu().numpy())
            probabilities.append(torch.sigmoid(logits.float()).cpu().numpy())
            loss_numerator += float(loss_sum.item())
            loss_denominator += int(y.numel())
        y_true, probs = np.concatenate(targets), np.concatenate(probabilities)
        chosen = thresholds if thresholds is not None else np.full(y_true.shape[1], 0.5)
        metrics = multilabel_metrics(y_true, probs, chosen)
        metrics["loss"] = loss_numerator / max(loss_denominator, 1)
        return metrics, y_true, probs

    def fit(
        self, train_loader, validation_loader, epochs=60, patience=10,
        checkpoint_path=None,
    ):
        if len(train_loader) == 0:
            raise ValueError("PTB-XL training loader has no batches")
        updates_per_epoch = math.ceil(len(train_loader) / self.accumulation_steps)
        total_updates = max(1, epochs * updates_per_epoch)
        warmup = max(1, int(total_updates * self.warmup_fraction))

        def schedule(step):
            if step < warmup:
                return (step + 1) / warmup
            progress = min(1.0, (step - warmup) / max(1, total_updates - warmup))
            return 0.5 * (1 + math.cos(math.pi * progress))

        scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, schedule)
        best_auroc = -float("inf")
        best_val_f1 = float("nan")
        best_epoch = 0
        stale = 0
        best_state = None
        best_thresholds = None
        start = time.perf_counter()
        history = []
        epoch_times = []
        train_epoch_times = []
        samples_per_epoch = []

        for epoch in range(epochs):
            epoch_start = time.perf_counter()
            self.model.train()
            train_epoch_start = time.perf_counter()
            self.optimizer.zero_grad(set_to_none=True)
            loss_numerator, loss_denominator = 0.0, 0
            epoch_samples = 0
            batches = len(train_loader)
            iterator = iter(train_loader)
            for group_start in range(0, batches, self.accumulation_steps):
                group_size = min(self.accumulation_steps, batches - group_start)
                group = list(itertools.islice(iterator, group_size))
                if not group:
                    break
                group_elements = sum(int(batch[1].numel()) for batch in group)
                for x, y, _metadata in group:
                    x, y = x.to(self.device), y.to(self.device).float()
                    with self._autocast():
                        logits = self.model(x)
                        loss_sum = self.criterion(logits.float(), y)
                        scaled_loss = loss_sum / group_elements
                    self.scaler.scale(scaled_loss).backward()
                    loss_numerator += float(loss_sum.item())
                    epoch_samples += int(x.shape[0])
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), self.gradient_clip
                )
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                loss_denominator += group_elements

            train_epoch_time = time.perf_counter() - train_epoch_start
            raw_val, y_val, p_val = self.evaluate(validation_loader)
            thresholds = select_f1_thresholds(y_val, p_val)
            val_metrics = multilabel_metrics(y_val, p_val, thresholds)
            validation_auroc = float(raw_val["macro_auroc"])
            validation_f1 = float(val_metrics["macro_f1"])
            epoch_time = time.perf_counter() - epoch_start
            epoch_times.append(epoch_time)
            train_epoch_times.append(train_epoch_time)
            samples_per_epoch.append(epoch_samples)
            history.append({
                "epoch": epoch + 1,
                "train_loss": loss_numerator / max(loss_denominator, 1),
                "val_loss": raw_val["loss"],
                "val_macro_auroc": validation_auroc,
                "val_macro_f1": validation_f1,
                "learning_rate": self.optimizer.param_groups[0]["lr"],
                "epoch_time_s": epoch_time,
                "train_epoch_time_s": train_epoch_time,
                "train_samples": epoch_samples,
                "train_throughput_sps": epoch_samples / max(train_epoch_time, 1e-12),
            })

            if np.isfinite(validation_auroc) and validation_auroc > best_auroc:
                best_auroc = validation_auroc
                best_val_f1 = validation_f1
                best_epoch = epoch + 1
                stale = 0
                best_state = copy.deepcopy(self.model.state_dict())
                best_thresholds = np.asarray(thresholds, dtype=np.float64)
                if checkpoint_path is not None:
                    target = Path(checkpoint_path)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    temporary = target.with_suffix(target.suffix + ".tmp")
                    torch.save({
                        "model_state_dict": best_state,
                        "thresholds": best_thresholds,
                        "best_epoch": best_epoch,
                        "best_val_macro_auroc": best_auroc,
                        "best_val_macro_f1": best_val_f1,
                    }, temporary)
                    temporary.replace(target)
            else:
                stale += 1
            if stale >= patience:
                break

        if best_state is None or best_thresholds is None:
            raise RuntimeError(
                "PTB-XL training produced no finite validation macro AUROC checkpoint."
            )
        self.model.load_state_dict(best_state)
        return {
            "history": history,
            "best_epoch": best_epoch,
            "best_val_macro_auroc": best_auroc,
            "best_val_macro_f1": best_val_f1,
            "thresholds": best_thresholds,
            "epochs_run": len(history),
            "train_time_s": time.perf_counter() - start,
            "mean_epoch_time_s": (
                float(np.mean(epoch_times)) if epoch_times else float("nan")
            ),
            "mean_train_epoch_time_s": (
                float(np.mean(train_epoch_times)) if train_epoch_times else float("nan")
            ),
            "mean_samples_per_epoch": (
                float(np.mean(samples_per_epoch)) if samples_per_epoch else 0.0
            ),
            "mean_train_throughput_sps": (
                float(np.mean([
                    samples / max(duration, 1e-12)
                    for samples, duration in zip(samples_per_epoch, train_epoch_times)
                ])) if train_epoch_times else 0.0
            ),
            "precision_mode": self.precision_mode,
        }
