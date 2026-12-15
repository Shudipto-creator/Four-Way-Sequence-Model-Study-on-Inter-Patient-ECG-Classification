"""PTB-XL multilabel trainer with validation-only threshold selection."""
from __future__ import annotations
import copy
import math
import time
from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import f1_score
from ecgstudy.metrics import multilabel_metrics, select_f1_thresholds

class PTBXLTrainer:
    def __init__(
        self, model, learning_rate=5e-4, weight_decay=0.01, device="auto",
        gradient_clip=1.0, precision="auto",
    ):
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.model = model.to(self.device)
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=learning_rate, weight_decay=weight_decay
        )
        self.criterion = torch.nn.BCEWithLogitsLoss()
        self.gradient_clip = gradient_clip
        if self.device.type != "cuda" or precision == "fp32":
            self.precision_mode = "fp32"
        elif precision == "bf16" or (precision == "auto" and torch.cuda.is_bf16_supported()):
            if not torch.cuda.is_bf16_supported():
                raise RuntimeError("bf16 requested but unsupported by this GPU")
            self.precision_mode = "bf16"
        else:
            self.precision_mode = "fp16"
        self.scaler = torch.amp.GradScaler(
            "cuda", enabled=self.device.type == "cuda" and self.precision_mode == "fp16"
        )

    def _autocast(self):
        if self.precision_mode == "fp32":
            return torch.autocast(device_type="cpu", enabled=False)
        dtype = torch.bfloat16 if self.precision_mode == "bf16" else torch.float16
        return torch.autocast(device_type="cuda", dtype=dtype)

    @torch.no_grad()
    def evaluate(self, loader, thresholds=None):
        self.model.eval()
        targets, probs, losses = [], [], []
        for x, y, _metadata in loader:
            x, y = x.to(self.device), y.to(self.device).float()
            with self._autocast():
                logits = self.model(x)
                loss = self.criterion(logits.float(), y)
            targets.append(y.cpu().numpy())
            probs.append(torch.sigmoid(logits.float()).cpu().numpy())
            losses.append(float(loss.item()))
        y_true, probabilities = np.concatenate(targets), np.concatenate(probs)
        chosen = thresholds
        if chosen is None:
            chosen = np.full(y_true.shape[1], 0.5, dtype=np.float64)
        metrics = multilabel_metrics(y_true, probabilities, chosen)
        metrics["loss"] = float(np.mean(losses))
        return metrics, y_true, probabilities

    def fit(self, train_loader, validation_loader, epochs=60, patience=10, checkpoint_path=None):
        steps = max(1, epochs * len(train_loader))
        warmup = max(1, int(steps * 0.05))
        def schedule(step):
            if step < warmup:
                return (step + 1) / warmup
            p = min(1.0, (step - warmup) / max(1, steps - warmup))
            return 0.5 * (1 + math.cos(math.pi * p))
        scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, schedule)
        best, best_epoch, stale, best_state = -float("inf"), 0, 0, None
        start = time.perf_counter()
        history = []
        for epoch in range(epochs):
            self.model.train()
            total, count = 0.0, 0
            for x, y, _metadata in train_loader:
                x, y = x.to(self.device), y.to(self.device).float()
                self.optimizer.zero_grad(set_to_none=True)
                with self._autocast():
                    logits = self.model(x)
                    loss = self.criterion(logits.float(), y)
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.gradient_clip)
                self.scaler.step(self.optimizer)
                self.scaler.update()
                scheduler.step()
                total += float(loss.item()) * len(y)
                count += len(y)
            val, yv, pv = self.evaluate(validation_loader)
            thresholds = select_f1_thresholds(yv, pv)
            val = multilabel_metrics(yv, pv, thresholds)
            score = val["macro_f1"]
            history.append({"epoch": epoch + 1, "train_loss": total / max(count, 1),
                            "val_loss": float("nan"), "val_macro_f1": score,
                            "val_macro_auroc": self.evaluate(validation_loader)[0]["macro_auroc"]})
            if score > best:
                best, best_epoch, stale = score, epoch + 1, 0
                best_state = copy.deepcopy(self.model.state_dict())
                if checkpoint_path:
                    target = Path(checkpoint_path)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    temp = target.with_suffix(target.suffix + ".tmp")
                    torch.save({"model_state_dict": best_state, "thresholds": thresholds,
                                "best_epoch": best_epoch, "best_val_macro_f1": best}, temp)
                    temp.replace(target)
            else:
                stale += 1
            if stale >= patience:
                break
        if best_state is None:
            raise RuntimeError("PTB-XL training did not produce a checkpoint")
        self.model.load_state_dict(best_state)
        final_val, yv, pv = self.evaluate(validation_loader)
        thresholds = select_f1_thresholds(yv, pv)
        return {
            "history": history, "best_epoch": best_epoch,
            "best_val_macro_f1": best, "thresholds": thresholds,
            "epochs_run": len(history), "train_time_s": time.perf_counter() - start,
            "precision_mode": self.precision_mode,
        }
