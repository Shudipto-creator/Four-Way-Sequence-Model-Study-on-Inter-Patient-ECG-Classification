from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import yaml

import ecgstudy.experiment as experiment
from ecgstudy.data.labels import AAMI_MACRO_CLASSES
from ecgstudy.train import Trainer


class TinyBeatDataset(torch.utils.data.Dataset):
    def __init__(self, split: str, events: list[str]):
        events.append(f"dataset_{split}")
        self.split = split
        self.class_names = AAMI_MACRO_CLASSES
        self._labels = np.arange(8, dtype=np.int64) % 4
        self._records = np.full(8, {"train": 100, "validation": 101, "test": 102}[split])
        self._samples = np.arange(8, dtype=np.int64) * 80 + 100
        generator = torch.Generator().manual_seed(120 + {"train": 0, "validation": 1, "test": 2}[split])
        self._signals = torch.randn(8, 1, 64, generator=generator)

    def __len__(self):
        return len(self._labels)

    def __getitem__(self, index):
        record = int(self._records[index])
        return (
            self._signals[index],
            torch.tensor(int(self._labels[index]), dtype=torch.long),
            {
                "record": record,
                "sample": int(self._samples[index]),
                "subject_group": f"subject_{record}",
                "label": self.class_names[int(self._labels[index])],
            },
        )

    @property
    def labels(self):
        return self._labels.copy()

    @property
    def records(self):
        return self._records.copy()


def test_synthetic_mitbih_runner_builds_test_loader_after_validation_checkpoint(
    tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    config_dir = tmp_path / "configs"
    processed_dir = tmp_path / "processed"
    results_dir = tmp_path / "results"
    config_dir.mkdir()
    processed_dir.mkdir()
    (processed_dir / "mitbih_index_strict_subject.csv").write_text(
        "record,sample,label,split,subject_group\n100,100,N,train,subject_100\n",
        encoding="utf-8",
    )

    config = {
        "protocol": "strict_subject",
        "data": {
            "mitbih": {
                "primary_classes": list(AAMI_MACRO_CLASSES),
                "sampling_rate": 360,
                "validation_records_file": "configs/val_records.txt",
                "epoch_cap_n": 100,
            }
        },
        "model": {
            "num_classes": 4,
            "d_model": 8,
            "patch_size": 8,
            "dropout": 0.0,
            "readout": "center_plus_global",
            "lstm": {"layers": 1, "hidden_per_direction": 4},
            "transformer": {
                "layers": 1,
                "heads": 2,
                "ffn_multiplier": 2,
                "attention_backend": "sdpa",
            },
            "mamba": {
                "layers": 1,
                "d_state": 2,
                "d_conv": 2,
                "expand": 1.0,
                "implementation": "fallback",
            },
            "hybrid": {
                "layers": 1,
                "d_state": 2,
                "d_conv": 2,
                "mamba_expand": 1.0,
                "attention_dim": 4,
                "attention_heads": 2,
                "local_radius": 2,
                "summary_tokens": 2,
                "summary_pool": "mean",
                "gate": "scalar",
                "implementation": "fallback",
            },
            "parameter_match_tolerance": 1.0,
            "parameter_match_hard_limit": 1.0,
        },
        "training": {
            "class_weighting": "none",
            "weight_decay": 0.0,
            "gradient_clip_norm": 1.0,
            "effective_batch_size": 4,
            "micro_batch_size": 4,
            "warmup_fraction": 0.0,
            "mixed_precision": "fp32",
            "num_workers": 0,
            "max_epochs": 1,
            "early_stopping_patience": 1,
        },
        "paths": {
            "processed_data": "processed",
            "checkpoints": "checkpoints",
            "results": "results",
        },
    }
    config_path = config_dir / "base.yaml"
    config_path.write_text(yaml.safe_dump(config, sort_keys=True), encoding="utf-8")

    events: list[str] = []
    original_trainer = Trainer

    class TrackingTrainer(original_trainer):
        def fit(self, *args, **kwargs):
            events.append("fit_start")
            result = super().fit(*args, **kwargs)
            events.append("fit_complete")
            return result

    monkeypatch.setattr(experiment, "validate_g1_data_approval", lambda *args, **kwargs: {})
    monkeypatch.setattr(experiment, "validate_training_gate_approvals", lambda *args, **kwargs: {})
    monkeypatch.setattr(experiment, "load_validation_records", lambda *_: [101])
    monkeypatch.setattr(
        experiment,
        "resolve_mitbih_splits",
        lambda *_: SimpleNamespace(
            train_records=(100,),
            validation_records=(101,),
            test_records=(102,),
        ),
    )
    monkeypatch.setattr(
        experiment,
        "MITBIHWindowDataset",
        lambda _index, _signals, split, *_args, **_kwargs: TinyBeatDataset(split, events),
    )
    monkeypatch.setattr(experiment, "Trainer", TrackingTrainer)
    monkeypatch.setattr(experiment, "get_git_commit", lambda: "synthetic_test_revision")
    monkeypatch.setattr(
        experiment,
        "get_hardware_info",
        lambda: {"python": "test", "torch": str(torch.__version__), "cuda": "unavailable", "gpu": "CPU"},
    )

    from ecgstudy.utils import sha256_file

    learning_rate_dir = config_dir
    (learning_rate_dir / "learning_rates.json").write_text(
        json.dumps({
            "git_commit": "synthetic_test_revision",
            "config_sha256": sha256_file(config_path),
            "models": {"bilstm": {"learning_rate": 0.001}},
        }),
        encoding="utf-8",
    )

    result = experiment.run_mitbih_condition(
        "configs/base.yaml",
        model_name="bilstm",
        window_seconds=0.8,
        seed=7,
        variant="full",
        experiment_tag="synthetic_order_test",
    )

    assert events == [
        "dataset_train",
        "dataset_validation",
        "fit_start",
        "fit_complete",
        "dataset_test",
    ]
    assert result["metrics"]["support"] == {"N": 2, "S": 2, "V": 2, "F": 2}
    run_id = result["run_id"]
    prediction_path = results_dir / "preds" / f"{run_id}.npz"
    metadata_path = results_dir / "metadata" / f"{run_id}.json"
    checkpoint_path = Path("checkpoints") / f"{run_id}.pt"
    history_path = results_dir / "history" / f"{run_id}.csv"
    assert prediction_path.is_file()
    assert metadata_path.is_file()
    assert checkpoint_path.is_file()
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    assert metadata["predictions_sha256"] == sha256_file(prediction_path)
    assert metadata["checkpoint_sha256"] == sha256_file(checkpoint_path)
    assert metadata["history_sha256"] == sha256_file(history_path)
