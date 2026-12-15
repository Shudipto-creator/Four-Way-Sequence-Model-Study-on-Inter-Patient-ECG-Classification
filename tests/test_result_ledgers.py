import csv

import pytest

from ecgstudy.utils import (
    EFFICIENCY_COLUMNS,
    PROBE_COLUMNS,
    RUN_COLUMNS,
    append_csv_row,
    init_result_ledgers,
)


def read_header(path):
    with path.open("r", encoding="utf-8", newline="") as handle:
        return next(csv.reader(handle))


def test_result_ledgers_use_the_central_schemas(tmp_path):
    init_result_ledgers(tmp_path)
    assert read_header(tmp_path / "runs.csv") == RUN_COLUMNS
    assert read_header(tmp_path / "efficiency.csv") == EFFICIENCY_COLUMNS
    assert read_header(tmp_path / "probe.csv") == PROBE_COLUMNS
    assert {"prec_N", "rec_N", "prec_F", "rec_F", "support_Q",
            "train_samples_per_epoch", "train_throughput_sps"}.issubset(RUN_COLUMNS)


def test_result_ledger_rejects_unknown_fields_and_schema_drift(tmp_path):
    init_result_ledgers(tmp_path)
    runs = tmp_path / "runs.csv"
    append_csv_row(runs, {"run_id": "run_001", "model": "BiLSTM"}, RUN_COLUMNS)
    with pytest.raises(ValueError, match="outside the declared schema"):
        append_csv_row(
            runs, {"run_id": "run_002", "not_registered": 1}, RUN_COLUMNS
        )
    with pytest.raises(ValueError, match="schema mismatch"):
        append_csv_row(runs, {"run_id": "run_003"}, ["run_id"])
