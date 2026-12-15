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



def test_result_ledger_schema_upgrade_preserves_data_and_creates_backup(tmp_path):
    runs = tmp_path / "runs.csv"
    with runs.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["run_id", "model", "f1_S"])
        writer.writeheader()
        writer.writerow({"run_id": "legacy_01", "model": "BiLSTM", "f1_S": "0.75"})

    init_result_ledgers(tmp_path)

    backup = tmp_path / "runs.csv.pre_schema_migration.bak"
    assert backup.is_file()
    with runs.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
        assert reader.fieldnames == RUN_COLUMNS
    assert rows[0]["run_id"] == "legacy_01"
    assert rows[0]["model"] == "BiLSTM"
    assert rows[0]["f1_S"] == "0.75"
    assert rows[0]["prec_N"] == ""
    assert rows[0]["train_throughput_sps"] == ""


def test_result_ledger_migration_refuses_unknown_columns_without_changing_source(tmp_path):
    runs = tmp_path / "runs.csv"
    original = "run_id,unrecognized\\nlegacy_01,keep_me\\n"
    runs.write_text(original, encoding="utf-8")

    with pytest.raises(ValueError, match="unrecognized columns"):
        init_result_ledgers(tmp_path)

    assert runs.read_text(encoding="utf-8") == original
    assert not (tmp_path / "runs.csv.pre_schema_migration.bak").exists()
