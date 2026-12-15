"""Download public PhysioNet datasets without committing derived data."""
from __future__ import annotations
from pathlib import Path
from typing import Iterable

MITBIH_DATABASE = "mitdb"
PTBXL_DATABASE = "ptb-xl/1.0.3"

def _download(database: str, destination: str | Path, records: Iterable[str] | None = None) -> Path:
    try:
        import wfdb
    except ImportError as exc:
        raise RuntimeError("wfdb is required. Install the project dependencies first.") from exc
    target = Path(destination).expanduser().resolve()
    target.mkdir(parents=True, exist_ok=True)
    kwargs = {"db_dir": database, "dl_dir": str(target)}
    if records is not None:
        kwargs["records"] = list(records)
    wfdb.dl_database(**kwargs)
    return target

def download_mitbih(destination: str | Path, records: Iterable[int] | None = None) -> Path:
    """Download MIT-BIH records and annotations from PhysioNet."""
    names = None if records is None else [f"{int(record):03d}" for record in records]
    return _download(MITBIH_DATABASE, destination, names)

def download_ptbxl(destination: str | Path) -> Path:
    """Download PTB-XL release 1.0.3; verify release and size on PhysioNet."""
    return _download(PTBXL_DATABASE, destination)
