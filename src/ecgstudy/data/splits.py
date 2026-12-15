"""Auditable record and subject split definitions for MIT-BIH."""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

CANONICAL_DS1 = (
    101, 106, 108, 109, 112, 114, 115, 116, 118, 119, 122,
    124, 201, 203, 205, 207, 208, 209, 215, 220, 223, 230,
)
CANONICAL_DS2 = (
    100, 103, 105, 111, 113, 117, 121, 123, 200, 202, 210,
    212, 213, 214, 219, 221, 222, 228, 231, 232, 233, 234,
)
EXCLUDED_PACED_RECORDS = frozenset({102, 104, 107, 217})
SHARED_SUBJECT_GROUPS = {201: "subject_201_202", 202: "subject_201_202"}

@dataclass(frozen=True)
class MITBIHSplit:
    """Resolved record assignment with stable sorted record lists."""
    protocol: str
    train_records: tuple[int, ...]
    validation_records: tuple[int, ...]
    test_records: tuple[int, ...]
    development_records: tuple[int, ...]
    @property
    def all_records(self) -> tuple[int, ...]:
        return tuple(sorted(set(self.development_records) | set(self.test_records)))

def subject_group(record: int) -> str:
    """Map a recording to a subject group, accounting for the known twin record."""
    return SHARED_SUBJECT_GROUPS.get(int(record), f"record_{int(record):03d}")

def load_validation_records(path: str | Path) -> tuple[int, ...]:
    records: list[int] = []
    for line_number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        clean = line.split("#", 1)[0].strip()
        if not clean:
            continue
        try:
            records.append(int(clean))
        except ValueError as exc:
            raise ValueError(f"Invalid record ID at {path}:{line_number}: {clean!r}") from exc
    if len(records) != len(set(records)):
        raise ValueError("Validation record list contains duplicates")
    return tuple(records)

def resolve_mitbih_splits(protocol: str, validation_records: Iterable[int]) -> MITBIHSplit:
    """Resolve canonical record split or strict subject-disjoint split.

    In strict_subject, record 202 is moved from the conventional DS2 pool into
    development beside record 201. This removes the known subject crossing.
    """
    validation = tuple(sorted(int(r) for r in validation_records))
    if len(validation) != len(set(validation)):
        raise ValueError("Validation records contain duplicates")
    if not set(validation).issubset(CANONICAL_DS1):
        raise ValueError("Validation records must be selected from canonical DS1")
    if protocol == "canonical_record":
        development, test = set(CANONICAL_DS1), set(CANONICAL_DS2)
    elif protocol == "strict_subject":
        development, test = set(CANONICAL_DS1) | {202}, set(CANONICAL_DS2) - {202}
    else:
        raise ValueError("protocol must be 'strict_subject' or 'canonical_record'")
    if development & test:
        raise AssertionError("A record occurs in both development and test sets")
    train = development - set(validation)
    if not train or not validation or not test:
        raise ValueError("Train, validation, and test sets must all be non-empty")
    split = MITBIHSplit(
        protocol=protocol,
        train_records=tuple(sorted(train)),
        validation_records=validation,
        test_records=tuple(sorted(test)),
        development_records=tuple(sorted(development)),
    )
    assert_record_disjoint(split)
    if protocol == "strict_subject":
        assert_subject_disjoint(split)
    return split

def assert_record_disjoint(split: MITBIHSplit) -> None:
    sets = [set(split.train_records), set(split.validation_records), set(split.test_records)]
    if any(sets[i] & sets[j] for i in range(3) for j in range(i + 1, 3)):
        raise AssertionError("Record overlap across train, validation, and test")

def assert_subject_disjoint(split: MITBIHSplit) -> None:
    sets = [
        {subject_group(r) for r in records}
        for records in (split.train_records, split.validation_records, split.test_records)
    ]
    for i in range(3):
        for j in range(i + 1, 3):
            overlap = sets[i] & sets[j]
            if overlap:
                raise AssertionError(f"Subject overlap across splits: {sorted(overlap)}")

def split_name_by_record(split: MITBIHSplit) -> dict[int, str]:
    result: dict[int, str] = {}
    for name, records in (
        ("train", split.train_records),
        ("validation", split.validation_records),
        ("test", split.test_records),
    ):
        for record in records:
            if record in result:
                raise AssertionError(f"Record {record} assigned more than once")
            result[record] = name
    return result
