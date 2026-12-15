"""AAMI beat grouping and PTB-XL diagnostic superclass aggregation."""
from __future__ import annotations
import ast
from collections.abc import Mapping
from typing import Any
import numpy as np
import pandas as pd

AAMI_CLASSES = ("N", "S", "V", "F", "Q")
AAMI_MACRO_CLASSES = ("N", "S", "V", "F")
AAMI_SYMBOL_GROUPS: dict[str, tuple[str, ...]] = {
    "N": ("N", "L", "R", "e", "j"),
    "S": ("A", "a", "J", "S"),
    "V": ("V", "E"),
    "F": ("F",),
    "Q": ("/", "f", "Q"),
}
BEAT_SYMBOL_TO_AAMI = {
    symbol: label for label, symbols in AAMI_SYMBOL_GROUPS.items() for symbol in symbols
}
PTBXL_SUPERCLASSES = ("NORM", "MI", "STTC", "CD", "HYP")

def aami_label(symbol: str) -> str | None:
    """Return the AAMI superclass for a beat symbol, or None for non-target annotations."""
    return BEAT_SYMBOL_TO_AAMI.get(str(symbol))

def parse_scp_codes(value: Any) -> dict[str, float]:
    """Safely parse PTB-XL scp_codes from a mapping or CSV string."""
    if isinstance(value, Mapping):
        raw = dict(value)
    elif isinstance(value, str):
        try:
            raw = ast.literal_eval(value)
        except (SyntaxError, ValueError) as exc:
            raise ValueError(f"Invalid scp_codes literal: {value[:120]!r}") from exc
    else:
        raise TypeError(f"Unsupported scp_codes value: {type(value).__name__}")
    if not isinstance(raw, dict):
        raise ValueError("scp_codes must decode to a dictionary")
    parsed: dict[str, float] = {}
    for code, likelihood in raw.items():
        try:
            score = float(likelihood)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid likelihood for SCP code {code!r}") from exc
        if not np.isfinite(score):
            raise ValueError(f"Non-finite likelihood for SCP code {code!r}")
        parsed[str(code)] = score
    return parsed

def ptbxl_superclass_targets(
    scp_codes: Any, statements: pd.DataFrame, likelihood_threshold: float = 0.0
) -> np.ndarray:
    """Build a five-element multi-hot diagnostic superclass target."""
    if "diagnostic_class" not in statements.columns:
        raise ValueError("scp_statements.csv must contain diagnostic_class")
    codes = parse_scp_codes(scp_codes)
    target = np.zeros(len(PTBXL_SUPERCLASSES), dtype=np.float32)
    class_to_index = {name: i for i, name in enumerate(PTBXL_SUPERCLASSES)}
    for code, likelihood in codes.items():
        if likelihood < likelihood_threshold or code not in statements.index:
            continue
        diagnostic_class = statements.loc[code, "diagnostic_class"]
        if isinstance(diagnostic_class, pd.Series):
            diagnostic_class = diagnostic_class.iloc[0]
        if pd.isna(diagnostic_class):
            continue
        name = str(diagnostic_class).strip()
        if name in class_to_index:
            target[class_to_index[name]] = 1.0
    return target

def validate_aami_label_map() -> None:
    """Fail if the hand-maintained AAMI mapping contains duplicates or gaps."""
    flattened = [symbol for group in AAMI_SYMBOL_GROUPS.values() for symbol in group]
    if len(flattened) != len(set(flattened)):
        raise AssertionError("AAMI annotation symbol appears in more than one class")
    if set(flattened) != set(BEAT_SYMBOL_TO_AAMI):
        raise AssertionError("AAMI symbol lookup is incomplete")
