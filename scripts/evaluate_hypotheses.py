"""Evaluate the pre-registered hypotheses from stored statistical outputs."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from ecgstudy.utils import get_git_commit, load_yaml, utc_timestamp, validate_artifact_revision




CONFIRMATORY_HYPOTHESIS_FAMILIES = ("H1", "H2", "H4", "H5a", "H5b", "H5c")


def validate_confirmatory_multiplicity_config(evaluation: dict) -> dict:
    """Fail closed unless the six claim families use the registered Bonferroni design."""
    families = tuple(str(value) for value in evaluation.get(
        "confirmatory_hypothesis_families", ()
    ))
    if families != CONFIRMATORY_HYPOTHESIS_FAMILIES:
        raise ValueError(
            "Confirmatory hypothesis family must be exactly "
            f"{CONFIRMATORY_HYPOTHESIS_FAMILIES}, received {families}."
        )
    alpha = float(evaluation.get("confirmatory_familywise_alpha", float("nan")))
    confidence = float(evaluation.get("confirmatory_confidence_level", float("nan")))
    resamples = evaluation.get("confirmatory_bootstrap_resamples")
    if not np.isfinite(alpha) or not 0.0 < alpha < 1.0:
        raise ValueError("Confirmatory familywise alpha must lie strictly between zero and one.")
    expected_confidence = 1.0 - alpha / len(families)
    if not np.isfinite(confidence) or not np.isclose(
        confidence, expected_confidence, rtol=0.0, atol=1e-12
    ):
        raise ValueError(
            "Confirmatory confidence level must equal one minus familywise alpha "
            "divided by the number of registered claim families."
        )
    if (
        isinstance(resamples, bool)
        or not isinstance(resamples, int)
        or resamples < 20000
    ):
        raise ValueError("Confirmatory bootstrap analysis requires at least 20,000 resamples.")
    return {
        "families": families,
        "familywise_alpha": alpha,
        "confidence_level": confidence,
        "bootstrap_resamples": resamples,
        "method": "Bonferroni familywise confidence intervals across six composite claim families",
    }


def slope_diagnostic_verdict(checks: list[dict], hypothesis: str) -> tuple[str, str]:
    """Report finite range slopes as engineering diagnostics, not inferential tests."""
    available = [item for item in checks if int(item.get("n", 0)) > 0]
    if not available:
        return "not_evaluated", "No completed finite range slope measurements are available."
    passed = sum(bool(item.get("pass")) for item in available)
    details = "; ".join(
        f"{item.get('label', 'slope criterion')}: {item.get('values', [])}, "
        f"{'within' if item.get('pass') else 'outside'} registered engineering range"
        for item in available
    )
    return (
        "descriptive_only",
        f"{hypothesis} is a descriptive engineering diagnostic only. The current "
        "finite range slope fits have no bootstrap uncertainty interval, so these "
        "values cannot confirm or reject a statistical scaling hypothesis. "
        f"{passed}/{len(checks)} registered slope criteria are within their engineering range. "
        f"Details: {details}",
    )


def h5d_slope_diagnostic_verdict(differences: list[dict]) -> tuple[str, str]:
    if not differences:
        return "not_evaluated", "No matched Mamba and hybrid slope measurements are available."
    passed = sum(
        float(item["absolute_slope_difference"]) <= 0.25
        for item in differences
    )
    return (
        "descriptive_only",
        "H5(d) is a descriptive engineering comparison only. The slope estimates "
        "have no sampling uncertainty interval and cannot confirm or reject "
        "inferential equivalence. "
        f"{passed}/{len(differences)} matched finite range slope differences are within 0.25. "
        f"Details: {differences}",
    )



def read_csv(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path) if path.is_file() else pd.DataFrame()
    validate_artifact_revision(frame, f"statistical artifact {path.name}")
    return frame


def family(value: str) -> str:
    name = str(value).lower()
    if "hybrid" in name:
        return "hybrid"
    if "transformer" in name:
        return "transformer"
    if "mamba" in name:
        return "mamba"
    if "lstm" in name:
        return "bilstm"
    return name


def verdict(status: str, evidence: str, hypothesis: str, title: str) -> dict:
    return {
        "hypothesis": hypothesis,
        "claim": title,
        "verdict": status,
        "evidence": evidence,
        "evaluated_at_utc": utc_timestamp(),
        "git_commit": get_git_commit(),
    }


def h5c_noninferiority_verdict(
    crossed: pd.DataFrame,
    expected_seed_ids: tuple[int, ...] | list[int],
    margin: float = 0.01,
    expected_confidence: float = 0.9916666666666667,
    minimum_resamples: int = 20000,
) -> tuple[str, str]:
    """Apply H5(c) to strict-subject crossed patient and training-seed intervals."""
    expected = {int(value) for value in expected_seed_ids}
    if not expected or len(expected) != len(expected_seed_ids):
        raise ValueError("Expected seed IDs must be a non-empty unique sequence.")
    if not np.isfinite(margin) or margin <= 0:
        raise ValueError("The non-inferiority margin must be finite and positive.")
    if not 0.0 < expected_confidence < 1.0:
        raise ValueError("Expected confidence must lie strictly between zero and one.")
    if minimum_resamples < 1:
        raise ValueError("Minimum bootstrap resamples must be positive.")
    if crossed.empty:
        return "not_evaluated", "No crossed patient and training-seed bootstrap results are available."

    required = {
        "protocol", "window_s", "model_a", "model_b", "variant_a", "variant_b",
        "difference", "ci_low", "ci_high", "n_groups", "seed_ids", "n_seeds",
        "interval_type", "confidence", "n_resamples",
    }
    missing = required - set(crossed.columns)
    if missing:
        raise ValueError(
            f"Crossed bootstrap results are missing fields: {sorted(missing)}"
        )

    data = crossed.loc[
        (crossed["protocol"].astype(str) == "strict_subject")
        & (pd.to_numeric(crossed["window_s"], errors="coerce") == 12.0)
    ].copy()
    data["family_a"] = data["model_a"].map(family)
    data["family_b"] = data["model_b"].map(family)
    selected = data.loc[
        (
            (data["family_a"] == "hybrid")
            & (data["family_b"] == "mamba")
            & (data["variant_a"].astype(str) == "full")
            & (data["variant_b"].astype(str) == "full")
        )
        | (
            (data["family_a"] == "mamba")
            & (data["family_b"] == "hybrid")
            & (data["variant_a"].astype(str) == "full")
            & (data["variant_b"].astype(str) == "full")
        )
    ].copy()
    if selected.empty:
        return (
            "not_evaluated",
            "No strict-subject 12 second full hybrid versus Mamba crossed bootstrap interval is available.",
        )
    if len(selected) != 1:
        return (
            "not_evaluated",
            "Expected exactly one strict-subject 12 second full hybrid versus Mamba comparison; "
            f"found {len(selected)} candidate rows.",
        )

    expected_interval = "paired crossed patient and training-seed percentile bootstrap"
    if not selected["interval_type"].astype(str).eq(expected_interval).all():
        return (
            "not_evaluated",
            "H5(c) requires the paired crossed patient and training-seed percentile bootstrap, "
            "not a patient-only interval.",
        )
    confidences = pd.to_numeric(selected["confidence"], errors="coerce")
    resamples = pd.to_numeric(selected["n_resamples"], errors="coerce")
    if not np.isfinite(confidences.to_numpy(dtype=float)).all() or not np.isclose(
        confidences.to_numpy(dtype=float), expected_confidence
    ).all():
        return (
            "not_evaluated",
            f"H5(c) requires the registered {expected_confidence:.3f} confidence level.",
        )
    if not np.isfinite(resamples.to_numpy(dtype=float)).all() or not (
        resamples >= minimum_resamples
    ).all():
        return (
            "not_evaluated",
            f"H5(c) requires at least {minimum_resamples} crossed bootstrap resamples.",
        )

    def parse_seed_ids(value) -> tuple[list[int], set[int]]:
        try:
            parsed = [
                int(item.strip())
                for item in str(value).split(",")
                if item.strip()
            ]
            return parsed, set(parsed)
        except (TypeError, ValueError):
            return [], set()

    parsed_seed_ids = [
        parse_seed_ids(value) for value in selected["seed_ids"].tolist()
    ]
    observed_seed_sets = [seed_set for _, seed_set in parsed_seed_ids]
    seed_lists_are_unique = all(
        len(values) == len(set(values)) for values, _ in parsed_seed_ids
    )
    recorded_counts = pd.to_numeric(selected["n_seeds"], errors="coerce")
    complete_seed_coverage = (
        seed_lists_are_unique
        and all(seed_set == expected for seed_set in observed_seed_sets)
        and bool(recorded_counts.eq(len(expected)).all())
    )
    if not complete_seed_coverage:
        observed = [values for values, _ in parsed_seed_ids]
        return (
            "inconclusive",
            f"H5(c) needs every registered training seed exactly once: {sorted(expected)}. "
            f"Observed seed lists: {observed}. Reduced seed tiers are exploratory and "
            "cannot confirm non-inferiority.",
        )

    selected["hybrid_ci_low"] = np.where(
        selected["family_a"] == "hybrid",
        pd.to_numeric(selected["ci_low"], errors="coerce"),
        -pd.to_numeric(selected["ci_high"], errors="coerce"),
    )
    selected["hybrid_ci_high"] = np.where(
        selected["family_a"] == "hybrid",
        pd.to_numeric(selected["ci_high"], errors="coerce"),
        -pd.to_numeric(selected["ci_low"], errors="coerce"),
    )
    selected["hybrid_minus_mamba"] = np.where(
        selected["family_a"] == "hybrid",
        pd.to_numeric(selected["difference"], errors="coerce"),
        -pd.to_numeric(selected["difference"], errors="coerce"),
    )
    numeric_columns = [
        "difference", "ci_low", "ci_high", "n_groups", "n_seeds",
        "n_resamples", "confidence",
    ]
    numeric_values = selected[numeric_columns].apply(pd.to_numeric, errors="coerce")
    if not np.isfinite(numeric_values.to_numpy(dtype=float)).all():
        return "not_evaluated", "Crossed bootstrap metadata or interval values are non-finite."
    if (numeric_values["n_groups"] < 2).any():
        return "not_evaluated", "H5(c) requires at least two independent patient clusters."
    if (numeric_values["ci_low"] > numeric_values["ci_high"]).any():
        return "not_evaluated", "Crossed bootstrap confidence bounds are reversed."
    if (
        (numeric_values["ci_low"] < -1.0).any()
        or (numeric_values["ci_high"] > 1.0).any()
        or (numeric_values["difference"] < -1.0).any()
        or (numeric_values["difference"] > 1.0).any()
    ):
        return "not_evaluated", "Macro-F1 difference or interval bounds fall outside [-1, 1]."
    bounds = selected[["hybrid_ci_low", "hybrid_ci_high"]].to_numpy(dtype=float)
    if not np.isfinite(bounds).all() or (bounds[:, 0] > bounds[:, 1]).any():
        return "not_evaluated", "Oriented crossed bootstrap confidence bounds are invalid."

    if selected["hybrid_ci_low"].gt(-margin).all():
        status = "confirmed"
    elif selected["hybrid_ci_high"].lt(-margin).any():
        status = "rejected"
    else:
        status = "inconclusive"

    evidence = (
        f"Strict-subject, 12 second paired crossed patient and training-seed bootstrap. "
        f"The pre-registered absolute macro-F1 margin is {margin:.3f}. "
        "Non-inferiority requires every hybrid-minus-Mamba lower confidence bound "
        "to be strictly greater than the negative margin. "
        + str(selected[
            ["hybrid_minus_mamba", "hybrid_ci_low", "hybrid_ci_high", "seed_ids", "n_seeds"]
        ].to_dict("records"))
    )
    return status, evidence


def h5a_noninferiority_verdict(
    probe: pd.DataFrame,
    expected_seed_ids: tuple[int, ...] | list[int],
    expected_distances: tuple[int, ...] | list[int],
    margin: float = 0.05,
    expected_confidence: float = 0.9916666666666667,
    minimum_resamples: int = 20000,
) -> tuple[str, str]:
    """Evaluate full Hybrid versus Transformer non-inferiority at every probe distance."""
    expected_seeds = {int(value) for value in expected_seed_ids}
    expected_distance_list = [int(value) for value in expected_distances]
    expected_distance_set = set(expected_distance_list)
    if (
        not expected_seeds
        or len(expected_seeds) != len(expected_seed_ids)
        or not expected_distance_list
        or len(expected_distance_set) != len(expected_distance_list)
        or any(value <= 0 for value in expected_distance_list)
    ):
        raise ValueError("Expected seeds and probe distances must be non-empty and unique.")
    if not np.isfinite(margin) or not 0.0 < margin <= 1.0:
        raise ValueError("The non-inferiority margin must be finite and in (0, 1].")
    if not 0.0 < expected_confidence < 1.0:
        raise ValueError("Expected confidence must lie strictly between zero and one.")
    if minimum_resamples < 1:
        raise ValueError("Minimum bootstrap resamples must be positive.")
    if probe.empty:
        return "not_evaluated", "No paired probe comparisons are available."

    required = {
        "protocol", "d_beats", "model_a", "variant_a", "model_b", "variant_b",
        "difference", "ci_low", "ci_high", "seed_ids", "n_seeds",
        "n_key_groups", "n_filler_groups", "n_resamples", "confidence",
        "interval_type",
    }
    missing = required - set(probe.columns)
    if missing:
        raise ValueError(
            f"Probe comparison table is missing fields: {sorted(missing)}"
        )

    full = probe.loc[
        (probe["protocol"].astype(str) == "strict_subject")
        & (probe["model_a"].astype(str) == "hybrid")
        & (probe["variant_a"].astype(str) == "full")
        & (probe["model_b"].astype(str) == "transformer")
        & (probe["variant_b"].astype(str) == "full")
    ].copy()
    if full.empty:
        return (
            "not_evaluated",
            "No strict-subject full Hybrid versus full Transformer probe comparison is available.",
        )

    full["d_beats"] = pd.to_numeric(full["d_beats"], errors="coerce")
    selected = full.loc[full["d_beats"].isin(expected_distance_set)].copy()
    if selected["d_beats"].duplicated().any():
        return (
            "not_evaluated",
            "H5(a) requires exactly one full Hybrid versus full Transformer interval per registered distance.",
        )
    observed_distances = {
        int(value) for value in selected["d_beats"].dropna().tolist()
    }
    missing_distances = sorted(expected_distance_set - observed_distances)
    if missing_distances:
        return (
            "inconclusive",
            f"H5(a) requires every registered probe distance {sorted(expected_distance_set)}. "
            f"Missing distances: {missing_distances}. Reduced distance tiers are exploratory.",
        )
    selected = selected.sort_values("d_beats")
    if len(selected) != len(expected_distance_set):
        return "not_evaluated", "H5(a) has duplicate or ambiguous registered distance rows."

    expected_interval = "paired crossed dyadic-patient and training-seed percentile bootstrap"
    if not selected["interval_type"].astype(str).eq(expected_interval).all():
        return (
            "not_evaluated",
            "H5(a) requires paired crossed dyadic-patient and training-seed percentile bootstrap intervals.",
        )

    def parse_seed_ids(value) -> tuple[list[int], set[int]]:
        try:
            parsed = [
                int(item.strip())
                for item in str(value).split(",")
                if item.strip()
            ]
            return parsed, set(parsed)
        except (TypeError, ValueError):
            return [], set()

    parsed_seed_ids = [
        parse_seed_ids(value) for value in selected["seed_ids"].tolist()
    ]
    observed_seed_sets = [seed_set for _, seed_set in parsed_seed_ids]
    unique_seed_lists = all(
        len(values) == len(set(values)) for values, _ in parsed_seed_ids
    )
    recorded_seed_counts = pd.to_numeric(selected["n_seeds"], errors="coerce")
    if not (
        unique_seed_lists
        and all(seed_set == expected_seeds for seed_set in observed_seed_sets)
        and recorded_seed_counts.eq(len(expected_seeds)).all()
    ):
        observed = [values for values, _ in parsed_seed_ids]
        return (
            "inconclusive",
            f"H5(a) requires every pre-registered training seed exactly once: "
            f"{sorted(expected_seeds)}. Observed seed lists: {observed}. "
            "Reduced seed tiers are exploratory and cannot confirm non-inferiority.",
        )

    confidence = pd.to_numeric(selected["confidence"], errors="coerce")
    resamples = pd.to_numeric(selected["n_resamples"], errors="coerce")
    if not np.isfinite(confidence.to_numpy(dtype=float)).all() or not np.isclose(
        confidence.to_numpy(dtype=float), expected_confidence
    ).all():
        return (
            "not_evaluated",
            f"H5(a) requires the registered {expected_confidence:.3f} confidence level.",
        )
    if not np.isfinite(resamples.to_numpy(dtype=float)).all() or not (
        resamples >= minimum_resamples
    ).all():
        return (
            "not_evaluated",
            f"H5(a) requires at least {minimum_resamples} crossed bootstrap resamples.",
        )

    numeric_columns = [
        "difference", "ci_low", "ci_high", "n_key_groups", "n_filler_groups",
    ]
    numeric = selected[numeric_columns].apply(pd.to_numeric, errors="coerce")
    if not np.isfinite(numeric.to_numpy(dtype=float)).all():
        return "not_evaluated", "H5(a) contains missing or non-finite interval metadata."
    if (numeric["n_key_groups"] < 2).any() or (numeric["n_filler_groups"] < 2).any():
        return (
            "not_evaluated",
            "H5(a) requires at least two independent KEY and two filler donor patients.",
        )
    if (numeric["ci_low"] > numeric["ci_high"]).any():
        return "not_evaluated", "H5(a) contains reversed confidence interval bounds."
    if (
        (numeric["ci_low"] < -1.0).any()
        or (numeric["ci_high"] > 1.0).any()
        or (numeric["difference"] < -1.0).any()
        or (numeric["difference"] > 1.0).any()
    ):
        return "not_evaluated", "Probe accuracy differences or bounds fall outside [-1, 1]."

    lower_clears_margin = numeric["ci_low"].gt(-margin)
    upper_below_margin = numeric["ci_high"].lt(-margin)
    if lower_clears_margin.all():
        status = "confirmed"
    elif upper_below_margin.any():
        status = "rejected"
    else:
        status = "inconclusive"

    rows = [
        {
            "distance": int(row.d_beats),
            "difference": float(row.difference),
            "ci_low": float(row.ci_low),
            "ci_high": float(row.ci_high),
        }
        for row in selected.itertuples(index=False)
    ]
    evidence = (
        f"Strict-subject full Hybrid minus full Transformer paired crossed dyadic-patient "
        f"and training-seed bootstrap at all registered distances {sorted(expected_distance_set)}. "
        f"The absolute accuracy non-inferiority margin is {margin:.3f}. This reuses the "
        "pre-registered five percentage point tolerance in H4 for the same synthetic probe "
        "accuracy measure; it is a benchmark tolerance, not a clinical threshold. "
        f"Non-inferiority requires every lower 95 percent confidence bound to be strictly "
        f"greater than {-margin:.3f}. Results: {rows}. "
        "An interval containing zero can support non-inferiority only when its lower bound "
        "also clears the negative margin."
    )
    return status, evidence



def result_rows():
    return []


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default="results")
    parser.add_argument("--config", default="configs/base.yaml")
    args = parser.parse_args()
    config = load_yaml(args.config)
    evaluation_cfg = config.get("evaluation", {})
    multiplicity = validate_confirmatory_multiplicity_config(evaluation_cfg)
    expected_seed_ids = tuple(int(value) for value in config.get("seeds", ()))
    if not expected_seed_ids or len(expected_seed_ids) != len(set(expected_seed_ids)):
        raise ValueError("The configuration must register unique training seed IDs.")
    probe_config = config.get("probe", {})
    expected_probe_distances = [
        int(value) for value in probe_config.get("distances_beats", ())
    ]
    unseen_distance = probe_config.get("unseen_distance_beats")
    if unseen_distance is not None:
        expected_probe_distances.append(int(unseen_distance))
    if (
        not expected_probe_distances
        or len(expected_probe_distances) != len(set(expected_probe_distances))
        or any(value <= 0 for value in expected_probe_distances)
    ):
        raise ValueError("The configuration must register unique positive probe distances.")
    root = Path(args.results)
    stats = root / "statistics"
    stats.mkdir(parents=True, exist_ok=True)
    rows = []

    # H1: 3-second context gain and whether S gains most.
    context = read_csv(stats / "context_gain_seed_averaged.csv")
    class_gain = read_csv(stats / "context_class_gain_seed_averaged.csv")
    if context.empty or class_gain.empty:
        rows.append(verdict(
            "not_evaluated",
            "Missing seed averaged patient cluster intervals for context gain.",
            "H1", "Context gain from 0.8 seconds to 3 seconds",
        ))
    else:
        primary = context.loc[
            (context["protocol"].astype(str) == "strict_subject")
            & (context["short_window_s"] == 0.8)
            & (context["long_window_s"] == 3.0)
        ].copy()
        class_primary = class_gain.loc[
            (class_gain["protocol"].astype(str) == "strict_subject")
            & (class_gain["short_window_s"] == 0.8)
            & (class_gain["long_window_s"] == 3.0)
        ].copy()
        expected_models = {"bilstm", "transformer", "mamba", "hybrid"}
        primary["family"] = primary["model"].map(family)
        class_primary["family"] = class_primary["model"].map(family)
        present = set(primary["family"])
        complete = expected_models.issubset(present)
        positive = primary.loc[primary["ci_low"] > 0, "family"].nunique()
        largest_s = 0
        for model_name, group in class_primary.groupby("family"):
            gains = group.set_index("class")["difference"].to_dict()
            if {"S", "V", "F"}.issubset(gains) and gains["S"] > max(gains["V"], gains["F"]):
                largest_s += 1
        all_positive = complete and positive == len(expected_models)
        all_s_largest = complete and largest_s == len(expected_models)
        no_positive = complete and positive == 0
        if not complete or primary.empty or class_primary.empty:
            status = "not_evaluated"
        elif all_positive and all_s_largest:
            status = "confirmed"
        elif no_positive:
            status = "rejected"
        else:
            status = "partly_confirmed"
        rows.append(verdict(
            status,
            f"Positive 95% cluster intervals: {positive}/4 model families. "
            f"S class had the largest mean F1 gain in {largest_s}/4 families. "
            "Only strict-subject results, matched seeds, and patient groups are used.",
            "H1", "For every model, longer context improves macro F1 and S gains most",
        ))

    # H2: Mamba minus Transformer gap across duration.
    paired = read_csv(stats / "paired_patient_bootstrap_seed_averaged.csv")
    if paired.empty:
        rows.append(verdict(
            "not_evaluated", "No seed averaged paired model comparisons are available.",
            "H2", "Mamba versus Transformer gap is non-decreasing with context",
        ))
    else:
        h2 = paired.copy()
        h2["family_a"] = h2["model_a"].map(family)
        h2["family_b"] = h2["model_b"].map(family)
        selected = h2.loc[
            (h2["protocol"].astype(str) == "strict_subject")
            & (
                ((h2["family_a"] == "mamba") & (h2["family_b"] == "transformer"))
                | ((h2["family_a"] == "transformer") & (h2["family_b"] == "mamba"))
            )
        ].copy()
        if (
            selected.empty
            or not {0.8, 12.0}.issubset(set(selected["window_s"].astype(float)))
            or selected["window_s"].nunique() < 3
        ):
            rows.append(verdict(
                "not_evaluated",
                "Matched 12 second Mamba and Transformer runs are not available.",
                "H2", "Mamba versus Transformer gap is non-decreasing with context",
            ))
        else:
            selected["mamba_minus_transformer"] = np.where(
                selected["family_a"] == "mamba",
                selected["difference"],
                -selected["difference"],
            )
            selected["oriented_ci_low"] = np.where(
                selected["family_a"] == "mamba",
                selected["ci_low"],
                -selected["ci_high"],
            )
            selected["oriented_ci_high"] = np.where(
                selected["family_a"] == "mamba",
                selected["ci_high"],
                -selected["ci_low"],
            )
            selected = selected.sort_values("window_s")
            gaps = selected["mamba_minus_transformer"].to_numpy(dtype=float)
            non_decreasing = bool(np.all(np.diff(gaps) >= -1e-12))
            at_12 = selected.loc[selected["window_s"] == 12.0].iloc[-1]
            significant_12 = (
                float(at_12["oriented_ci_low"]) > 0
                or float(at_12["oriented_ci_high"]) < 0
            )
            status = (
                "confirmed" if non_decreasing and significant_12
                else "partly_confirmed" if non_decreasing
                else "rejected"
            )
            rows.append(verdict(
                status,
                f"Mamba minus Transformer gaps by window: "
                f"{dict(zip(selected['window_s'].tolist(), gaps.tolist()))}. "
                f"12 second 95% CI: [{at_12['oriented_ci_low']:.4f}, "
                f"{at_12['oriented_ci_high']:.4f}].",
                "H2", "Mamba versus Transformer gap is non-decreasing with context",
            ))

    # H3: registered scaling exponents.
    slopes = read_csv(stats / "scaling_law_fits.csv")
    if slopes.empty:
        rows.append(verdict(
            "not_evaluated", "No completed three-length scaling fits are available.",
            "H3", "Naive attention is quadratic while Mamba, hybrid and fused attention scale near linearly",
        ))
    else:
        slopes = slopes.copy()
        slopes["family"] = slopes["model"].map(family)
        checks = []
        def check(model_mask, measurement, low, high, label, expected):
            values = slopes.loc[
                model_mask & (slopes["measurement"] == measurement), "slope"
            ].dropna()
            checks.append({
                "label": label,
                "measurement": measurement,
                "n": int(len(values)),
                "pass": bool(len(values) >= expected and values.between(low, high).all()),
                "values": values.tolist(),
            })
        naive = slopes["attn_backend"].astype(str).str.lower() == "naive"
        sdpa = slopes["attn_backend"].astype(str).str.lower().isin(["sdpa", "fused"])
        check((slopes["family"] == "transformer") & naive, "latency_ms_median", 1.6, 2.2, "Transformer naive latency", 1)
        check(slopes["family"].isin(["mamba", "hybrid"]), "latency_ms_median", 0.8, 1.2, "Mamba and hybrid latency", 2)
        check((slopes["family"] == "transformer") & naive, "peak_mem_mb", 1.6, 2.2, "Transformer naive memory", 1)
        check(
            slopes["family"].isin(["mamba", "hybrid", "bilstm"])
            | ((slopes["family"] == "transformer") & sdpa),
            "peak_mem_mb", 0.8, 1.2, "Linear memory families", 4,
        )
        status, evidence = slope_diagnostic_verdict(checks, "H3")
        rows.append(verdict(
            status,
            evidence,
            "H3", "Registered sequence scaling exponents",
        ))

    # H4: Transformer versus Mamba recall at short and long distances.
    probe = read_csv(stats / "probe_pairwise_accuracy.csv")
    if probe.empty:
        rows.append(verdict(
            "not_evaluated", "No paired subject clustered probe comparisons are available.",
            "H4", "Transformer is stronger at long recall distances and similar at short distances",
        ))
    else:
        h4 = probe.loc[
            (probe["model_a"] == "transformer") & (probe["model_b"] == "mamba")
            & (probe["variant_a"] == "full") & (probe["variant_b"] == "full")
        ].copy()
        near = h4.loc[h4["d_beats"] <= 8]
        far = h4.loc[h4["d_beats"] >= 128]
        if near.empty or far.empty:
            status = "not_evaluated"
            evidence = "Probe results do not cover both d<=8 and d>=128."
        else:
            near_pass = bool(
                (near["ci_low"] >= -0.05).all()
                and (near["ci_high"] <= 0.05).all()
            )
            far_pass = bool((far["ci_low"] > 0).all())
            if near_pass and far_pass:
                status = "confirmed"
            elif (
                not far_pass
                and (far["ci_high"] < 0).any()
            ):
                status = "rejected"
            else:
                status = "partly_confirmed"
            evidence = (
                f"Near-distance CIs: {near[['d_beats','difference','ci_low','ci_high']].to_dict('records')}. "
                f"Far-distance CIs: {far[['d_beats','difference','ci_low','ci_high']].to_dict('records')}."
            )
        rows.append(verdict(
            status, evidence, "H4",
            "Transformer recall advantage at long distances with parity at short distances",
        ))

    # H5(a) and H5(b): paired probe ablations.
    if probe.empty:
        for hypothesis, title in (
            ("H5a", "At every registered distance, full Hybrid accuracy is non-inferior to full Transformer within 0.05"),
            ("H5b", "Local only hybrid does not beat Mamba on long-distance recall"),
        ):
            rows.append(verdict(
                "not_evaluated",
                "No paired crossed dyadic-patient and training-seed probe comparisons are available.",
                hypothesis,
                title,
            ))
    else:
        status, evidence = h5a_noninferiority_verdict(
            probe,
            expected_seed_ids,
            expected_probe_distances,
            margin=0.05,
            expected_confidence=multiplicity["confidence_level"],
            minimum_resamples=multiplicity["bootstrap_resamples"],
        )
        rows.append(verdict(
            status, evidence, "H5a",
            "At every registered distance, full Hybrid accuracy is non-inferior to full Transformer within 0.05",
        ))

        local = probe.loc[
            (probe["model_a"] == "hybrid") & (probe["variant_a"] == "local_only")
            & (probe["model_b"] == "mamba") & (probe["variant_b"] == "full")
            & (probe["d_beats"] >= 128)
        ]
        if local.empty:
            status, evidence = "not_evaluated", "No long-distance local-only hybrid versus Mamba comparisons."
        else:
            violations = local.loc[local["ci_low"] > 0]
            all_below_zero = bool((local["ci_high"] < 0).all())
            if not violations.empty:
                status = "rejected"
            elif all_below_zero:
                status = "confirmed"
            else:
                status = "inconclusive"
            evidence = (
                f"Long distances where local-only significantly beats Mamba: "
                f"{violations['d_beats'].astype(int).tolist()}. "
                f"Distances where the interval is entirely below zero: "
                f"{local.loc[local['ci_high'] < 0, 'd_beats'].astype(int).tolist()}. "
                "Intervals overlapping zero do not establish absence of a local-only advantage. "
                f"All paired intervals: {local[['d_beats','difference','ci_low','ci_high']].to_dict('records')}."
            )
        rows.append(verdict(
            status, evidence, "H5b",
            "Local only hybrid does not beat Mamba on long-distance recall",
        ))

    # H5(c): the registered margin is evaluated only on strict-subject crossed
    # patient and training-seed intervals and the complete pre-registered seed set.
    crossed = read_csv(stats / "paired_crossed_patient_seed_bootstrap.csv")
    evaluation_cfg = config.get("evaluation", {})
    status, evidence = h5c_noninferiority_verdict(
        crossed,
        expected_seed_ids,
        margin=0.01,
        expected_confidence=multiplicity["confidence_level"],
        minimum_resamples=multiplicity["bootstrap_resamples"],
    )
    rows.append(verdict(
        status, evidence, "H5c",
        "At 12 seconds, strict-subject hybrid macro F1 is not worse than Mamba by more than 0.01",
    ))

    # H5(d): compare slopes only within the same GPU, batch size and Mamba implementation.
    if slopes.empty:
        status, evidence = "not_evaluated", "No completed scaling slope fits are available."
    else:
        relevant = slopes.copy()
        relevant["family"] = relevant["model"].map(family)
        match_fields = ["gpu", "batch", "mamba_impl"]
        differences = []
        for keys, group in relevant.groupby(match_fields, dropna=False):
            mamba = group.loc[group["family"] == "mamba"]
            hybrid = group.loc[group["family"] == "hybrid"]
            for measurement in ("latency_ms_median", "peak_mem_mb"):
                m_values = mamba.loc[mamba["measurement"] == measurement, "slope"]
                h_values = hybrid.loc[hybrid["measurement"] == measurement, "slope"]
                if m_values.empty or h_values.empty:
                    continue
                differences.append({
                    "gpu": keys[0],
                    "batch": keys[1],
                    "mamba_impl": keys[2],
                    "measurement": measurement,
                    "absolute_slope_difference": abs(
                        float(m_values.iloc[0]) - float(h_values.iloc[0])
                    ),
                })
        available_measurements = {
            item["measurement"] for item in differences
        }
        if available_measurements != {"latency_ms_median", "peak_mem_mb"}:
            status, evidence = (
                "not_evaluated",
                "Matched Mamba and hybrid latency and memory slopes on the same hardware are required.",
            )
        else:
            status, evidence = h5d_slope_diagnostic_verdict(differences)
    rows.append(verdict(
        status, evidence, "H5d",
        "Hybrid latency and memory slopes are within 0.25 of Mamba slopes",
    ))

    output = pd.DataFrame(rows)
    output["confirmatory_family"] = np.where(
        output["hypothesis"].isin(multiplicity["families"]),
        "Bonferroni six family confirmatory set",
        "descriptive engineering diagnostic",
    )
    output["familywise_alpha"] = multiplicity["familywise_alpha"]
    output["interval_confidence_level"] = multiplicity["confidence_level"]
    output["bootstrap_resamples_required"] = multiplicity["bootstrap_resamples"]
    output_path = stats / "hypothesis_verdicts.csv"
    output.to_csv(output_path, index=False)
    (stats / "hypothesis_verdicts.md").write_text(
        output.to_markdown(index=False), encoding="utf-8"
    )
    print(output[["hypothesis", "verdict", "claim"]].to_string(index=False))


if __name__ == "__main__":
    main()
