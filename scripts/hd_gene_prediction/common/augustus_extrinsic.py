"""Generate deterministic AUGUSTUS source-P score-class definitions.

The helpers in this module convert normalized evidence-score bins into
mathematically generated class multipliers. They deliberately separate the
score mapping from the static AUGUSTUS extrinsic configuration surrounding the
four generated rows: ``CDSpart``, ``intron``, ``genicpart``, and ``irpart``.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import Any, Sequence


HINT_TYPES = ("CDSpart", "intron", "genicpart", "irpart")


@dataclass(frozen=True)
class ScoreClassTable:
    """Contain one generated AUGUSTUS score-class row.

    Attributes:
        hint_type: AUGUSTUS feature type receiving the score classes.
        thresholds: Strictly increasing class boundaries; N classes have N-1
            thresholds.
        representative_scores: Midpoint score used for every class.
        log10_multipliers: Generated multiplier strengths in log10 space.
        multipliers: Positive linear-space AUGUSTUS multipliers.
    """

    hint_type: str
    thresholds: tuple[float, ...]
    representative_scores: tuple[float, ...]
    log10_multipliers: tuple[float, ...]
    multipliers: tuple[float, ...]


def normalize_score_class_config(config: dict[str, Any]) -> dict[str, Any]:
    """Validate and normalize extrinsic score-class configuration.

    Args:
        config: Parsed ``extrinsic_score_classes`` YAML mapping.

    Returns:
        Deep-copied configuration with numeric values normalized to floats.

    Raises:
        ValueError: If thresholds, mapping parameters, hint types, or strength
            ranges are invalid.
    """
    normalized = copy.deepcopy(config)
    if set(normalized) != {"thresholds", "mapping", "hint_types"}:
        raise ValueError(
            "extrinsic_score_classes must contain exactly thresholds, "
            "mapping, and hint_types"
        )
    thresholds = normalized["thresholds"]
    if not isinstance(thresholds, list) or not thresholds:
        raise ValueError("extrinsic_score_classes.thresholds must be nonempty")
    if any(isinstance(value, bool) for value in thresholds):
        raise ValueError("extrinsic score thresholds must be numeric")
    try:
        thresholds = [float(value) for value in thresholds]
    except (TypeError, ValueError) as exc:
        raise ValueError("extrinsic score thresholds must be numeric") from exc

    mapping = normalized["mapping"]
    if not isinstance(mapping, dict) or set(mapping) != {
        "minimum_score", "exponent"
    }:
        raise ValueError(
            "extrinsic_score_classes.mapping must contain exactly "
            "minimum_score and exponent"
        )
    minimum_score = float(mapping["minimum_score"])
    exponent = float(mapping["exponent"])
    if not 0.0 <= minimum_score < 1.0:
        raise ValueError("extrinsic mapping minimum_score must satisfy 0 <= x < 1")
    if not math.isfinite(exponent) or exponent <= 0.0:
        raise ValueError("extrinsic mapping exponent must be positive")
    if any(not minimum_score < value < 1.0 for value in thresholds):
        raise ValueError(
            "extrinsic score thresholds must lie strictly between "
            "minimum_score and 1"
        )
    if any(right <= left for left, right in zip(thresholds, thresholds[1:])):
        raise ValueError("extrinsic score thresholds must be strictly increasing")

    hint_types = normalized["hint_types"]
    if not isinstance(hint_types, dict) or set(hint_types) != set(HINT_TYPES):
        raise ValueError(
            "extrinsic_score_classes.hint_types must define exactly: "
            + ", ".join(HINT_TYPES)
        )
    for hint_type in HINT_TYPES:
        values = hint_types[hint_type]
        expected = {"minimum_log10_multiplier", "maximum_log10_multiplier"}
        if not isinstance(values, dict) or set(values) != expected:
            raise ValueError(
                f"extrinsic hint type {hint_type} must contain exactly "
                "minimum_log10_multiplier and maximum_log10_multiplier"
            )
        minimum = float(values["minimum_log10_multiplier"])
        maximum = float(values["maximum_log10_multiplier"])
        if not all(math.isfinite(value) for value in (minimum, maximum)):
            raise ValueError(f"extrinsic {hint_type} log10 multipliers must be finite")
        if maximum < minimum:
            raise ValueError(
                f"extrinsic {hint_type} maximum_log10_multiplier is below minimum"
            )
        values["minimum_log10_multiplier"] = minimum
        values["maximum_log10_multiplier"] = maximum

    normalized["thresholds"] = thresholds
    mapping["minimum_score"] = minimum_score
    mapping["exponent"] = exponent
    return normalized


def class_representative_scores(
    thresholds: Sequence[float], minimum_score: float
) -> tuple[float, ...]:
    """Calculate midpoint representative scores for all configured bins.

    Args:
        thresholds: N-1 strictly increasing boundaries.
        minimum_score: Inclusive lower edge of the first class.

    Returns:
        N midpoint scores, including the final midpoint to score 1.0.
    """
    boundaries = (minimum_score, *thresholds, 1.0)
    return tuple(
        (left + right) / 2.0
        for left, right in zip(boundaries, boundaries[1:])
    )


def generate_score_class_tables(
    config: dict[str, Any],
) -> dict[str, ScoreClassTable]:
    """Generate multiplier tables for every supported AUGUSTUS hint type.

    Args:
        config: Validated or raw ``extrinsic_score_classes`` mapping.

    Returns:
        Tables keyed by ``CDSpart``, ``intron``, ``genicpart``, and ``irpart``.

    Raises:
        ValueError: If configuration validation fails or generated values are
            non-finite, non-positive, or not monotonic.
    """
    normalized = normalize_score_class_config(config)
    thresholds = tuple(normalized["thresholds"])
    mapping = normalized["mapping"]
    minimum_score = mapping["minimum_score"]
    exponent = mapping["exponent"]
    representatives = class_representative_scores(thresholds, minimum_score)
    tables: dict[str, ScoreClassTable] = {}
    for hint_type in HINT_TYPES:
        strengths = normalized["hint_types"][hint_type]
        lower = strengths["minimum_log10_multiplier"]
        upper = strengths["maximum_log10_multiplier"]
        log_values = []
        multipliers = []
        for score in representatives:
            scaled = (score - minimum_score) / (1.0 - minimum_score)
            normalized_score = max(0.0, min(1.0, scaled))
            transformed = normalized_score ** exponent
            log_value = lower + transformed * (upper - lower)
            multiplier = 10.0 ** log_value
            if not math.isfinite(multiplier) or multiplier <= 0.0:
                raise ValueError(
                    f"Generated non-finite multiplier for {hint_type}: {multiplier}"
                )
            log_values.append(log_value)
            multipliers.append(multiplier)
        if any(right < left for left, right in zip(multipliers, multipliers[1:])):
            raise ValueError(f"Generated {hint_type} multipliers are not monotonic")
        if len(multipliers) != len(thresholds) + 1:
            raise ValueError(f"Generated the wrong class count for {hint_type}")
        tables[hint_type] = ScoreClassTable(
            hint_type=hint_type,
            thresholds=thresholds,
            representative_scores=representatives,
            log10_multipliers=tuple(log_values),
            multipliers=tuple(multipliers),
        )
    return tables


def format_augustus_number(value: float) -> str:
    """Format a finite number in AUGUSTUS-compatible scientific notation.

    Args:
        value: Positive multiplier or normalized threshold.

    Returns:
        Deterministic scientific notation with six decimal places.

    Raises:
        ValueError: If ``value`` is not finite.
    """
    if not math.isfinite(value):
        raise ValueError(f"Cannot format non-finite AUGUSTUS value: {value}")
    return f"{value:.6e}"


def render_generated_extrinsic_cfg(
    template_text: str,
    config: dict[str, Any],
) -> tuple[str, dict[str, ScoreClassTable]]:
    """Replace four source-P rows in an AUGUSTUS CFG template.

    The template must contain exactly one row for every supported hint type.
    Tokens before source ``P`` are preserved semantically; the source-P class
    count, thresholds, and multipliers are replaced deterministically.

    Args:
        template_text: Static extrinsic configuration with placeholder P rows.
        config: ``extrinsic_score_classes`` mapping.

    Returns:
        Generated CFG text and its multiplier tables.

    Raises:
        ValueError: If required feature rows or source-P blocks are malformed.
    """
    tables = generate_score_class_tables(config)
    seen: dict[str, int] = {hint_type: 0 for hint_type in HINT_TYPES}
    output_lines = []
    for raw_line in template_text.splitlines():
        tokens = raw_line.split()
        if tokens and tokens[0] in tables:
            hint_type = tokens[0]
            seen[hint_type] += 1
            if tokens.count("P") != 1:
                raise ValueError(f"Template {hint_type} row must contain one source P")
            source_index = tokens.index("P")
            table = tables[hint_type]
            generated_tokens = [
                *tokens[: source_index + 1],
                str(len(table.multipliers)),
                *(format_augustus_number(value) for value in table.thresholds),
                *(format_augustus_number(value) for value in table.multipliers),
            ]
            raw_line = "  " + " ".join(generated_tokens)
        output_lines.append(raw_line)
    invalid_counts = {
        hint_type: count for hint_type, count in seen.items() if count != 1
    }
    if invalid_counts:
        raise ValueError(
            "Extrinsic template must contain exactly one row per hint type: "
            + ", ".join(
                f"{hint_type}={count}"
                for hint_type, count in sorted(invalid_counts.items())
            )
        )
    rendered = "\n".join(output_lines) + "\n"
    validate_generated_cfg_rows(rendered, tables)
    return rendered, tables


def validate_generated_cfg_rows(
    cfg_text: str,
    expected_tables: dict[str, ScoreClassTable] | None = None,
) -> None:
    """Validate generated source-P row counts and numeric syntax.

    Args:
        cfg_text: Complete generated AUGUSTUS extrinsic configuration.
        expected_tables: Optional generated tables whose values must match.

    Raises:
        ValueError: If a row lacks N-1 thresholds, N positive multipliers, or
            valid monotonically increasing values.
    """
    observed: dict[str, tuple[tuple[float, ...], tuple[float, ...]]] = {}
    for raw_line in cfg_text.splitlines():
        tokens = raw_line.split()
        if not tokens or tokens[0] not in HINT_TYPES:
            continue
        hint_type = tokens[0]
        if hint_type in observed or tokens.count("P") != 1:
            raise ValueError(f"Invalid or duplicate generated {hint_type} row")
        source_index = tokens.index("P")
        try:
            class_count = int(tokens[source_index + 1])
            values = [float(value) for value in tokens[source_index + 2 :]]
        except (IndexError, ValueError) as exc:
            raise ValueError(f"Malformed generated {hint_type} source-P row") from exc
        expected_value_count = (class_count - 1) + class_count
        if class_count < 1 or len(values) != expected_value_count:
            raise ValueError(
                f"Generated {hint_type} row has {len(values)} values; "
                f"expected {expected_value_count} for {class_count} classes"
            )
        thresholds = tuple(values[: class_count - 1])
        multipliers = tuple(values[class_count - 1 :])
        if any(right <= left for left, right in zip(thresholds, thresholds[1:])):
            raise ValueError(f"Generated {hint_type} thresholds are not increasing")
        if any(value <= 0.0 or not math.isfinite(value) for value in multipliers):
            raise ValueError(f"Generated {hint_type} multipliers must be positive")
        if any(right < left for left, right in zip(multipliers, multipliers[1:])):
            raise ValueError(f"Generated {hint_type} multipliers are not monotonic")
        observed[hint_type] = thresholds, multipliers
    if set(observed) != set(HINT_TYPES):
        raise ValueError("Generated CFG does not contain all four hint-type rows")
    if expected_tables is not None:
        for hint_type, table in expected_tables.items():
            thresholds, multipliers = observed[hint_type]
            if len(thresholds) != len(table.thresholds):
                raise ValueError(f"Generated {hint_type} threshold count changed")
            if len(multipliers) != len(table.multipliers):
                raise ValueError(f"Generated {hint_type} multiplier count changed")
