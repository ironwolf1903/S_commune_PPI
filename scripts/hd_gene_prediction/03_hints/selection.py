"""Stage-local, identity/coverage-only selection of protein hint alignments."""

from dataclasses import dataclass
import math
from typing import Any, Mapping, Sequence


@dataclass(frozen=True)
class AdaptiveParentBin:
    """One first-match identity/coverage bin for an adaptive parent cap."""

    name: str
    minimum_identity: float
    minimum_query_coverage: float
    maximum_parents: int

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("adaptive bin name must be a nonempty string")
        for field_name in ("minimum_identity", "minimum_query_coverage"):
            value = getattr(self, field_name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or not 0 <= value <= 1
            ):
                raise ValueError(f"{field_name} must be a finite fraction in [0, 1]")
        if (
            isinstance(self.maximum_parents, bool)
            or not isinstance(self.maximum_parents, int)
            or self.maximum_parents < 1
        ):
            raise ValueError("maximum_parents must be a positive integer")

    def matches(self, identity: float, query_coverage: float) -> bool:
        """Return whether both best-parent metrics meet this bin's thresholds."""

        return (
            identity >= self.minimum_identity
            and query_coverage >= self.minimum_query_coverage
        )


@dataclass(frozen=True)
class HintSelection:
    """A candidate's fixed/adaptive cap and identity/coverage rank weights."""

    mode: str = "fixed_top_n"
    top_n: int = 5
    identity_weight: float = 0.5
    coverage_weight: float = 0.5
    adaptive_bins: Sequence[AdaptiveParentBin | Mapping[str, Any]] = (
        AdaptiveParentBin("high", 0.90, 0.95, 1),
        AdaptiveParentBin("medium", 0.70, 0.85, 2),
        AdaptiveParentBin("moderate", 0.50, 0.70, 3),
        AdaptiveParentBin("fallback", 0.0, 0.0, 5),
    )

    def __post_init__(self) -> None:
        if self.mode not in {"fixed_top_n", "adaptive_bins"}:
            raise ValueError("mode must be 'fixed_top_n' or 'adaptive_bins'")
        if isinstance(self.top_n, bool) or not isinstance(self.top_n, int) or self.top_n < 1:
            raise ValueError("top_n must be a positive integer")
        for name in ("identity_weight", "coverage_weight"):
            value = getattr(self, name)
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not math.isfinite(value) or value < 0):
                raise ValueError(f"{name} must be finite and nonnegative")
        total = self.identity_weight + self.coverage_weight
        if not math.isfinite(total) or total <= 0:
            raise ValueError("identity_weight + coverage_weight must be finite and positive")
        if isinstance(self.adaptive_bins, (str, bytes)) or not isinstance(
            self.adaptive_bins, Sequence
        ):
            raise ValueError("adaptive_bins must be a nonempty list")
        bins: list[AdaptiveParentBin] = []
        for index, value in enumerate(self.adaptive_bins):
            try:
                item = (
                    value
                    if isinstance(value, AdaptiveParentBin)
                    else AdaptiveParentBin(**value)
                )
            except (TypeError, ValueError) as exc:
                raise ValueError(f"adaptive_bins[{index}]: {exc}") from exc
            if self.mode == "adaptive_bins" and item.maximum_parents > self.top_n:
                raise ValueError(
                    f"adaptive_bins[{index}].maximum_parents cannot exceed top_n"
                )
            bins.append(item)
        if not bins:
            raise ValueError("adaptive_bins must be a nonempty list")
        if len({item.name for item in bins}) != len(bins):
            raise ValueError("adaptive bin names must be unique")
        fallback = bins[-1]
        if fallback.minimum_identity != 0 or fallback.minimum_query_coverage != 0:
            raise ValueError(
                "the final adaptive bin must have zero identity and coverage minima"
            )
        object.__setattr__(self, "adaptive_bins", tuple(bins))

    def score(self, identity: float | None, query_coverage: float) -> float:
        """Weighted mean of 0–1 fractions; missing identity contributes zero.

        This selects parents only. It is not an AUGUSTUS priority or bonus,
        and never affects the upstream neighborhood/sublocus assignment.
        """
        identity = 0.0 if identity is None else identity
        for name, value in (("identity", identity), ("query_coverage", query_coverage)):
            if not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f"Alignment {name} must be a finite fraction in [0, 1]")
        total = self.identity_weight + self.coverage_weight
        return (self.identity_weight / total * identity
                + self.coverage_weight / total * query_coverage)

    def parent_limit(
        self, identity: float | None, query_coverage: float,
    ) -> tuple[int, str]:
        """Return the applied cap and bin name for the best-ranked parent."""

        normalized_identity = 0.0 if identity is None else identity
        # Reuse score validation so malformed upstream metrics fail consistently.
        self.score(identity, query_coverage)
        if self.mode == "fixed_top_n":
            return self.top_n, "fixed_top_n"
        for item in self.adaptive_bins:
            if item.matches(normalized_identity, query_coverage):
                return item.maximum_parents, item.name
        raise AssertionError("validated adaptive bins must end in a catch-all bin")
