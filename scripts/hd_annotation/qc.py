"""Quality-control reporting for homeodomain and DeepLoc predictions."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Iterable

from .config import QCConfig


@dataclass(frozen=True)
class QCWarning:
    input_name: str
    protein_id: str
    category: str
    message: str
    value: object = ""

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def build_qc_warnings(
    rows: Iterable[dict[str, object]],
    qc_config: QCConfig,
    deeploc_enabled: bool,
) -> list[QCWarning]:
    warnings: list[QCWarning] = []
    for row in rows:
        input_name = str(row.get("input_name", ""))
        protein_id = str(row.get("protein_id", ""))
        has_hd = bool(row.get("has_homeodomain"))
        hit_count = _to_int(row.get("number_of_detected_hd_hits")) or 0

        if not has_hd:
            warnings.append(
                QCWarning(
                    input_name=input_name,
                    protein_id=protein_id,
                    category="no_hd_detected",
                    message="No homeodomain passed the configured HMMER thresholds.",
                )
            )

        if hit_count > 1:
            warnings.append(
                QCWarning(
                    input_name=input_name,
                    protein_id=protein_id,
                    category="multiple_hd_hits",
                    message=f"{hit_count} homeodomain hits passed thresholds.",
                    value=hit_count,
                )
            )

        hd_length = _to_float(row.get("homeodomain_length"))
        if hd_length is not None:
            if hd_length < qc_config.unusually_short_hd:
                warnings.append(
                    QCWarning(
                        input_name=input_name,
                        protein_id=protein_id,
                        category="unusually_short_hd",
                        message="Homeodomain length is shorter than the QC threshold.",
                        value=hd_length,
                    )
                )
            if hd_length > qc_config.unusually_long_hd:
                warnings.append(
                    QCWarning(
                        input_name=input_name,
                        protein_id=protein_id,
                        category="unusually_long_hd",
                        message="Homeodomain length is longer than the QC threshold.",
                        value=hd_length,
                    )
                )

        nterm_length = _to_float(row.get("n_terminal_length_before_hd"))
        if nterm_length is not None and nterm_length < qc_config.unusually_short_n_terminal:
            warnings.append(
                QCWarning(
                    input_name=input_name,
                    protein_id=protein_id,
                    category="unusually_short_n_terminal_region",
                    message="N-terminal region before the selected homeodomain is shorter than the QC threshold.",
                    value=nterm_length,
                )
            )

        protein_length = _to_float(row.get("protein_length"))
        hd_start = _to_float(row.get("selected_hd_start"))
        hd_end = _to_float(row.get("selected_hd_end"))
        if has_hd and protein_length is not None and hd_start is not None and hd_end is not None:
            if hd_start < 1 or hd_end > protein_length or hd_start > hd_end:
                warnings.append(
                    QCWarning(
                        input_name=input_name,
                        protein_id=protein_id,
                        category="hd_extends_outside_protein_length",
                        message="Selected homeodomain coordinates are outside the protein sequence bounds.",
                        value=f"{hd_start}-{hd_end} of {protein_length}",
                    )
                )

        if deeploc_enabled:
            has_signal = bool(row.get("has_putative_localization_signal"))
            has_attention = bool(row.get("has_deeploc_attention"))
            if not has_signal:
                warnings.append(
                    QCWarning(
                        input_name=input_name,
                        protein_id=protein_id,
                        category="no_putative_localization_signal",
                        message="DeepLoc did not predict nuclear localization or a putative localization-relevant attention region.",
                    )
                )
            if not has_attention:
                warnings.append(
                    QCWarning(
                        input_name=input_name,
                        protein_id=protein_id,
                        category="no_deeploc_attention_region",
                        message="No DeepLoc attention region passed the configured threshold.",
                    )
                )
            if not has_hd and not has_signal:
                warnings.append(
                    QCWarning(
                        input_name=input_name,
                        protein_id=protein_id,
                        category="no_hd_and_no_nls",
                        message="No homeodomain and no DeepLoc nuclear/putative localization signal were found.",
                    )
                )
    return warnings


def _to_float(value: object) -> float | None:
    if value is None:
        return None
    try:
        if str(value).lower() == "nan" or str(value) == "":
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def _to_int(value: object) -> int | None:
    numeric = _to_float(value)
    if numeric is None:
        return None
    return int(numeric)

