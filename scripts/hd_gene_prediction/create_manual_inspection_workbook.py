#!/usr/bin/env python3
"""Create the HD-gene-prediction manual inspection workbook and TSV.

The workbook is deliberately generated with the Python standard library so it
can be rebuilt on the cluster without requiring openpyxl or LibreOffice.
Metadata are read from the local NCBI search-results snapshot; the script never
modifies that source file.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import tempfile
import zipfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable
from xml.sax.saxutils import escape


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SAMPLES_DIR = REPO_ROOT / "data" / "hd_gene_prediction" / "samples"
DEFAULT_METADATA = Path(
    "/dss/dsslegfs01/pr53da/pr53da-dss-0030/schizo/data/00_search_results/"
    "schizophyllum_search_20260504_145816.json"
)
DEFAULT_OUTPUT_DIR = REPO_ROOT / "data" / "hd_gene_prediction"

HEADERS = (
    "Pipeline sample ID",
    "Strain / isolate name",
    "Organism",
    "Assembly accession",
    "BioSample accession",
    "Assembly name",
    "A alpha review",
    "A beta review",
    "A alpha notes",
    "A beta notes",
    "Metadata lookup note",
)

STATUS_VALUES = ("PASS", "NEEDS CURATION", "NOT PRESENT")


@dataclass(frozen=True)
class InspectionRow:
    pipeline_id: str
    strain_name: str
    organism: str
    assembly_accession: str
    biosample_accession: str
    assembly_name: str
    aa_review: str
    ab_review: str
    aa_notes: str
    ab_notes: str
    lookup_note: str

    def values(self) -> tuple[str, ...]:
        return (
            self.pipeline_id,
            self.strain_name,
            self.organism,
            self.assembly_accession,
            self.biosample_accession,
            self.assembly_name,
            self.aa_review,
            self.ab_review,
            self.aa_notes,
            self.ab_notes,
            self.lookup_note,
        )


def _text(value: object) -> str:
    if value is None:
        return ""
    return str(value).strip()


def _first_nonempty(record: dict[str, object], fields: Iterable[str]) -> str:
    for field in fields:
        value = _text(record.get(field))
        if value:
            return value
    return ""


def _index_by_accession(records: Iterable[dict[str, object]]) -> dict[str, dict[str, object]]:
    indexed: dict[str, dict[str, object]] = {}
    for record in records:
        accession = _text(record.get("accession"))
        if accession:
            indexed[accession] = record
    return indexed


def _schco3_record(records: Iterable[dict[str, object]]) -> dict[str, object]:
    candidates = [
        record
        for record in records
        if _text(record.get("accession")) == "GCA_000143185"
    ]
    for record in candidates:
        if _text(record.get("assembly_name")) == "Schco3":
            return record
    return candidates[0] if candidates else {}


def build_rows(samples_dir: Path, metadata_path: Path) -> list[InspectionRow]:
    with metadata_path.open("r", encoding="utf-8") as handle:
        metadata = json.load(handle)

    current_assemblies = list(metadata.get("assemblies", []))
    excluded_assemblies = list(metadata.get("excluded_assemblies", []))
    assemblies = _index_by_accession(current_assemblies)
    samples = _index_by_accession(metadata.get("samples", []))
    schco3 = _schco3_record([*current_assemblies, *excluded_assemblies])

    sample_ids = sorted(path.name for path in samples_dir.iterdir() if path.is_dir())
    rows: list[InspectionRow] = []

    for pipeline_id in sample_ids:
        sample_dir = samples_dir / pipeline_id
        has_aa = (sample_dir / "mat_Aa").is_dir()
        has_ab = (sample_dir / "mat_Ab").is_dir()
        aa_review = "" if has_aa else "NOT PRESENT"
        ab_review = "" if has_ab else "NOT PRESENT"

        strain_name = ""
        organism = "Schizophyllum commune"
        assembly_accession = ""
        biosample_accession = ""
        assembly_name = ""
        lookup_note = ""

        if pipeline_id.startswith("GCA_") or pipeline_id.startswith("GCF_"):
            assembly = assemblies.get(pipeline_id, {})
            assembly_accession = _text(assembly.get("accession")) or pipeline_id
            biosample_accession = _text(assembly.get("sample_accession"))
            assembly_name = _text(assembly.get("assembly_name"))
            organism = _text(assembly.get("scientific_name")) or organism
            sample = samples.get(biosample_accession, {})
            strain_name = _first_nonempty(sample, ("strain", "isolate", "sample_alias"))
            if assembly and strain_name:
                lookup_note = "Matched to assembly and linked BioSample in local NCBI metadata"
            elif assembly:
                lookup_note = (
                    "Assembly matched in local NCBI metadata; no strain/isolate name "
                    "was available in the local BioSample snapshot"
                )
            else:
                lookup_note = "Assembly accession was not found in the local NCBI metadata snapshot"

        elif pipeline_id.startswith("SAMN"):
            sample = samples.get(pipeline_id, {})
            biosample_accession = pipeline_id
            strain_name = _first_nonempty(sample, ("strain", "isolate", "sample_alias"))
            organism = _text(sample.get("organism")) or _text(sample.get("scientific_name")) or organism
            if sample:
                lookup_note = "Matched directly to BioSample in local NCBI metadata"
            else:
                lookup_note = "BioSample accession was not found in the local NCBI metadata snapshot"

        elif pipeline_id == "Schco3_np":
            biosample_accession = _text(schco3.get("sample_accession")) or "SAMN02194201"
            sample = samples.get(biosample_accession, {})
            strain_name = _first_nonempty(sample, ("strain", "isolate", "sample_alias")) or "H4-8"
            assembly_accession = _text(schco3.get("accession")) or "GCA_000143185"
            assembly_name = _text(schco3.get("assembly_name")) or "Schco3"
            organism = _text(schco3.get("scientific_name")) or organism
            lookup_note = (
                "Local nanopore identifier; NCBI cross-reference recovered from the "
                "duplicate/older assembly entry in the local metadata"
            )

        else:
            # `_np` denotes the nanopore assembly version, not a different strain.
            strain_name = pipeline_id[:-3] if pipeline_id.endswith("_np") else pipeline_id
            suffix_note = "; `_np` assembly suffix removed for the displayed strain name" if pipeline_id.endswith("_np") else ""
            lookup_note = (
                "Local strain/sample identifier; no NCBI assembly or BioSample cross-reference "
                f"was present in the local search metadata{suffix_note}"
            )

        rows.append(
            InspectionRow(
                pipeline_id=pipeline_id,
                strain_name=strain_name,
                organism=organism,
                assembly_accession=assembly_accession,
                biosample_accession=biosample_accession,
                assembly_name=assembly_name,
                aa_review=aa_review,
                ab_review=ab_review,
                aa_notes="",
                ab_notes="",
                lookup_note=lookup_note,
            )
        )

    return rows


def write_tsv(rows: list[InspectionRow], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(HEADERS)
        writer.writerows(row.values() for row in rows)


def _clean_xml_text(value: object) -> str:
    text = _text(value)
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", text)
    return escape(text, {'"': "&quot;"})


def _column_name(number: int) -> str:
    name = ""
    while number:
        number, remainder = divmod(number - 1, 26)
        name = chr(65 + remainder) + name
    return name


def _inline_cell(reference: str, value: object, style: int) -> str:
    content = _clean_xml_text(value)
    preserve = ' xml:space="preserve"' if content != content.strip() else ""
    return f'<c r="{reference}" s="{style}" t="inlineStr"><is><t{preserve}>{content}</t></is></c>'


def _inspection_sheet_xml(rows: list[InspectionRow]) -> str:
    last_row = len(rows) + 1
    widths = (24, 28, 25, 20, 21, 28, 20, 20, 42, 42, 58)
    column_xml = "".join(
        f'<col min="{index}" max="{index}" width="{width}" customWidth="1"/>'
        for index, width in enumerate(widths, start=1)
    )

    sheet_rows = []
    header_cells = "".join(
        _inline_cell(f"{_column_name(index)}1", header, 1)
        for index, header in enumerate(HEADERS, start=1)
    )
    sheet_rows.append(f'<row r="1" ht="30" customHeight="1">{header_cells}</row>')

    for row_number, row in enumerate(rows, start=2):
        cells = []
        base_style = 3 if row_number % 2 == 0 else 2
        wrap_style = 7 if row_number % 2 == 0 else 6
        for column_number, value in enumerate(row.values(), start=1):
            style = wrap_style if column_number in (9, 10, 11) else base_style
            cells.append(_inline_cell(f"{_column_name(column_number)}{row_number}", value, style))
        sheet_rows.append(
            f'<row r="{row_number}" ht="24" customHeight="1">{"".join(cells)}</row>'
        )

    return f'''<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">
  <dimension ref="A1:K{last_row}"/>
  <sheetViews><sheetView workbookViewId="0"><pane ySplit="1" topLeftCell="A2" activePane="bottomLeft" state="frozen"/><selection pane="bottomLeft" activeCell="A2" sqref="A2"/></sheetView></sheetViews>
  <sheetFormatPr defaultRowHeight="18"/>
  <cols>{column_xml}</cols>
  <sheetData>{''.join(sheet_rows)}</sheetData>
  <autoFilter ref="A1:K{last_row}"/>
  <conditionalFormatting sqref="G2:H{last_row}">
    <cfRule type="cellIs" dxfId="0" priority="1" operator="equal"><formula>"PASS"</formula></cfRule>
    <cfRule type="cellIs" dxfId="1" priority="2" operator="equal"><formula>"NEEDS CURATION"</formula></cfRule>
    <cfRule type="cellIs" dxfId="2" priority="3" operator="equal"><formula>"NOT PRESENT"</formula></cfRule>
  </conditionalFormatting>
  <dataValidations count="1"><dataValidation type="list" allowBlank="1" showInputMessage="1" showErrorMessage="1" errorStyle="stop" errorTitle="Invalid review status" error="Choose a value from the list." promptTitle="Manual inspection" prompt="PASS = acceptable; NEEDS CURATION = review/edit; NOT PRESENT = no locus directory." sqref="G2:H{last_row}"><formula1>"{','.join(STATUS_VALUES)}"</formula1></dataValidation></dataValidations>
  <pageMargins left="0.25" right="0.25" top="0.5" bottom="0.5" header="0.2" footer="0.2"/>
</worksheet>'''


def _instructions_sheet_xml(metadata_path: Path, row_count: int) -> str:
    lines = (
        ("HD gene-prediction manual inspection", ""),
        ("Rows", str(row_count)),
        ("PASS", "The sublocus prediction is acceptable; the review cell turns green."),
        ("NEEDS CURATION", "The sublocus needs manual inspection or correction; the review cell turns red."),
        ("NOT PRESENT", "No corresponding mat_Aa/mat_Ab sample directory was detected; the cell turns grey."),
        ("Blank review cell", "The sublocus is present but has not yet been reviewed."),
        ("Metadata source", str(metadata_path)),
        ("Metadata policy", "Strain/isolate names are taken from strain, isolate, then sample_alias. Missing values are left blank rather than inferred from generic assembly names."),
        ("Local identifiers", "ScBN identifiers are retained as local names. For `_np` identifiers, only the assembly suffix is removed in the displayed strain name and this inference is stated in the lookup note."),
        ("TSV companion", "The TSV carries the same table but cannot preserve dropdowns or cell colours."),
    )
    rows_xml = []
    for row_number, (label, explanation) in enumerate(lines, start=1):
        label_style = 4 if row_number == 1 else 5
        explanation_style = 4 if row_number == 1 else 6
        cells = _inline_cell(f"A{row_number}", label, label_style)
        cells += _inline_cell(f"B{row_number}", explanation, explanation_style)
        height = 32 if row_number == 1 else 42
        rows_xml.append(f'<row r="{row_number}" ht="{height}" customHeight="1">{cells}</row>')
    return f'''<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">
  <dimension ref="A1:B{len(lines)}"/>
  <sheetViews><sheetView workbookViewId="0"/></sheetViews>
  <sheetFormatPr defaultRowHeight="18"/>
  <cols><col min="1" max="1" width="27" customWidth="1"/><col min="2" max="2" width="110" customWidth="1"/></cols>
  <sheetData>{''.join(rows_xml)}</sheetData>
  <pageMargins left="0.4" right="0.4" top="0.5" bottom="0.5" header="0.2" footer="0.2"/>
</worksheet>'''


STYLES_XML = '''<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">
  <fonts count="3">
    <font><sz val="11"/><name val="Aptos"/><family val="2"/></font>
    <font><b/><color rgb="FFFFFFFF"/><sz val="11"/><name val="Aptos Display"/><family val="2"/></font>
    <font><b/><color rgb="FF16324F"/><sz val="16"/><name val="Aptos Display"/><family val="2"/></font>
  </fonts>
  <fills count="4">
    <fill><patternFill patternType="none"/></fill>
    <fill><patternFill patternType="gray125"/></fill>
    <fill><patternFill patternType="solid"><fgColor rgb="FF24547A"/><bgColor indexed="64"/></patternFill></fill>
    <fill><patternFill patternType="solid"><fgColor rgb="FFF2F6F9"/><bgColor indexed="64"/></patternFill></fill>
  </fills>
  <borders count="2">
    <border><left/><right/><top/><bottom/><diagonal/></border>
    <border><left style="thin"><color rgb="FFD5DEE5"/></left><right style="thin"><color rgb="FFD5DEE5"/></right><top style="thin"><color rgb="FFD5DEE5"/></top><bottom style="thin"><color rgb="FFD5DEE5"/></bottom><diagonal/></border>
  </borders>
  <cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs>
  <cellXfs count="8">
    <xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0"/>
    <xf numFmtId="0" fontId="1" fillId="2" borderId="1" xfId="0" applyFont="1" applyFill="1" applyBorder="1" applyAlignment="1"><alignment horizontal="center" vertical="center" wrapText="1"/></xf>
    <xf numFmtId="0" fontId="0" fillId="0" borderId="1" xfId="0" applyBorder="1" applyAlignment="1"><alignment vertical="center"/></xf>
    <xf numFmtId="0" fontId="0" fillId="3" borderId="1" xfId="0" applyFill="1" applyBorder="1" applyAlignment="1"><alignment vertical="center"/></xf>
    <xf numFmtId="0" fontId="2" fillId="0" borderId="0" xfId="0" applyFont="1" applyAlignment="1"><alignment vertical="center"/></xf>
    <xf numFmtId="0" fontId="1" fillId="2" borderId="1" xfId="0" applyFont="1" applyFill="1" applyBorder="1" applyAlignment="1"><alignment vertical="top" wrapText="1"/></xf>
    <xf numFmtId="0" fontId="0" fillId="0" borderId="1" xfId="0" applyBorder="1" applyAlignment="1"><alignment vertical="top" wrapText="1"/></xf>
    <xf numFmtId="0" fontId="0" fillId="3" borderId="1" xfId="0" applyFill="1" applyBorder="1" applyAlignment="1"><alignment vertical="top" wrapText="1"/></xf>
  </cellXfs>
  <cellStyles count="1"><cellStyle name="Normal" xfId="0" builtinId="0"/></cellStyles>
  <dxfs count="3">
    <dxf><font><b/><color rgb="FF155724"/></font><fill><patternFill patternType="solid"><fgColor rgb="FFC6EFCE"/><bgColor indexed="64"/></patternFill></fill></dxf>
    <dxf><font><b/><color rgb="FF9C0006"/></font><fill><patternFill patternType="solid"><fgColor rgb="FFFFC7CE"/><bgColor indexed="64"/></patternFill></fill></dxf>
    <dxf><font><b/><color rgb="FF595959"/></font><fill><patternFill patternType="solid"><fgColor rgb="FFD9E1E8"/><bgColor indexed="64"/></patternFill></fill></dxf>
  </dxfs>
  <tableStyles count="0" defaultTableStyle="TableStyleMedium2" defaultPivotStyle="PivotStyleLight16"/>
</styleSheet>'''


def _zip_write_text(archive: zipfile.ZipFile, name: str, content: str) -> None:
    info = zipfile.ZipInfo(name)
    info.date_time = (2026, 10, 23, 0, 0, 0)
    info.compress_type = zipfile.ZIP_DEFLATED
    info.external_attr = 0o644 << 16
    archive.writestr(info, content.encode("utf-8"))


def write_xlsx(rows: list[InspectionRow], path: Path, metadata_path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    created = datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")
    members = {
        "[Content_Types].xml": '''<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="xml" ContentType="application/xml"/>
  <Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>
  <Override PartName="/xl/worksheets/sheet1.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>
  <Override PartName="/xl/worksheets/sheet2.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>
  <Override PartName="/xl/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/>
  <Override PartName="/docProps/core.xml" ContentType="application/vnd.openxmlformats-package.core-properties+xml"/>
  <Override PartName="/docProps/app.xml" ContentType="application/vnd.openxmlformats-officedocument.extended-properties+xml"/>
</Types>''',
        "_rels/.rels": '''<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/>
  <Relationship Id="rId2" Type="http://schemas.openxmlformats.org/package/2006/relationships/metadata/core-properties" Target="docProps/core.xml"/>
  <Relationship Id="rId3" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/extended-properties" Target="docProps/app.xml"/>
</Relationships>''',
        "docProps/core.xml": f'''<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties" xmlns:dc="http://purl.org/dc/elements/1.1/" xmlns:dcterms="http://purl.org/dc/terms/" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"><dc:title>HD gene prediction strain manual inspection</dc:title><dc:creator>HD gene prediction pipeline</dc:creator><dcterms:created xsi:type="dcterms:W3CDTF">{created}</dcterms:created><dcterms:modified xsi:type="dcterms:W3CDTF">{created}</dcterms:modified></cp:coreProperties>''',
        "docProps/app.xml": '''<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Properties xmlns="http://schemas.openxmlformats.org/officeDocument/2006/extended-properties" xmlns:vt="http://schemas.openxmlformats.org/officeDocument/2006/docPropsVTypes"><Application>HD gene prediction pipeline</Application><DocSecurity>0</DocSecurity><ScaleCrop>false</ScaleCrop><HeadingPairs><vt:vector size="2" baseType="variant"><vt:variant><vt:lpstr>Worksheets</vt:lpstr></vt:variant><vt:variant><vt:i4>2</vt:i4></vt:variant></vt:vector></HeadingPairs><TitlesOfParts><vt:vector size="2" baseType="lpstr"><vt:lpstr>Strain inspection</vt:lpstr><vt:lpstr>Instructions</vt:lpstr></vt:vector></TitlesOfParts><Company></Company><LinksUpToDate>false</LinksUpToDate><SharedDoc>false</SharedDoc><HyperlinksChanged>false</HyperlinksChanged><AppVersion>16.0300</AppVersion></Properties>''',
        "xl/workbook.xml": '''<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"><bookViews><workbookView xWindow="0" yWindow="0" windowWidth="24000" windowHeight="14000"/></bookViews><sheets><sheet name="Strain inspection" sheetId="1" r:id="rId1"/><sheet name="Instructions" sheetId="2" r:id="rId2"/></sheets><calcPr calcId="191029"/></workbook>''',
        "xl/_rels/workbook.xml.rels": '''<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet1.xml"/><Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet2.xml"/><Relationship Id="rId3" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/></Relationships>''',
        "xl/styles.xml": STYLES_XML,
        "xl/worksheets/sheet1.xml": _inspection_sheet_xml(rows),
        "xl/worksheets/sheet2.xml": _instructions_sheet_xml(metadata_path, len(rows)),
    }

    with tempfile.NamedTemporaryFile(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent, delete=False
    ) as temporary:
        temporary_path = Path(temporary.name)
    try:
        with zipfile.ZipFile(temporary_path, "w") as archive:
            for name, content in members.items():
                _zip_write_text(archive, name, content)
        os.replace(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples-dir", type=Path, default=DEFAULT_SAMPLES_DIR)
    parser.add_argument("--metadata", type=Path, default=DEFAULT_METADATA)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.samples_dir.is_dir():
        raise SystemExit(f"Samples directory does not exist: {args.samples_dir}")
    if not args.metadata.is_file():
        raise SystemExit(f"Metadata file does not exist: {args.metadata}")

    rows = build_rows(args.samples_dir, args.metadata)
    if not rows:
        raise SystemExit(f"No sample directories found under: {args.samples_dir}")

    xlsx_path = args.output_dir / "Strain_manual_inspection.xlsx"
    tsv_path = args.output_dir / "Strain_manual_inspection.tsv"
    write_xlsx(rows, xlsx_path, args.metadata)
    write_tsv(rows, tsv_path)

    missing_aa = sum(row.aa_review == "NOT PRESENT" for row in rows)
    missing_ab = sum(row.ab_review == "NOT PRESENT" for row in rows)
    print(f"Wrote {xlsx_path}")
    print(f"Wrote {tsv_path}")
    print(f"Rows: {len(rows)}; A alpha absent: {missing_aa}; A beta absent: {missing_ab}")


if __name__ == "__main__":
    main()
