
import json
import logging
import re
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any
from uuid import uuid4

from services.llm_service import generate_content_with_image


logger = logging.getLogger(__name__)



DEFAULT_MAX_OUTPUT_TOKENS = 8192

SUPPORTED_IMAGE_TYPES = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
}

VALID_CONFIDENCE_LEVELS = {"high", "medium", "low"}

VALID_ROW_TYPES = {
    "data",
    "category",
    "section_heading",
    "subtotal",
    "grand_total",
}

HEADER_MATCH_THRESHOLD = 0.75



TABLE_EXTRACTION_PROMPT = """
You are an expert document table extraction and document
structure understanding system.

Extract ALL tables visible in the supplied cropped image.

ACCURACY IS MORE IMPORTANT THAN COMPLETING MISSING DATA.

=========================================================
STEP 1: UNDERSTAND DOCUMENT STRUCTURE
=========================================================

Before extracting:

1. Inspect the entire image.
2. Identify the document heading.
3. Identify the actual table title.
4. Identify section headings.
5. Identify column headers.
6. Identify table boundaries.
7. Identify parent categories and child item rows.
8. Identify subtotals and grand totals.
9. Determine whether the table is a continuation.

Do not confuse document headings with column headers.

=========================================================
STEP 2: COLUMN EXTRACTION
=========================================================

For engineering schedules, BOQ tables and billing schedules,
identify these columns when they are visibly present:

1. Sr. No
2. Items
3. Qty
4. UOM
5. Unit Rate (INR)
6. Total Value (INR)

IMPORTANT:

- Keep every value in its actual column.
- Do not combine quantity, UOM and prices with Items.
- Never place page numbers or region IDs in UOM.
- Never shift values into neighbouring columns.
- Preserve empty cells as null.
- Do not calculate missing quantities or prices.
- Use visual column positions to identify values.
- Preserve the original column order.

If different columns are present, use the actual headers.

=========================================================
STEP 3: ROW CLASSIFICATION
=========================================================

Every row must have a row_type.

Allowed values:

data:
A normal item or data row.

category:
A parent item heading or numbered category.

section_heading:
A new major document section.

subtotal:
A subtotal row.

grand_total:
A grand total row.

Do not discard parent categories.
Do not mistake numbered parent headings for section headings.

=========================================================
STEP 4: SECTION HEADING IDENTIFICATION
=========================================================

Identify major headings such as:

- Supply of Mechanical Items
- Electrical
- Supply Instrumentation Items
- Mandatory Spares
- Other

A new major heading starts a new logical table.

However:

- 1 Multigrade Filter is not a section heading.
- 2 Ultra Filtration Unit is not a section heading.
- 1.1 and 1.2 are not section headings.
- A numbered item is not automatically a new table.
- Preserve heading text exactly as printed.
- Do not classify an ordinary uppercase category row as a
  section heading just because it is uppercase.
- Use the surrounding document structure to identify
  actual major section headings.

=========================================================
STEP 5: MULTI-PAGE TABLES
=========================================================

Tables may continue across pages.

- Preserve the original section heading.
- Recognize repeated column headers.
- Do not add repeated headers as data rows.
- Do not create new tables simply because the page changes.
- Preserve original serial numbers.
- Do not renumber items.
- Start a new logical table when an actual major section changes.

=========================================================
STEP 6: TEXT ACCURACY
=========================================================

Preserve original spelling, capitalization, serial numbers,
decimal values, commas, currency symbols and units.

Do not guess unreadable values.

Use "[UNREADABLE]" for text that cannot be read.

=========================================================
STEP 7: CONFIDENCE
=========================================================

high:
Nearly all important text is clearly readable.

medium:
Some cells are ambiguous or faint.

low:
Multiple cells or columns are unreadable.

=========================================================
OUTPUT REQUIREMENTS
=========================================================

Return ONLY valid JSON.

Use exactly this structure:

{
  "extraction_status": "completed",
  "document_heading": null,
  "tables": [
    {
      "table_title": null,
      "section_heading": null,
      "headers": [],
      "rows": [
        {
          "row_label": null,
          "row_type": "data",
          "cells": []
        }
      ],
      "notes": [],
      "footnotes": [],
      "confidence": "high"
    }
  ],
  "unreadable_content": [],
  "extraction_notes": []
}

Every row must contain exactly the same number of cells as headers.

- Preserve row_label when a row has a separate label.
- Use null for visually empty cells.
- Do not add source_page, region_id, or segment_id as table columns.
- Do not repeat column headers as data rows when a table continues.
- Do not invent missing values or headings.

If no table is visible, return an empty tables array.
"""



def _load_image(
    image_source: str | Path | bytes,
) -> tuple[bytes, str, str]:

    if isinstance(image_source, bytes):
        image_bytes = image_source
        image_name = "uploaded_image"

        if image_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
            mime_type = "image/png"

        elif image_bytes.startswith(b"\xff\xd8\xff"):
            mime_type = "image/jpeg"

        elif (
            image_bytes.startswith(b"RIFF")
            and image_bytes[8:12] == b"WEBP"
        ):
            mime_type = "image/webp"

        else:
            raise ValueError(
                "Unsupported image bytes. Use PNG, JPEG or WEBP."
            )

        if not image_bytes:
            raise ValueError("Image bytes are empty.")

        return image_bytes, mime_type, image_name

    image_path = Path(image_source)

    if not image_path.exists() or not image_path.is_file():
        raise FileNotFoundError(
            f"Image not found: {image_path}"
        )

    mime_type = SUPPORTED_IMAGE_TYPES.get(
        image_path.suffix.lower()
    )

    if not mime_type:
        raise ValueError(
            f"Unsupported image format: {image_path.suffix}"
        )

    image_bytes = image_path.read_bytes()

    if not image_bytes:
        raise ValueError("Image file is empty.")

    return image_bytes, mime_type, image_path.name



def _parse_json_response(response: Any) -> dict:

    if isinstance(response, dict):
        return response

    response_text = getattr(response, "text", None)

    if not response_text and isinstance(response, str):
        response_text = response

    if not response_text:
        raise ValueError("Gemini returned an empty response.")

    cleaned = response_text.strip()

    cleaned = re.sub(
        r"^```(?:json)?\s*|\s*```$",
        "",
        cleaned,
        flags=re.IGNORECASE,
    ).strip()

    try:
        result = json.loads(cleaned)

    except json.JSONDecodeError:
        repaired = re.sub(
            r",\s*([}\]])",
            r"\1",
            cleaned,
        )

        try:
            result = json.loads(repaired)

        except json.JSONDecodeError:
            decoder = json.JSONDecoder()
            result = None

            for match in re.finditer(r"\{", repaired):
                try:
                    candidate, _ = decoder.raw_decode(
                        repaired[match.start():]
                    )

                    if isinstance(candidate, dict):
                        result = candidate
                        break

                except json.JSONDecodeError:
                    continue

            if result is None:
                logger.error(
                    "Invalid Gemini JSON: %s",
                    cleaned[:1000],
                )

                raise ValueError(
                    "Gemini returned invalid JSON."
                )

    if not isinstance(result, dict):
        raise ValueError(
            "Gemini response must be a JSON object."
        )

    return result



def _safe_list(value: Any) -> list:

    return value if isinstance(value, list) else []


def _safe_text(value: Any) -> str | None:

    if value is None:
        return None

    if isinstance(value, str):
        cleaned = value.strip()
        return cleaned if cleaned else None

    return str(value)


def _normalize_confidence(value: Any) -> str:

    confidence = str(
        value or "medium"
    ).lower().strip()

    if confidence not in VALID_CONFIDENCE_LEVELS:
        return "medium"

    return confidence


def _calculate_table_confidence(
    headers: list,
    rows: list,
    original_confidence: Any,
) -> str:

    confidence = _normalize_confidence(
        original_confidence
    )

    all_cells = [
        cell
        for row in rows
        for cell in row.get("cells", [])
    ]

    if not all_cells:
        return "low"

    unreadable_cells = sum(
        1
        for cell in all_cells
        if (
            isinstance(cell, str)
            and cell.strip().upper() == "[UNREADABLE]"
        )
    )

    problem_ratio = unreadable_cells / len(all_cells)

    if problem_ratio >= 0.30:
        return "low"

    if problem_ratio >= 0.10 and confidence == "high":
        return "medium"

    if not headers and confidence == "high":
        return "medium"

    return confidence


def _escape_markdown_table_cell(value: Any) -> str:

    if value is None:
        return ""

    value = str(value)
    value = value.replace("|", "\\|")
    value = value.replace("\r\n", "\n")
    value = value.replace("\r", "\n")
    value = value.replace("\n", "<br>")

    return value


def _table_to_markdown(table: dict) -> str:

    if not isinstance(table, dict):
        return ""

    markdown_parts = []

    title = (
        table.get("section_heading")
        or table.get("table_title")
    )

    if title:
        markdown_parts.append(f"## {title}")

    page_numbers = _safe_list(
        table.get("page_numbers")
    )

    if page_numbers:
        valid_pages = sorted({
            page
            for page in page_numbers
            if isinstance(page, int)
        })

        if valid_pages:
            pages = ", ".join(
                str(page)
                for page in valid_pages
            )

            markdown_parts.append(
                f"**Pages:** {pages}"
            )

    headers = _safe_list(
        table.get("headers")
    )

    rows = _safe_list(
        table.get("rows")
    )

    if headers:
        max_columns = max(
            len(headers),
            max(
                (
                    len(row.get("cells", []))
                    for row in rows
                    if isinstance(row, dict)
                ),
                default=0,
            ),
        )

        normalized_headers = [
            _escape_markdown_table_cell(value)
            for value in headers
        ]

        normalized_headers.extend(
            [""] * (
                max_columns - len(normalized_headers)
            )
        )

        markdown_parts.append(
            "| " + " | ".join(normalized_headers) + " |"
        )

        markdown_parts.append(
            "| " + " | ".join(
                ["---"] * max_columns
            ) + " |"
        )

        for row in rows:
            if not isinstance(row, dict):
                continue

            cells = [
                _escape_markdown_table_cell(value)
                for value in _safe_list(row.get("cells"))
            ]

            cells = cells[:max_columns]

            cells.extend(
                [""] * (max_columns - len(cells))
            )

            markdown_parts.append(
                "| " + " | ".join(cells) + " |"
            )

    else:
        for row in rows:
            if not isinstance(row, dict):
                continue

            cells = [
                _escape_markdown_table_cell(value)
                for value in _safe_list(row.get("cells"))
            ]

            if cells:
                markdown_parts.append(
                    "| " + " | ".join(cells) + " |"
                )

    notes = _safe_list(table.get("notes"))

    if notes:
        markdown_parts.append("")

        for note in notes:
            markdown_parts.append(
                f"> Note: {note}"
            )

    footnotes = _safe_list(
        table.get("footnotes")
    )

    if footnotes:
        markdown_parts.append("")

        for footnote in footnotes:
            markdown_parts.append(
                f"> {footnote}"
            )

    return "\n".join(markdown_parts).strip()



def _normalize_table(table: dict) -> dict:

    headers = [
        _safe_text(header) or ""
        for header in _safe_list(table.get("headers"))
    ]

    raw_rows = []

    for row in _safe_list(table.get("rows")):

        if isinstance(row, dict):
            raw_cells = _safe_list(row.get("cells"))

            row_type = str(
                row.get("row_type") or "data"
            ).lower().strip()

            row_label = _safe_text(
                row.get("row_label")
            )

        elif isinstance(row, list):
            raw_cells = row
            row_type = "data"
            row_label = None

        else:
            continue

        if row_type not in VALID_ROW_TYPES:
            row_type = "data"

        cells = [
            _safe_text(cell)
            for cell in raw_cells
        ]

        raw_rows.append({
            "row_label": row_label,
            "row_type": row_type,
            "cells": cells,
        })

    max_row_columns = max(
        (
            len(row["cells"])
            for row in raw_rows
        ),
        default=0,
    )

    max_columns = max(
        len(headers),
        max_row_columns,
    )

    headers.extend(
        [""] * (max_columns - len(headers))
    )

    for row in raw_rows:
        row["cells"] = row["cells"][:max_columns]

        row["cells"].extend(
            [None] * (
                max_columns - len(row["cells"])
            )
        )

    confidence = _calculate_table_confidence(
        headers,
        raw_rows,
        table.get("confidence"),
    )

    normalized_table = {
        "record_id": str(uuid4()),

        "table_title": _safe_text(
            table.get("table_title")
        ),

        "section_heading": _safe_text(
            table.get("section_heading")
        ),

        "headers": headers,

        "rows": raw_rows,

        "notes": [
            str(item)
            for item in _safe_list(table.get("notes"))
            if item is not None
        ],

        "footnotes": [
            str(item)
            for item in _safe_list(table.get("footnotes"))
            if item is not None
        ],

        "confidence": confidence,
    }

    normalized_table["markdown_content"] = (
        _table_to_markdown(normalized_table)
    )

    return normalized_table


def _validate_table_result(data: dict) -> dict:

    normalized_tables = []

    for table_index, table in enumerate(
        _safe_list(data.get("tables"))
    ):
        if not isinstance(table, dict):
            logger.warning(
                "Skipping invalid table at index %s",
                table_index,
            )
            continue

        normalized_tables.append(
            _normalize_table(table)
        )

    return {
        "extraction_status": (
            "completed"
            if normalized_tables
            else "no_tables_found"
        ),

        "document_heading": _safe_text(
            data.get("document_heading")
        ),

        "tables": normalized_tables,

        "unreadable_content": [
            str(item)
            for item in _safe_list(
                data.get("unreadable_content")
            )
            if item is not None
        ],

        "extraction_notes": [
            str(item)
            for item in _safe_list(
                data.get("extraction_notes")
            )
            if item is not None
        ],
    }



def _build_failure_result(
    document_id: str | None,
    page_number: int | None,
    region_id: str | None,
    image_name: str | None,
    error: str,
    table_bbox: list | tuple | None = None,
) -> dict:

    bbox = (
        list(table_bbox)
        if table_bbox is not None
        else None
    )

    return {
        "record_id": str(uuid4()),
        "extraction_status": "failed",
        "tables": [],
        "unreadable_content": [],
        "extraction_notes": [error],
        "document_id": document_id,
        "page_number": page_number,
        "region_id": region_id,
        "segment_id": region_id,
        "region_type": "table",
        "table_bbox": bbox,
        "bbox": bbox,
        "image_name": image_name,
        "model": "Gemini Vision",
    }



def extract_table_from_image(
    image_source: str | Path | bytes,
    document_id: str | None = None,
    page_number: int | None = None,
    table_bbox: list | tuple | None = None,
    region_id: str | None = None,
) -> dict:

    image_bytes, mime_type, image_name = _load_image(
        image_source
    )

    logger.info(
        "Starting table extraction: document=%s page=%s region=%s",
        document_id,
        page_number,
        region_id,
    )

    response = generate_content_with_image(
        prompt=TABLE_EXTRACTION_PROMPT,
        image_bytes=image_bytes,
        mime_type=mime_type,
        config={
            "temperature": 0.1,
            "max_output_tokens": DEFAULT_MAX_OUTPUT_TOKENS,
            "response_mime_type": "application/json",
        },
    )

    parsed_result = _parse_json_response(response)

    normalized_result = _validate_table_result(
        parsed_result
    )

    bbox = (
        list(table_bbox)
        if table_bbox is not None
        else None
    )

    result = {
        "record_id": str(uuid4()),
        **normalized_result,
        "document_id": document_id,
        "page_number": page_number,
        "region_id": region_id,
        "segment_id": region_id,
        "region_type": "table",
        "table_bbox": bbox,
        "bbox": bbox,
        "image_name": image_name,
        "model": "Gemini Vision",
    }

    logger.info(
        "Extraction completed: page=%s tables=%s status=%s",
        page_number,
        len(result["tables"]),
        result["extraction_status"],
    )

    return result



def extract_tables_from_images(
    image_sources: list,
    document_id: str | None = None,
    page_number: int | None = None,
) -> list[dict]:

    results = []

    for index, image_source in enumerate(
        image_sources,
        start=1,
    ):
        region_id = (
            f"page-{page_number}-region-{index}"
        )

        try:
            result = extract_table_from_image(
                image_source=image_source,
                document_id=document_id,
                page_number=page_number,
                region_id=region_id,
            )

            result["table_index"] = index
            results.append(result)

        except Exception as exc:
            logger.exception(
                "Table extraction failed for image %s",
                image_source,
            )

            try:
                image_name = Path(
                    str(image_source)
                ).name
            except Exception:
                image_name = None

            results.append(
                _build_failure_result(
                    document_id=document_id,
                    page_number=page_number,
                    region_id=region_id,
                    image_name=image_name,
                    error=str(exc),
                )
            )

    return results



def extract_tables_from_regions(
    regions: list[dict],
    document_id: str | None = None,
    page_number: int | None = None,
) -> list[dict]:

    results = []
    table_index = 0

    logger.info(
        "TABLE REGION INPUT | document=%s | page=%s | total_regions=%s",
        document_id,
        page_number,
        len(regions) if isinstance(regions, list) else 0,
    )

    if not isinstance(regions, list):
        logger.warning(
            "TABLE REGION INPUT INVALID | page=%s | type=%s",
            page_number,
            type(regions).__name__,
        )
        return results

    for region_index, region in enumerate(
        regions,
        start=1,
    ):
        if not isinstance(region, dict):
            logger.warning(
                "TABLE REGION SKIPPED | page=%s | index=%s | reason=invalid_region",
                page_number,
                region_index,
            )
            continue

        region_type = str(
            region.get("region_type")
            or region.get("label")
            or region.get("type")
            or ""
        ).lower().strip().replace("-", "_").replace(" ", "_")

        region_id = region.get(
            "region_id",
            f"page-{page_number}-region-{region_index}",
        )

        logger.info(
            "TABLE REGION CHECK | page=%s | region=%s | type=%s",
            page_number,
            region_id,
            region_type,
        )

        if "table" not in region_type:
            continue

        table_index += 1

        region_page_number = region.get(
            "page_number",
            page_number,
        )

        image_path = region.get(
            "region_image_path"
        )

        crop_status = region.get(
            "crop_status",
            "completed",
        )

        table_bbox = (
            region.get("bbox")
            or region.get("table_bbox")
        )

        image_name = (
            Path(str(image_path)).name
            if image_path
            else None
        )

        if crop_status != "completed":
            error_message = (
                f"Table crop was not completed: {crop_status}"
            )

            results.append(
                _build_failure_result(
                    document_id=document_id,
                    page_number=region_page_number,
                    region_id=region_id,
                    image_name=image_name,
                    error=error_message,
                    table_bbox=table_bbox,
                )
            )
            continue

        if not image_path:
            error_message = (
                "No region_image_path was provided."
            )

            results.append(
                _build_failure_result(
                    document_id=document_id,
                    page_number=region_page_number,
                    region_id=region_id,
                    image_name=None,
                    error=error_message,
                    table_bbox=table_bbox,
                )
            )
            continue

        try:
            result = extract_table_from_image(
                image_source=image_path,
                document_id=document_id,
                page_number=region_page_number,
                table_bbox=table_bbox,
                region_id=region_id,
            )

            result["table_index"] = table_index

            result["table_detection_method"] = (
                region.get("source")
                or region.get("table_detection_method")
            )

            result["segment_id"] = (
                region.get("segment_id")
                or region_id
            )

            logger.info(
                "TABLE EXTRACTION COMPLETED | document=%s | page=%s | region=%s | tables=%s | status=%s",
                document_id,
                region_page_number,
                region_id,
                len(result.get("tables", [])),
                result.get("extraction_status"),
            )

            results.append(result)

        except Exception as exc:
            logger.exception(
                "TABLE EXTRACTION FAILED | document=%s | page=%s | region=%s",
                document_id,
                region_page_number,
                region_id,
            )

            results.append(
                _build_failure_result(
                    document_id=document_id,
                    page_number=region_page_number,
                    region_id=region_id,
                    image_name=image_name,
                    error=str(exc),
                    table_bbox=table_bbox,
                )
            )

    successful_results = sum(
        1
        for result in results
        if result.get("extraction_status") == "completed"
    )

    failed_results = sum(
        1
        for result in results
        if result.get("extraction_status") == "failed"
    )

    total_extracted_tables = sum(
        len(result.get("tables", []))
        for result in results
        if isinstance(result.get("tables"), list)
    )

    logger.info(
        "TABLE EXTRACTION OUTPUT | document=%s | page=%s | extracted_regions=%s | successful=%s | failed=%s | total_tables=%s",
        document_id,
        page_number,
        len(results),
        successful_results,
        failed_results,
        total_extracted_tables,
    )

    return results


def _extract_serial_number(
    value: Any,
) -> tuple[int, ...] | None:

    if value is None:
        return None

    text = str(value).strip()

    if not text:
        return None

    match = re.match(
        r"^(\d+(?:\.\d+)*)\s*[\).:]?\s*$",
        text,
    )

    if not match:
        return None

    try:
        return tuple(
            int(part)
            for part in match.group(1).split(".")
        )
    except ValueError:
        return None


def _get_row_serial(
    row: Any,
) -> tuple[int, ...] | None:

    if isinstance(row, dict):
        cells = row.get("cells", [])
    elif isinstance(row, list):
        cells = row
    else:
        return None

    if not cells:
        return None

    return _extract_serial_number(cells[0])


def _get_serial_numbers(rows: list) -> list[tuple[int, ...]]:

    serial_numbers = []

    for row in rows:
        serial_number = _get_row_serial(row)

        if serial_number is not None:
            serial_numbers.append(serial_number)

    return serial_numbers



def _is_section_heading_row(row: Any) -> bool:

    if not isinstance(row, dict):
        return False

    if row.get("row_type") == "section_heading":
        return True

    cells = row.get("cells", [])

    if not isinstance(cells, list):
        return False

    values = [
        str(value).strip()
        for value in cells
        if value is not None and str(value).strip()
    ]

    if len(values) != 1:
        return False

    value = values[0]

    if re.match(
        r"^\d+(?:\.\d+)*\s+\S",
        value,
    ):
        return False

    if _extract_serial_number(value) is not None:
        return False

    if re.match(
        r"^(section|part)\s+[A-Z0-9]+",
        value,
        re.IGNORECASE,
    ):
        return True

    return False


def _get_section_heading(row: Any) -> str | None:

    if not isinstance(row, dict):
        return None

    cells = row.get("cells", [])

    if not isinstance(cells, list):
        return None

    values = [
        str(value).strip()
        for value in cells
        if value is not None and str(value).strip()
    ]

    if not values:
        return None

    return " ".join(values)




def _split_table_rows(
    table: dict,
) -> list[dict]:

    rows = _safe_list(table.get("rows"))

    if not rows:
        return [table]

    parts = []

    current_rows = []
    current_title = table.get("table_title")
    current_section = table.get("section_heading")

    def flush_current():
        nonlocal current_rows

        if not current_rows:
            return

        part = {
            **table,
            "record_id": str(uuid4()),
            "table_title": current_title,
            "section_heading": current_section,
            "rows": current_rows,
        }

        part["markdown_content"] = (
            _table_to_markdown(part)
        )

        parts.append(part)
        current_rows = []

    for row in rows:
        if _is_section_heading_row(row):
            heading = _get_section_heading(row)

            flush_current()

            if heading:
                current_title = heading
                current_section = heading

            continue

        current_rows.append(row)

    flush_current()

    return parts if parts else [table]




def _normalize_header_for_matching(
    header: Any,
) -> str:

    if header is None:
        return ""

    value = str(header).lower().strip()
    value = re.sub(r"\s+", " ", value)
    value = re.sub(r"[^a-z0-9 ]", "", value)

    return value


def _headers_match(
    first_headers: list,
    second_headers: list,
) -> bool:

    first = [
        _normalize_header_for_matching(item)
        for item in first_headers
    ]

    second = [
        _normalize_header_for_matching(item)
        for item in second_headers
    ]

    if not first or not second:
        return False

    if len(first) != len(second):
        return False

    matching = sum(
        1
        for left, right in zip(first, second)
        if (
            left == right
            or (
                left
                and right
                and SequenceMatcher(
                    None,
                    left,
                    right,
                ).ratio() >= 0.85
            )
        )
    )

    similarity = matching / max(
        len(first),
        len(second),
    )

    return similarity >= HEADER_MATCH_THRESHOLD



def _get_primary_table(
    extraction_result: dict,
) -> dict | None:

    tables = extraction_result.get("tables", [])

    if not isinstance(tables, list) or not tables:
        return None

    primary = tables[0]

    return primary if isinstance(primary, dict) else None


def _make_segment(
    extraction_result: dict,
    table: dict | None = None,
    table_index: int = 0,
    part_index: int = 0,
) -> dict:

    if table is None:
        table = _get_primary_table(extraction_result)

    if table is None:
        return {}

    page_number = extraction_result.get(
        "page_number"
    )

    region_id = extraction_result.get(
        "region_id"
    )

    segment_base = (
        extraction_result.get("segment_id")
        or region_id
        or f"page-{page_number}"
    )

    # Stable segment identifier for this source region/table part.
    segment_id = (
        f"{segment_base}-table-{table_index + 1}"
        f"-part-{part_index + 1}"
    )

    page_rows = []

    for row in _safe_list(table.get("rows")):
        if not isinstance(row, dict):
            continue

        page_row = {
            **row,
            "source_page": page_number,
        }

        page_rows.append(page_row)

    table_bbox = (
        extraction_result.get("table_bbox")
        or extraction_result.get("bbox")
    )

    segment = {
        "record_id": str(uuid4()),
        "segment_id": segment_id,
        "page_number": page_number,
        "region_id": region_id,
        "table_index": table_index + 1,
        "part_index": part_index + 1,
        "table_title": table.get("table_title"),
        "section_heading": table.get("section_heading"),
        "table_bbox": table_bbox,
        "bbox": table_bbox,
        "image_name": extraction_result.get("image_name"),
        "headers": list(table.get("headers", [])),
        "rows": page_rows,
        "notes": list(table.get("notes", [])),
        "footnotes": list(table.get("footnotes", [])),
        "confidence": table.get("confidence", "medium"),
        "source_record_id": table.get("record_id"),
    }

    segment["markdown_content"] = (
        _table_to_markdown(segment)
    )

    return segment


def _is_serial_continuation(
    previous_rows: list,
    current_rows: list,
) -> bool:

    previous_serials = _get_serial_numbers(
        previous_rows
    )

    current_serials = _get_serial_numbers(
        current_rows
    )

   
    if not previous_serials or not current_serials:
        return True

    previous_last = previous_serials[-1]
    current_first = current_serials[0]

   
    return current_first > previous_last


def _has_section_heading(rows: list) -> bool:

    if not rows:
        return False

    return _is_section_heading_row(rows[0])




def _normalize_section_name(value: Any) -> str:

    if value is None:
        return ""

    value = str(value).lower().strip()
    value = re.sub(r"\s+", " ", value)
    value = re.sub(r"[^a-z0-9 ]", "", value)

    return value


def _same_section(
    previous_segment: dict,
    current_segment: dict,
) -> bool:

    previous_section = _normalize_section_name(
        previous_segment.get("section_heading")
    )

    current_section = _normalize_section_name(
        current_segment.get("section_heading")
    )

    if previous_section and current_section:
        return previous_section == current_section

    previous_title = _normalize_section_name(
        previous_segment.get("table_title")
    )

    current_title = _normalize_section_name(
        current_segment.get("table_title")
    )

    # Compare titles only when both section headings
    # are unavailable.
    if not previous_section and not current_section:
        if previous_title and current_title:
            return previous_title == current_title

    # If one page lacks a heading, do not reject the
    # continuation based on missing metadata alone.
    return True



def _is_continued_table(
    previous_segment: dict,
    current_segment: dict,
) -> bool:

    previous_page = previous_segment.get(
        "page_number"
    )

    current_page = current_segment.get(
        "page_number"
    )

    if not isinstance(previous_page, int):
        return False

    if not isinstance(current_page, int):
        return False

    if current_page != previous_page + 1:
        return False

    if not _headers_match(
        previous_segment.get("headers", []),
        current_segment.get("headers", []),
    ):
        return False

    if not _same_section(
        previous_segment,
        current_segment,
    ):
        return False

    if _has_section_heading(
        current_segment.get("rows", [])
    ):
        return False

    return _is_serial_continuation(
        previous_segment.get("rows", []),
        current_segment.get("rows", []),
    )



def _lowest_confidence(
    first: str,
    second: str,
) -> str:

    confidence_order = {
        "high": 3,
        "medium": 2,
        "low": 1,
    }

    first = _normalize_confidence(first)
    second = _normalize_confidence(second)

    if confidence_order[first] <= confidence_order[second]:
        return first

    return second



def _region_sort_key(region_id: Any) -> tuple:

    if region_id is None:
        return (("", 0),)

    text = str(region_id)
    parts = re.split(r"(\d+)", text)

    return tuple(
        (part.lower(), int(part))
        if part.isdigit()
        else (part.lower(), 0)
        for part in parts
    )




def _make_source_region(segment: dict) -> dict:

    return {
        "page_number": segment.get("page_number"),
        "region_id": segment.get("region_id"),
        "segment_id": segment.get("segment_id"),
        "bbox": (
            segment.get("table_bbox")
            or segment.get("bbox")
        ),
    }




def group_continued_tables(
    extraction_results: list[dict],
) -> list[dict]:

    valid_segments = []

    for result in extraction_results:
        if not isinstance(result, dict):
            continue

        if result.get("extraction_status") != "completed":
            continue

        tables = result.get("tables", [])

        if not isinstance(tables, list):
            continue

        for table_index, table in enumerate(tables):
            if not isinstance(table, dict):
                continue

            logical_parts = _split_table_rows(table)

            for part_index, logical_part in enumerate(
                logical_parts
            ):
                segment = _make_segment(
                    extraction_result=result,
                    table=logical_part,
                    table_index=table_index,
                    part_index=part_index,
                )

                if not segment:
                    continue

                if not isinstance(
                    segment.get("page_number"),
                    int,
                ):
                    continue

                valid_segments.append(segment)

    valid_segments.sort(
        key=lambda item: (
            item["page_number"],
            _region_sort_key(item.get("region_id")),
            item.get("table_index", 0),
            item.get("part_index", 0),
        )
    )

    grouped_tables = []

    for segment in valid_segments:
        matched_group = None

        
        for group in reversed(grouped_tables):
            last_segment = group["segments"][-1]

            if _is_continued_table(
                previous_segment=last_segment,
                current_segment=segment,
            ):
                matched_group = group
                break

        if matched_group is None:
            logical_table = {
                "record_id": str(uuid4()),
                "table_id": str(uuid4()),

                "table_title": (
                    segment.get("section_heading")
                    or segment.get("table_title")
                ),

                "section_heading": segment.get(
                    "section_heading"
                ),

                "headers": list(
                    segment.get("headers", [])
                ),

                "rows": list(
                    segment.get("rows", [])
                ),

                "page_numbers": [
                    segment["page_number"]
                ],

                "start_page": segment["page_number"],
                "end_page": segment["page_number"],

                "segments": [segment],

                "source_regions": [
                    _make_source_region(segment)
                ],

                "notes": list(
                    segment.get("notes", [])
                ),

                "footnotes": list(
                    segment.get("footnotes", [])
                ),

                "confidence": segment.get(
                    "confidence",
                    "medium",
                ),
            }

            logical_table["markdown_content"] = (
                _table_to_markdown(logical_table)
            )

            grouped_tables.append(logical_table)
            continue

        matched_group["segments"].append(segment)

        if segment["page_number"] not in matched_group["page_numbers"]:
            matched_group["page_numbers"].append(
                segment["page_number"]
            )

        matched_group["source_regions"].append(
            _make_source_region(segment)
        )

        matched_group["rows"].extend(
            segment.get("rows", [])
        )

        matched_group["notes"].extend(
            segment.get("notes", [])
        )

        matched_group["footnotes"].extend(
            segment.get("footnotes", [])
        )

        matched_group["end_page"] = segment["page_number"]

        matched_group["confidence"] = _lowest_confidence(
            matched_group["confidence"],
            segment.get("confidence", "medium"),
        )

        matched_group["markdown_content"] = (
            _table_to_markdown(matched_group)
        )

    return grouped_tables



def build_document_tables(
    extraction_results: list[dict],
) -> dict:

    if not isinstance(extraction_results, list):
        extraction_results = []

    logical_tables = group_continued_tables(
        extraction_results
    )

    return {
        "record_id": str(uuid4()),

        "extraction_status": (
            "completed"
            if logical_tables
            else "no_tables_found"
        ),

        "total_logical_tables": len(
            logical_tables
        ),

        "total_table_segments": sum(
            len(table["segments"])
            for table in logical_tables
        ),

        "tables": logical_tables,

        "page_extractions": extraction_results,
    }
