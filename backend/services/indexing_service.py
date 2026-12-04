import logging
import mimetypes
import re
from difflib import SequenceMatcher
from pathlib import Path
from uuid import uuid4

from pymongo.errors import PyMongoError

from database import (
    documents_collection,
    pages_collection,
    page_index_trees_collection,
    visual_extractions_collection,
)

from services.pdf_service import extract_pages
from services.tree_service import build_page_index_tree
from services.document_formatting_service import format_document
from services.visual_service import extract_visual_content
from services.table_extraction_service import extract_tables_from_regions
from services.llm_service import generate_diagram_summary


logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent.parent

PREVIOUS_PAGE_BOTTOM_THRESHOLD = 0.60
NEXT_PAGE_TOP_THRESHOLD = 0.40

MIN_CONTINUATION_SCORE = 0.65
SECTION_UPPERCASE_RATIO = 0.80
MIN_SERIAL_RESTART_LEVEL = 2

GENERIC_TABLE_TITLES = {
    "table",
    "table1",
    "table2",
    "extractedtable",
    "untitled",
    "unknown",
}



def _new_index_id():
    return str(uuid4())


def _relative_image_path(image_path):
    """
    Convert an image path to a backend-relative path.

    The route layer resolves this path against BASE_DIR and
    restricts serving to the visual extraction storage folder.
    """
    if not image_path:
        return None

    try:
        path = Path(image_path).resolve()
        relative_path = path.relative_to(BASE_DIR.resolve())

        return relative_path.as_posix()

    except (ValueError, OSError, TypeError):
        logger.warning(
            "Could not convert image path to backend-relative path: %s",
            image_path,
        )
        return None


def _normalize_image_paths(record):
    if not isinstance(record, dict):
        return record

    result = dict(record)

    path_fields = (
        "file_path",
        "image_path",
        "region_image_path",
        "page_image_path",
    )

    for key in path_fields:
        path_value = result.get(key)

        if not isinstance(path_value, str) or not path_value.strip():
            continue

        try:
            path = Path(path_value)

            if path.is_absolute():
                relative_path = _relative_image_path(path)

                if relative_path:
                    result[key] = relative_path
            else:
                result[key] = path.as_posix()

        except (TypeError, ValueError, OSError):
            logger.warning(
                "Could not normalize image path field %s: %s",
                key,
                path_value,
            )

    return result


def _resolve_visual_image_path(image_path):
    """Resolve an indexed image path to an existing backend file."""
    if not isinstance(image_path, str) or not image_path.strip():
        return None

    try:
        path = Path(image_path)
        candidates = [path] if path.is_absolute() else [BASE_DIR / path, path]

        for candidate in candidates:
            resolved = candidate.resolve()
            if resolved.is_file():
                return resolved
    except (OSError, TypeError, ValueError):
        logger.exception("Could not resolve visual image path: %s", image_path)

    return None


def _get_visual_image_path(record):
    """Return the first usable image path from a visual record."""
    for field in (
        "region_image_path",
        "image_path",
        "file_path",
        "embedded_image_path",
        "path",
    ):
        value = record.get(field)
        if isinstance(value, str) and value.strip():
            return value
    return None


def _is_table_visual_record(record):
    """Prevent table crops from being sent to diagram summarization."""
    values = (
        record.get("region_type"),
        record.get("type"),
        record.get("block_type"),
        record.get("index_type"),
        record.get("label"),
        record.get("category"),
    )
    normalized = {
        re.sub(r"[^a-z0-9]", "", str(value or "").lower())
        for value in values
    }
    return any(
        value in {"table", "logicaltable", "tablesegment", "tableregion", "structuredtable"}
        or "table" in value
        for value in normalized
    )


def _build_diagram_context(record, page_number=None):
    """Build concise document context for Gemini Vision."""
    title = (
        record.get("title")
        or record.get("region_title")
        or record.get("image_name")
        or record.get("filename")
        or record.get("region_type")
        or "Document visual"
    )
    page = page_number or record.get("page_number")
    region_type = record.get("region_type") or record.get("type") or "visual"
    ocr_text = (
        record.get("ocr_text")
        or record.get("extracted_text")
        or ""
    )
    if isinstance(record.get("ocr"), dict):
        ocr_text = ocr_text or record["ocr"].get("text", "")
    elif isinstance(record.get("ocr"), str):
        ocr_text = ocr_text or record.get("ocr")

    parts = [f"Title or label: {title}", f"Visual type: {region_type}"]
    if page is not None:
        parts.append(f"PDF page: {page}")
    if ocr_text:
        parts.append(f"OCR text for context: {str(ocr_text)[:5000]}")
    parts.append(
        "Describe only information visible in the image. Explain components, "
        "labels, relationships, arrows, and process flow where present. Do not "
        "guess unreadable content. Return a useful, structured Markdown explanation."
    )
    return "\n".join(parts)


def _add_diagram_summary(record, page_number=None):
    """Attach a Gemini Vision Markdown summary without failing PDF indexing."""
    if not isinstance(record, dict):
        return record

    result = dict(record)
    if page_number is not None:
        result["page_number"] = page_number

    if _is_table_visual_record(result):
        result["summary_status"] = "not_applicable"
        return result

    existing_summary = (
        result.get("ai_description")
        or result.get("diagram_summary")
        or result.get("generated_description")
    )
    if isinstance(existing_summary, str) and existing_summary.strip():
        result["ai_description"] = existing_summary.strip()
        result["summary_status"] = result.get("summary_status", "completed")
        result["markdown_content"] = _build_visual_markdown(result)
        return result

    image_path = _get_visual_image_path(result)
    resolved_path = _resolve_visual_image_path(image_path)
    if resolved_path is None:
        result["summary_status"] = "skipped"
        result["summary_error"] = "Visual image file was not found."
        result["markdown_content"] = _build_visual_markdown(result)
        logger.warning(
            "Skipping diagram summary because image file is missing (page=%s, id=%s, path=%s)",
            result.get("page_number"),
            result.get("region_id") or result.get("index_id"),
            image_path,
        )
        return result

    try:
        image_bytes = resolved_path.read_bytes()
        if not image_bytes:
            raise ValueError("Visual image file is empty.")

        mime_type = mimetypes.guess_type(resolved_path.name)[0] or "image/png"
        summary = generate_diagram_summary(
            image_bytes=image_bytes,
            mime_type=mime_type,
            context=_build_diagram_context(result, page_number),
        )

        if not isinstance(summary, str) or not summary.strip():
            raise ValueError("Gemini returned an empty diagram summary.")

        result["ai_description"] = summary.strip()
        result["diagram_summary"] = summary.strip()
        result["summary_status"] = "completed"
        result.pop("summary_error", None)
        logger.info(
            "Generated diagram summary for page %s, visual %s",
            result.get("page_number"),
            result.get("region_id") or result.get("index_id"),
        )

    except Exception as exc:
        result["summary_status"] = "failed"
        result["summary_error"] = str(exc)[:1000]
        logger.exception(
            "Diagram summarization failed for page %s, visual %s; continuing indexing",
            result.get("page_number"),
            result.get("region_id") or result.get("index_id"),
        )

    result["markdown_content"] = _build_visual_markdown(result)
    return result


def _get_diagram_summary_counts(processed_pages):
    completed = 0
    failed = 0
    skipped = 0

    for page in processed_pages:
        for collection_name in ("regions", "embedded_images"):
            for record in _safe_list(page.get(collection_name)):
                status = record.get("summary_status")
                if status == "completed":
                    completed += 1
                elif status == "failed":
                    failed += 1
                elif status == "skipped":
                    skipped += 1

    return {
        "completed": completed,
        "failed": failed,
        "skipped": skipped,
    }


def _ensure_index_id(record):
    if not isinstance(record, dict):
        return record

    result = dict(record)

    if not result.get("index_id"):
        result["index_id"] = _new_index_id()

    return result


def _safe_list(value):
    return value if isinstance(value, list) else []


def _safe_dict(value):
    return value if isinstance(value, dict) else {}


def _safe_page_number(value, default=None):
    if isinstance(value, bool):
        return default

    try:
        page_number = int(value)

        if page_number > 0:
            return page_number

    except (TypeError, ValueError):
        pass

    return default


def _get_page_sort_key(record):
    """
    Sort page-level regions by page, vertical position,
    horizontal position, then stable region/table metadata.
    """
    page_number = _safe_page_number(
        record.get("page_number"),
        default=0,
    )

    bbox = record.get("bbox")

    y0 = 0.0
    x0 = 0.0

    if isinstance(bbox, (list, tuple)) and len(bbox) >= 4:
        try:
            x0 = float(bbox[0])
            y0 = float(bbox[1])
        except (TypeError, ValueError):
            pass

    return (
        page_number,
        y0,
        x0,
        str(record.get("region_id") or ""),
        int(record.get("table_index") or 0),
        int(record.get("section_index") or 0),
    )




TABLE_BLOCK_TYPES = {
    "table",
    "logical_table",
    "table_region",
    "table_segment",
    "structured_table",
}

TEXT_BLOCK_TYPES = {
    "paragraph",
    "text",
    "heading",
    "title",
    "subtitle",
    "list",
    "bullet",
    "numbered_list",
    "caption",
    "quote",
}


def _get_block_type(block):
    if not isinstance(block, dict):
        return "paragraph"

    value = (
        block.get("type")
        or block.get("block_type")
        or block.get("content_type")
        or "paragraph"
    )

    return str(value).strip().lower().replace("-", "_")


def _is_table_block(block):
    if not isinstance(block, dict):
        return False

    block_type = _get_block_type(block)

    if block_type in TABLE_BLOCK_TYPES:
        return True

    index_type = str(
        block.get("index_type") or ""
    ).strip().lower()

    return index_type in {
        "table",
        "table_segment",
        "logical_table",
    }


def _remove_markdown_table_lines(content):
    """
    Remove Markdown table rows from a text block.

    This prevents table content from appearing in both the
    document text index and the dedicated Table Index.
    """
    if not content:
        return ""

    lines = str(content).splitlines()
    result = []

    for line in lines:
        stripped = line.strip()

        is_pipe_row = (
            stripped.startswith("|")
            and stripped.endswith("|")
            and stripped.count("|") >= 2
        )

        is_separator_row = bool(
            re.fullmatch(
                r"\|?\s*:?-{2,}:?\s*"
                r"(\|\s*:?-{2,}:?\s*)+\|?",
                stripped,
            )
        )

        if is_pipe_row or is_separator_row:
            continue

        result.append(line)

    return "\n".join(result).strip()


def _get_block_content(block):
    if not isinstance(block, dict):
        return ""

    content = (
        block.get("content")
        or block.get("text")
        or block.get("value")
        or ""
    )

    if isinstance(content, list):
        content = "\n".join(
            str(item)
            for item in content
            if item is not None
        )

    if isinstance(content, dict):
        content = (
            content.get("text")
            or content.get("content")
            or content.get("value")
            or ""
        )

    return str(content or "").strip()



def _markdown_escape(value):
    if value is None:
        return ""

    return (
        str(value)
        .replace("\r\n", "\n")
        .replace("\r", "\n")
        .replace("|", "\\|")
        .replace("\n", "<br>")
        .strip()
    )


def _get_row_cells(row):
    if isinstance(row, dict):
        cells = (
            row.get("cells")
            or row.get("values")
            or []
        )

        return cells if isinstance(cells, list) else []

    if isinstance(row, list):
        return row

    return []


def _get_cell_text(value):
    if isinstance(value, dict):
        return (
            value.get("text")
            or value.get("value")
            or value.get("content")
            or ""
        )

    return value if value is not None else ""


def _build_table_markdown(table):
    table = _safe_dict(table)

    title = (
        table.get("table_title")
        or table.get("section_title")
        or table.get("title")
        or "Table"
    )

    headers = _safe_list(table.get("headers"))
    rows = _safe_list(table.get("rows"))

    lines = [f"### {title}", ""]

    if headers:
        header_cells = [
            _markdown_escape(_get_cell_text(value))
            for value in headers
        ]

        lines.append(
            "| " + " | ".join(header_cells) + " |"
        )

        lines.append(
            "| "
            + " | ".join(["---"] * len(header_cells))
            + " |"
        )

        for row in rows:
            cells = _get_row_cells(row)

            normalized_cells = [
                _markdown_escape(_get_cell_text(value))
                for value in cells
            ]

            if len(normalized_cells) < len(header_cells):
                normalized_cells.extend(
                    [""] * (
                        len(header_cells)
                        - len(normalized_cells)
                    )
                )

            normalized_cells = normalized_cells[
                :len(header_cells)
            ]

            lines.append(
                "| " + " | ".join(normalized_cells) + " |"
            )

    else:
        for row in rows:
            cells = _get_row_cells(row)

            lines.append(
                "- "
                + " | ".join(
                    _markdown_escape(_get_cell_text(value))
                    for value in cells
                )
            )

    return "\n".join(lines).strip()


def _build_visual_markdown(record):
    record = _safe_dict(record)

    title = (
        record.get("title")
        or record.get("region_type")
        or record.get("image_name")
        or record.get("filename")
        or "Visual content"
    )

    lines = [f"### {title}"]

    page_number = record.get("page_number")

    if page_number is not None:
        lines.append(f"Page: {page_number}")

    description = (
        record.get("ai_description")
        or record.get("description")
        or record.get("visual_description")
        or record.get("generated_description")
    )

    if description:
        lines.extend([
            "",
            f"Description: {description}",
        ])

    ocr_text = (
        record.get("ocr_text")
        or record.get("extracted_text")
    )

    if not ocr_text:
        ocr = record.get("ocr")

        if isinstance(ocr, dict):
            ocr_text = (
                ocr.get("text")
                or ocr.get("extracted_text")
            )
        elif isinstance(ocr, str):
            ocr_text = ocr

    if ocr_text:
        lines.extend([
            "",
            "Extracted text:",
            str(ocr_text),
        ])

    return "\n".join(lines).strip()


def _build_text_block_markdown(block):
    block = _safe_dict(block)

    block_type = _get_block_type(block)
    content = _get_block_content(block)

    if block_type in TABLE_BLOCK_TYPES:
        return ""

    if block_type in {"heading", "title"}:
        level = block.get("level", 2)

        try:
            level = max(1, min(int(level), 6))
        except (TypeError, ValueError):
            level = 2

        return f'{"#" * level} {content}'.strip()

    if block_type in {
        "list",
        "bullet",
        "numbered_list",
    }:
        items = block.get("items")

        if isinstance(items, list):
            return "\n".join(
                f"- {_get_cell_text(item)}"
                for item in items
            )

        return "\n".join(
            f"- {line.strip()}"
            for line in content.splitlines()
            if line.strip()
        )

    if block_type == "caption":
        return f"*{content}*" if content else ""

    return _remove_markdown_table_lines(content)


def _build_table_segment_markdown(segment):
    markdown = _build_table_markdown(segment)
    page_number = segment.get("page_number")

    if page_number is not None:
        return (
            f"<!-- Table segment: page {page_number} -->\n\n"
            f"{markdown}"
        )

    return markdown


# =========================================================
# EMBEDDED IMAGE INDEXING
# =========================================================

def _process_embedded_images(
    embedded_images,
    page_number=None,
):
    if not isinstance(embedded_images, list):
        return []

    processed_images = []

    for image in embedded_images:
        if not isinstance(image, dict):
            continue

        image_record = _normalize_image_paths(image)
        image_record = _ensure_index_id(image_record)

        image_record.setdefault(
            "index_type",
            "embedded_image",
        )

        if page_number is not None:
            image_record["page_number"] = page_number

        image_record = _add_diagram_summary(
            image_record,
            page_number=page_number,
        )

        processed_images.append(image_record)

    return processed_images

# =========================================================
# TEXT PDF COORDINATE MATCHING
# =========================================================

def _normalize_text_for_bbox_matching(value):
    """Normalize text so PDF line breaks and spacing do not affect matching."""
    if value is None:
        return ""

    value = str(value).lower()
    value = re.sub(r"\s+", " ", value)
    value = re.sub(r"[^a-z0-9]", "", value)

    return value.strip()


def _get_raw_block_text(block):
    """Read text from a raw PDF extraction block."""
    if not isinstance(block, dict):
        return ""

    value = (
        block.get("text")
        or block.get("content")
        or block.get("value")
        or ""
    )

    if isinstance(value, str) and value.strip():
        return value.strip()

    lines = block.get("lines")

    if isinstance(lines, list):
        parts = []

        for line in lines:
            if not isinstance(line, dict):
                continue

            spans = line.get("spans", [])

            if isinstance(spans, list):
                line_text = " ".join(
                    str(span.get("text", "")).strip()
                    for span in spans
                    if isinstance(span, dict)
                    and span.get("text")
                )

                if line_text:
                    parts.append(line_text)

        if parts:
            return "\n".join(parts).strip()

    return ""


def _get_valid_bbox(block):
    """Return a valid [x0, y0, x1, y1] bounding box."""
    if not isinstance(block, dict):
        return None

    bbox = (
        block.get("bbox")
        or block.get("bounding_box")
        or block.get("rect")
    )

    if isinstance(bbox, dict):
        bbox = [
            bbox.get("x0", bbox.get("left")),
            bbox.get("y0", bbox.get("top")),
            bbox.get("x1", bbox.get("right")),
            bbox.get("y1", bbox.get("bottom")),
        ]

    if not isinstance(bbox, (list, tuple)) or len(bbox) < 4:
        return None

    try:
        x0, y0, x1, y1 = [
            float(value)
            for value in bbox[:4]
        ]
    except (TypeError, ValueError):
        return None

    if x1 <= x0 or y1 <= y0:
        return None

    return [x0, y0, x1, y1]


def _get_page_lookup(extracted_pages):
    """Build a page-number lookup for the original PDF extraction."""
    page_lookup = {}

    for page_index, page in enumerate(
        _safe_list(extracted_pages)
    ):
        if not isinstance(page, dict):
            continue

        page_number = _safe_page_number(
            page.get("page_number"),
            default=page_index + 1,
        )

        page_lookup[page_number] = page

    return page_lookup


def _get_block_page_numbers(block):
    """Extract page numbers from a formatted block where available."""
    page_numbers = []

    if not isinstance(block, dict):
        return page_numbers

    page_number = _safe_page_number(
        block.get("page_number")
    )

    if page_number:
        page_numbers.append(page_number)

    for value in (
        block.get("pages"),
        block.get("page_numbers"),
    ):
        if not isinstance(value, list):
            continue

        for item in value:
            if isinstance(item, dict):
                item = item.get("page_number") or item.get("page")

            number = _safe_page_number(item)

            if number and number not in page_numbers:
                page_numbers.append(number)

    for segment in _safe_list(
        block.get("source_text_segments")
    ):
        if not isinstance(segment, dict):
            continue

        number = _safe_page_number(
            segment.get("page_number")
            or segment.get("page")
        )

        if number and number not in page_numbers:
            page_numbers.append(number)

    return page_numbers


def _get_matching_source_blocks(
    formatted_text,
    raw_blocks,
    minimum_score=0.60,
):
    """
    Match formatted text against original PDF blocks.

    Returns original blocks with their bounding boxes.
    """
    normalized_target = _normalize_text_for_bbox_matching(
        formatted_text
    )

    if len(normalized_target) < 4:
        return []

    matches = []

    for block_index, raw_block in enumerate(
        _safe_list(raw_blocks)
    ):
        if not isinstance(raw_block, dict):
            continue

        raw_text = _get_raw_block_text(raw_block)

        if not raw_text.strip():
            continue

        bbox = _get_valid_bbox(raw_block)

        if not bbox:
            continue

        normalized_source = _normalize_text_for_bbox_matching(
            raw_text
        )

        if not normalized_source:
            continue

        if normalized_source in normalized_target:
            score = 1.0

        elif normalized_target in normalized_source:
            score = (
                len(normalized_target)
                / max(len(normalized_source), 1)
            )

        else:
            score = SequenceMatcher(
                None,
                normalized_target,
                normalized_source,
            ).ratio()

        if score >= minimum_score:
            matches.append({
                "block_index": block_index,
                "text": raw_text,
                "bbox": bbox,
                "score": score,
                "block_id": raw_block.get("index_id"),
            })

    matches.sort(
        key=lambda item: (
            -item["score"],
            item["block_index"],
        )
    )

    unique_matches = []
    seen_bboxes = set()

    for match in matches:
        bbox_key = tuple(
            round(value, 2)
            for value in match["bbox"]
        )

        if bbox_key in seen_bboxes:
            continue

        seen_bboxes.add(bbox_key)
        unique_matches.append(match)

    unique_matches.sort(
        key=lambda item: item["block_index"]
    )

    return unique_matches


def _attach_text_pdf_coordinates(
    formatted_block,
    page_lookup,
):
    """
    Attach original PDF coordinates to one formatted text block.

    A formatted paragraph may correspond to multiple original
    PDF extraction blocks, so the result includes both bbox
    and bboxes.
    """
    if not isinstance(formatted_block, dict):
        return formatted_block

    result = dict(formatted_block)

    formatted_text = (
        _get_block_content(result)
        or result.get("source_text")
        or ""
    )

    if not formatted_text.strip():
        result["coordinate_status"] = "no_text"
        return result

    requested_pages = _get_block_page_numbers(result)

    if requested_pages:
        pages_to_search = [
            (page_number, page_lookup[page_number])
            for page_number in requested_pages
            if page_number in page_lookup
        ]
    else:
        pages_to_search = list(page_lookup.items())

    all_matches = []

    for page_number, page in pages_to_search:
        raw_blocks = _safe_list(
            page.get("blocks")
        )

        matches = _get_matching_source_blocks(
            formatted_text,
            raw_blocks,
        )

        for match in matches:
            all_matches.append({
                **match,
                "page_number": page_number,
                "coordinate_system": (
                    page.get("coordinate_system")
                    or "pymupdf_unrotated"
                ),
            })

    if not all_matches:
        result["coordinate_status"] = "not_found"
        result["bboxes"] = []
        result["source_block_ids"] = []
        return result

    all_matches.sort(
        key=lambda item: (
            -item["score"],
            item["page_number"],
            item["block_index"],
        )
    )

    best_score = all_matches[0]["score"]

    selected_matches = [
        match
        for match in all_matches
        if match["score"] >= max(0.60, best_score - 0.15)
    ]

    selected_matches.sort(
        key=lambda item: (
            item["page_number"],
            item["block_index"],
        )
    )

    bboxes = []
    source_block_ids = []
    matched_pages = []
    coordinate_systems = []

    for match in selected_matches:
        bbox = match["bbox"]

        bbox_record = {
            "page_number": match["page_number"],
            "bbox": bbox,
            "coordinate_system": match["coordinate_system"],
        }

        bboxes.append(bbox_record)

        block_id = match.get("block_id")

        if block_id and block_id not in source_block_ids:
            source_block_ids.append(block_id)

        if match["page_number"] not in matched_pages:
            matched_pages.append(match["page_number"])

        if match["coordinate_system"] not in coordinate_systems:
            coordinate_systems.append(
                match["coordinate_system"]
            )

    result["bboxes"] = bboxes
    result["source_block_ids"] = source_block_ids
    result["matched_pages"] = matched_pages
    result["coordinate_system"] = (
        coordinate_systems[0]
        if len(coordinate_systems) == 1
        else "mixed"
    )

    result["bbox"] = bboxes[0]["bbox"]

    result["coordinate_status"] = "matched"

    return result


def _add_text_index_ids(
    formatted_document,
    extracted_pages=None,
):
    """
    Assign persistent text index IDs and attach original PDF
    coordinates to formatted text blocks.
    """
    if not isinstance(formatted_document, dict):
        return formatted_document

    result = dict(formatted_document)

    blocks = _safe_list(
        result.get("formatted_content", [])
    )

    page_lookup = _get_page_lookup(
        extracted_pages or []
    )

    indexed_blocks = []
    document_markdown_parts = []

    for block in blocks:
        if not isinstance(block, dict):
            continue

        if _is_table_block(block):
            continue

        indexed_block = _ensure_index_id(
            dict(block)
        )

        indexed_block["index_type"] = "text"
        indexed_block["type"] = _get_block_type(
            indexed_block
        )

        block_markdown = _build_text_block_markdown(
            indexed_block
        )

        indexed_block["markdown_content"] = block_markdown

        if not block_markdown.strip():
            continue

        if page_lookup:
            indexed_block = _attach_text_pdf_coordinates(
                indexed_block,
                page_lookup,
            )
        else:
            indexed_block["coordinate_status"] = (
                "page_data_unavailable"
            )
            indexed_block["bboxes"] = []
            indexed_block["source_block_ids"] = []

        indexed_blocks.append(indexed_block)
        document_markdown_parts.append(block_markdown)

    result["formatted_content"] = indexed_blocks

    result["markdown_content"] = "\n\n".join(
        document_markdown_parts
    ).strip()

    return result

def _add_page_block_ids(pages):
    indexed_pages = []

    for page in pages:
        if not isinstance(page, dict):
            continue

        page_record = dict(page)

        blocks = _safe_list(
            page_record.get("blocks", [])
        )

        indexed_blocks = []

        for block in blocks:
            if not isinstance(block, dict):
                continue

            block_record = _ensure_index_id(dict(block))
            block_record["index_type"] = "raw_text"

            indexed_blocks.append(block_record)

        page_record["blocks"] = indexed_blocks
        indexed_pages.append(page_record)

    return indexed_pages




def _normalize_header(value):
    if value is None:
        return ""

    return re.sub(
        r"[^a-z0-9]",
        "",
        str(_get_cell_text(value)).lower(),
    )


def _get_table_headers(table):
    headers = _safe_list(
        _safe_dict(table).get("headers", [])
    )

    return [
        _normalize_header(header)
        for header in headers
    ]


def _get_column_count(table):
    table = _safe_dict(table)

    headers = _safe_list(table.get("headers", []))

    if headers:
        return len(headers)

    maximum = 0

    for row in _safe_list(table.get("rows", [])):
        maximum = max(
            maximum,
            len(_get_row_cells(row)),
        )

    return maximum


def _get_header_similarity(first_table, second_table):
    first_headers = _get_table_headers(first_table)
    second_headers = _get_table_headers(second_table)

    if not first_headers or not second_headers:
        return 0.0

    if len(first_headers) != len(second_headers):
        return 0.0

    similarities = []

    for first, second in zip(
        first_headers,
        second_headers,
    ):
        if not first and not second:
            similarities.append(1.0)
            continue

        if not first or not second:
            similarities.append(0.0)
            continue

        similarities.append(
            SequenceMatcher(
                None,
                first,
                second,
            ).ratio()
        )

    return sum(similarities) / len(similarities)




def _normalize_cell(value):
    if value is None:
        return ""

    return re.sub(
        r"\s+",
        " ",
        str(_get_cell_text(value)),
    ).strip()


def _get_row_text(row):
    return " ".join(
        text
        for text in (
            _normalize_cell(cell)
            for cell in _get_row_cells(row)
        )
        if text
    )


def _is_empty_data_row(row):
    return not any(
        _normalize_cell(cell)
        for cell in _get_row_cells(row)
    )




SERIAL_PATTERN = re.compile(
    r"^\s*(\d+(?:\.\d+)*)(?:\s*[.)])?\s*$"
)


def _get_row_serial(row):
    cells = _get_row_cells(row)

    if not cells:
        return None

    value = _normalize_cell(cells[0])

    if not value:
        return None

    match = SERIAL_PATTERN.match(value)

    return match.group(1) if match else None


def _get_serial_level(serial):
    if not serial:
        return 0

    return len(serial.split("."))


def _get_serial_root(serial):
    if not serial:
        return None

    try:
        return int(serial.split(".")[0])
    except (ValueError, TypeError):
        return None


def _is_serial_restart(previous_serial, current_serial):
    if not previous_serial or not current_serial:
        return False

    if current_serial != "1":
        return False

    previous_root = _get_serial_root(previous_serial)

    return (
        previous_root is not None
        and previous_root >= MIN_SERIAL_RESTART_LEVEL
    )


def _get_last_serial(table):
    rows = _safe_list(
        _safe_dict(table).get("rows", [])
    )

    for row in reversed(rows):
        serial = _get_row_serial(row)

        if serial:
            return serial

    return None


def _get_first_serial(table):
    rows = _safe_list(
        _safe_dict(table).get("rows", [])
    )

    for row in rows:
        serial = _get_row_serial(row)

        if serial:
            return serial

    return None


def _serials_are_compatible(
    previous_table,
    current_table,
):
    previous_serial = _get_last_serial(previous_table)
    current_serial = _get_first_serial(current_table)

    if not previous_serial or not current_serial:
        return True

    if _is_serial_restart(
        previous_serial,
        current_serial,
    ):
        return False

    previous_root = _get_serial_root(previous_serial)
    current_root = _get_serial_root(current_serial)

    if previous_root is None or current_root is None:
        return True

    return current_root >= previous_root


def _uppercase_ratio(text):
    letters = [
        char
        for char in text
        if char.isalpha()
    ]

    if not letters:
        return 0.0

    return sum(
        char.isupper()
        for char in letters
    ) / len(letters)


def _is_major_section_row(row):
    cells = _get_row_cells(row)

    if len(cells) < 2:
        return False

    first_cell = _normalize_cell(cells[0])
    second_cell = _normalize_cell(cells[1])

    if not first_cell or not second_cell:
        return False

    valid_identifier = bool(
        re.fullmatch(
            r"(?:[A-Z]|\d+(?:\.\d+)*)(?:[.)])?",
            first_cell,
        )
    )

    if not valid_identifier:
        return False

    if any(
        _normalize_cell(value)
        for value in cells[2:]
    ):
        return False

    if (
        _uppercase_ratio(second_cell)
        < SECTION_UPPERCASE_RATIO
    ):
        return False

    if not any(
        char.isalpha()
        for char in second_cell
    ):
        return False

    return len(second_cell) >= 3


def _get_section_title(row):
    if not _is_major_section_row(row):
        return None

    cells = _get_row_cells(row)

    return _normalize_cell(cells[1])


def _is_repeated_header_row(row, headers):
    if not isinstance(headers, list) or not headers:
        return False

    cells = _get_row_cells(row)

    if not cells:
        return False

    row_values = [
        _normalize_header(cell)
        for cell in cells
    ]

    header_values = [
        _normalize_header(header)
        for header in headers
    ]

    if len(row_values) != len(header_values):
        return False

    if not any(row_values) or not any(header_values):
        return False

    similarities = [
        (
            SequenceMatcher(
                None,
                first,
                second,
            ).ratio()
            if first and second
            else float(first == second)
        )
        for first, second in zip(
            row_values,
            header_values,
        )
    ]

    return (
        sum(similarities) / len(similarities)
    ) >= 0.80



def _split_table_into_logical_sections(table):
    """
    Split a detected table at clear section rows,
    repeated headers, or a top-level serial restart.
    """
    table = _safe_dict(table)

    rows = _safe_list(table.get("rows", []))

    if not rows:
        return [table]

    sections = []
    current_rows = []
    current_title = table.get("table_title")
    previous_serial = None

    def flush_section():
        nonlocal current_rows

        if not current_rows:
            return

        sections.append({
            **table,
            "rows": current_rows,
            "table_title": current_title,
        })

        current_rows = []

    for row in rows:
        if _is_empty_data_row(row):
            continue

        if _is_major_section_row(row):
            flush_section()

            current_title = _get_section_title(row)
            previous_serial = None

            logger.info(
                "Detected table section: %s",
                current_title,
            )
            continue

        if _is_repeated_header_row(
            row,
            table.get("headers", []),
        ):
            continue

        current_serial = _get_row_serial(row)

        if _is_serial_restart(
            previous_serial,
            current_serial,
        ):
            flush_section()
            previous_serial = None

        current_rows.append(row)

        if current_serial:
            previous_serial = current_serial

    flush_section()

    return sections or [table]


def _get_region_position(segment):
    bbox = segment.get("bbox")

    page_height = (
        segment.get("page_height")
        or segment.get("render_height")
    )

    if (
        not isinstance(bbox, (list, tuple))
        or len(bbox) != 4
        or not page_height
    ):
        return {
            "near_top": False,
            "near_bottom": False,
        }

    try:
        y0 = float(bbox[1])
        y1 = float(bbox[3])
        height = float(page_height)

        if height <= 0:
            raise ValueError("Invalid page height")

        return {
            "near_top": (
                y0 / height <= NEXT_PAGE_TOP_THRESHOLD
            ),
            "near_bottom": (
                y1 / height >= PREVIOUS_PAGE_BOTTOM_THRESHOLD
            ),
        }

    except (TypeError, ValueError):
        return {
            "near_top": False,
            "near_bottom": False,
        }



def _has_terminal_row(table):
    rows = _safe_list(
        _safe_dict(table).get("rows", [])
    )

    terminal_patterns = (
        r"\bgrand\s+total\b",
        r"\bend\s+of\s+table\b",
        r"\btable\s+ends?\b",
    )

    for row in rows[-2:]:
        text = _get_row_text(row).lower()

        if any(
            re.search(pattern, text)
            for pattern in terminal_patterns
        ):
            return True

    return False



def _collect_table_segments(processed_pages):
    segments = []

    for page in processed_pages:
        page = _safe_dict(page)

        page_number = _safe_page_number(
            page.get("page_number")
        )

        regions = {
            region.get("region_id"): region
            for region in _safe_list(
                page.get("regions", [])
            )
            if isinstance(region, dict)
            and region.get("region_id")
        }

        for extraction in _safe_list(
            page.get("tables", [])
        ):
            if not isinstance(extraction, dict):
                continue

            region_id = extraction.get("region_id")
            region = regions.get(region_id, {})

            extracted_tables = _safe_list(
                extraction.get("tables", [])
            )

            for table_index, table in enumerate(
                extracted_tables
            ):
                if not isinstance(table, dict):
                    continue

                logical_sections = (
                    _split_table_into_logical_sections(
                        table
                    )
                )

                for section_index, section in enumerate(
                    logical_sections
                ):
                    section = _safe_dict(section)

                    segment = {
                        "page_number": page_number,
                        "region_id": region_id,
                        "table_index": table_index + 1,
                        "section_index": section_index + 1,
                        "region_type": "table",
                        "bbox": (
                            region.get("bbox")
                            or extraction.get("table_bbox")
                            or extraction.get("bbox")
                        ),
                        "image_path": (
                            region.get("region_image_path")
                            or region.get("image_path")
                            or extraction.get("image_path")
                        ),
                        "image_name": (
                            extraction.get("image_name")
                            or region.get("image_name")
                        ),
                        "headers": _safe_list(
                            section.get("headers", [])
                        ),
                        "rows": _safe_list(
                            section.get("rows", [])
                        ),
                        "table_title": (
                            section.get("table_title")
                            or section.get("title")
                            or extraction.get("table_title")
                            or extraction.get("title")
                        ),
                        "confidence": section.get(
                            "confidence",
                            "medium",
                        ),
                        "notes": _safe_list(
                            section.get("notes", [])
                        ),
                        "footnotes": _safe_list(
                            section.get("footnotes", [])
                        ),
                        "extraction_status": extraction.get(
                            "extraction_status",
                            "unknown",
                        ),
                        "render_height": page.get(
                            "render_height"
                        ),
                        "page_height": page.get(
                            "page_height"
                        ),
                    }

                    if segment["rows"]:
                        segments.append(segment)

    segments.sort(key=_get_page_sort_key)

    return segments


def _normalize_title(title):
    if not title:
        return ""

    return re.sub(
        r"[^a-z0-9]",
        "",
        str(title).lower(),
    )


def _title_similarity(
    previous_segment,
    current_segment,
):
    previous_title = _normalize_title(
        previous_segment.get("table_title")
    )

    current_title = _normalize_title(
        current_segment.get("table_title")
    )

    if not previous_title or not current_title:
        return 0.5

    if previous_title == current_title:
        return 1.0

    if (
        previous_title in GENERIC_TABLE_TITLES
        or current_title in GENERIC_TABLE_TITLES
    ):
        return 0.60

    return SequenceMatcher(
        None,
        previous_title,
        current_title,
    ).ratio()


def _titles_are_compatible(
    previous_segment,
    current_segment,
):
    return (
        _title_similarity(
            previous_segment,
            current_segment,
        )
        >= 0.60
    )



def _get_serial_continuation_evidence(
    previous_segment,
    current_segment,
):
    previous_serial = _get_last_serial(
        previous_segment
    )

    current_serial = _get_first_serial(
        current_segment
    )

    if not previous_serial or not current_serial:
        return 0.5

    if _is_serial_restart(
        previous_serial,
        current_serial,
    ):
        return 0.0

    previous_root = _get_serial_root(
        previous_serial
    )

    current_root = _get_serial_root(
        current_serial
    )

    if previous_root is None or current_root is None:
        return 0.5

    if current_root < previous_root:
        return 0.0

    if current_root == previous_root:
        return 0.75

    return 1.0


def _is_continuation(
    previous_segment,
    current_segment,
):
    """
    Decide whether consecutive-page table segments belong
    to the same logical table.
    """
    previous_page = previous_segment.get(
        "page_number"
    )

    current_page = current_segment.get(
        "page_number"
    )

    if (
        not isinstance(previous_page, int)
        or not isinstance(current_page, int)
        or current_page != previous_page + 1
    ):
        return False

    previous_columns = _get_column_count(
        previous_segment
    )

    current_columns = _get_column_count(
        current_segment
    )

    if (
        not previous_columns
        or previous_columns != current_columns
    ):
        return False

    if _has_terminal_row(previous_segment):
        return False

    header_similarity = _get_header_similarity(
        previous_segment,
        current_segment,
    )

    previous_headers = _get_table_headers(
        previous_segment
    )

    current_headers = _get_table_headers(
        current_segment
    )

    title_similarity = _title_similarity(
        previous_segment,
        current_segment,
    )

    previous_position = _get_region_position(
        previous_segment
    )

    current_position = _get_region_position(
        current_segment
    )

    boundary_match = (
        previous_position["near_bottom"]
        and current_position["near_top"]
    )

    serial_evidence = (
        _get_serial_continuation_evidence(
            previous_segment,
            current_segment,
        )
    )

    headers_available = (
        bool(previous_headers)
        and bool(current_headers)
    )

    header_score = (
        header_similarity * 0.50
        if headers_available
        else 0.20
    )

    title_score = title_similarity * 0.15
    boundary_score = 0.20 if boundary_match else 0.0
    serial_score = serial_evidence * 0.15

    continuation_score = (
        header_score
        + title_score
        + boundary_score
        + serial_score
    )

    if serial_evidence == 0.0:
        return False

    if (
        headers_available
        and header_similarity < 0.35
        and not boundary_match
    ):
        return False

    if (
        title_similarity < 0.30
        and header_similarity < 0.85
    ):
        return False

    if (
        not _titles_are_compatible(
            previous_segment,
            current_segment,
        )
        and not (
            header_similarity >= 0.85
            and (
                boundary_match
                or serial_evidence >= 0.75
            )
        )
    ):
        return False

    return continuation_score >= MIN_CONTINUATION_SCORE



def _create_logical_table(
    table_id,
    first_segment,
):
    page_number = first_segment.get("page_number")

    return {
        "table_id": table_id,
        "index_id": _new_index_id(),
        "index_type": "table",
        "table_title": first_segment.get(
            "table_title"
        ),
        "start_page": page_number,
        "end_page": page_number,
        "page_numbers": (
            [page_number]
            if page_number is not None
            else []
        ),
        "continuation_status": "single_page",
        "headers": _safe_list(
            first_segment.get("headers", [])
        ),
        "rows": [],
        "segments": [],
        "confidence": first_segment.get(
            "confidence",
            "medium",
        ),
        "notes": [],
        "footnotes": [],
    }


def _append_table_segment(
    logical_table,
    segment,
):
    page_number = segment.get("page_number")
    region_id = segment.get("region_id")

    for row in _safe_list(segment.get("rows", [])):
        if isinstance(row, dict):
            row_copy = dict(row)

        elif isinstance(row, list):
            row_copy = {
                "row_label": None,
                "cells": row,
            }

        else:
            continue

        row_copy["page_number"] = page_number
        row_copy["region_id"] = region_id

        logical_table["rows"].append(row_copy)

    segment_record = {
        "index_id": _new_index_id(),
        "index_type": "table_segment",
        "page_number": page_number,
        "region_id": region_id,
        "table_index": segment.get("table_index"),
        "section_index": segment.get("section_index"),
        "bbox": segment.get("bbox"),
        "image_path": segment.get("image_path"),
        "image_name": segment.get("image_name"),
        "headers": _safe_list(
            segment.get("headers", [])
        ),
        "table_title": segment.get("table_title"),
        "row_count": len(
            _safe_list(segment.get("rows", []))
        ),
        "confidence": segment.get("confidence"),
        "extraction_status": segment.get(
            "extraction_status"
        ),
        "render_height": segment.get("render_height"),
        "page_height": segment.get("page_height"),
        "rows": _safe_list(segment.get("rows", [])),
    }

    segment_record["markdown_content"] = (
        _build_table_segment_markdown(
            segment_record
        )
    )

    logical_table["segments"].append(
        segment_record
    )

    if (
        page_number is not None
        and page_number not in logical_table["page_numbers"]
    ):
        logical_table["page_numbers"].append(
            page_number
        )

    if page_number is not None:
        logical_table["end_page"] = max(
            logical_table["end_page"] or page_number,
            page_number,
        )

    logical_table["notes"].extend(
        _safe_list(segment.get("notes", []))
    )

    logical_table["footnotes"].extend(
        _safe_list(segment.get("footnotes", []))
    )

    if len(logical_table["segments"]) > 1:
        logical_table["continuation_status"] = (
            "continued"
        )


def _group_cross_page_tables(processed_pages):
    """
    Group page-level segments into logical tables.

    Persistent IDs are assigned once during indexing.
    Retrieval routes only return these stored IDs.
    """
    segments = _collect_table_segments(
        processed_pages
    )

    logical_tables = []

    page_heights = {
        page.get("page_number"): (
            page.get("page_height")
            or page.get("render_height")
        )
        for page in processed_pages
        if isinstance(page, dict)
    }

    for segment in segments:
        matching_candidates = []

        for table_index, logical_table in enumerate(
            logical_tables
        ):
            if not logical_table["segments"]:
                continue

            previous_segment = (
                logical_table["segments"][-1]
            )

            if (
                previous_segment.get("page_number")
                != segment.get("page_number", 0) - 1
            ):
                continue

            previous_full_segment = {
                **previous_segment,
                "page_height": page_heights.get(
                    previous_segment.get("page_number")
                ),
            }

            if _is_continuation(
                previous_full_segment,
                segment,
            ):
                header_similarity = (
                    _get_header_similarity(
                        previous_full_segment,
                        segment,
                    )
                )

                title_similarity = (
                    _title_similarity(
                        previous_full_segment,
                        segment,
                    )
                )

                matching_candidates.append((
                    header_similarity,
                    title_similarity,
                    table_index,
                ))

        if matching_candidates:
            matching_candidates.sort(
                reverse=True
            )

            _, _, best_index = (
                matching_candidates[0]
            )

            logical_table = logical_tables[
                best_index
            ]

            _append_table_segment(
                logical_table,
                segment,
            )

            logger.info(
                "Grouped page %s table segment with %s",
                segment.get("page_number"),
                logical_table["table_id"],
            )

        else:
            table_id = (
                f"TABLE-{len(logical_tables) + 1:03d}"
            )

            logical_table = _create_logical_table(
                table_id,
                segment,
            )

            _append_table_segment(
                logical_table,
                segment,
            )

            logical_tables.append(
                logical_table
            )

    for logical_table in logical_tables:
        logical_table["page_numbers"] = sorted(
            set(logical_table["page_numbers"])
        )

        logical_table["markdown_content"] = (
            _build_table_markdown(
                logical_table
            )
        )

    return logical_tables



def _add_visual_index_ids(
    regions,
    page_number,
):
    if not isinstance(regions, list):
        return []

    processed_regions = []

    for region in regions:
        if not isinstance(region, dict):
            continue

        region_record = _normalize_image_paths(
            region
        )

        region_record = _ensure_index_id(
            region_record
        )

        region_record["index_type"] = (
            region_record.get("region_type")
            or "visual"
        )

        region_record["page_number"] = page_number

        region_record = _add_diagram_summary(
            region_record,
            page_number=page_number,
        )

        processed_regions.append(
            region_record
        )

    return processed_regions



def _extract_visual_data(
    pdf_bytes,
    document_id,
):
    """
    Extract visual regions and tables.

    Visual extraction is intentionally isolated from the
    normal text/PDF indexing pipeline.
    """
    try:
        visual_result = extract_visual_content(
            pdf_bytes=pdf_bytes,
            document_id=document_id,
        )

        if not isinstance(visual_result, dict):
            raise ValueError(
                "Visual extraction returned an invalid result."
            )

        visual_status = visual_result.get(
            "visual_status",
            "failed",
        )

        visual_pages = (
            visual_result.get("visual_pages")
            or visual_result.get("pages")
            or []
        )

        if not isinstance(visual_pages, list):
            visual_pages = []

        processed_pages = []
        total_embedded_images = 0

        for page_index, page in enumerate(
            visual_pages
        ):
            if not isinstance(page, dict):
                continue

            page_number = _safe_page_number(
                page.get("page_number"),
                default=page_index + 1,
            )

            regions = _safe_list(
                page.get("regions", [])
            )

            embedded_images = (
                _process_embedded_images(
                    page.get("embedded_images", []),
                    page_number=page_number,
                )
            )

            total_embedded_images += len(
                embedded_images
            )

            try:
                table_results = (
                    extract_tables_from_regions(
                        regions=regions,
                        document_id=document_id,
                        page_number=page_number,
                    )
                )

                if not isinstance(
                    table_results,
                    list,
                ):
                    table_results = []

            except Exception:
                logger.exception(
                    "Table extraction failed on page %s "
                    "of document %s",
                    page_number,
                    document_id,
                )

                table_results = []

            processed_regions = (
                _add_visual_index_ids(
                    regions,
                    page_number,
                )
            )

            actual_table_count = sum(
                len(
                    _safe_list(
                        result.get("tables", [])
                    )
                )
                for result in table_results
                if isinstance(result, dict)
            )

            page_image_path = (
                page.get("page_image_path")
                or page.get("image_path")
            )

            processed_pages.append({
                "page_number": page_number,
                "page_width": page.get("page_width"),
                "page_height": page.get("page_height"),
                "page_rotation": page.get("page_rotation"),
                "render_width": page.get("render_width"),
                "render_height": page.get("render_height"),
                "page_image_path": (
                    _relative_image_path(
                        page_image_path
                    )
                ),
                "regions": processed_regions,
                "tables": table_results,
                "total_regions": len(
                    processed_regions
                ),
                "total_tables": actual_table_count,
                "embedded_images": embedded_images,
                "embedded_image_count": len(
                    embedded_images
                ),
            })

            logger.info(
                "Processed visual page %s: regions=%s, "
                "table segments=%s, embedded images=%s",
                page_number,
                len(processed_regions),
                actual_table_count,
                len(embedded_images),
            )

        logical_tables = (
            _group_cross_page_tables(
                processed_pages
            )
        )

        total_regions = sum(
            page["total_regions"]
            for page in processed_pages
        )

        diagram_summary_counts = _get_diagram_summary_counts(
            processed_pages
        )

        if diagram_summary_counts["failed"]:
            diagram_summary_status = "partial"
        elif diagram_summary_counts["completed"]:
            diagram_summary_status = "completed"
        else:
            diagram_summary_status = "not_applicable"

        failed_pages = _safe_list(
            visual_result.get("failed_pages", [])
        )

        if failed_pages and visual_status == "completed":
            visual_status = "partial"

        if not processed_pages and visual_status != "failed":
            visual_status = "failed"

        return {
            "document_id": document_id,
            "visual_status": visual_status,
            "total_pages": visual_result.get(
                "total_pages",
                len(processed_pages),
            ),
            "processed_pages": visual_result.get(
                "processed_pages",
                len(processed_pages),
            ),
            "failed_pages": failed_pages,
            "total_regions": total_regions,
            "total_tables": len(logical_tables),
            "total_embedded_images": (
                total_embedded_images
            ),
            "diagram_summary_status": diagram_summary_status,
            "diagram_summaries_completed": diagram_summary_counts["completed"],
            "diagram_summaries_failed": diagram_summary_counts["failed"],
            "diagram_summaries_skipped": diagram_summary_counts["skipped"],
            # Canonical storage key used by routes.
            "pages": processed_pages,
            "logical_tables": logical_tables,
        }

    except Exception:
        logger.exception(
            "Visual extraction failed for document %s",
            document_id,
        )

        return {
            "document_id": document_id,
            "visual_status": "failed",
            "total_pages": 0,
            "processed_pages": 0,
            "failed_pages": [],
            "total_regions": 0,
            "total_tables": 0,
            "total_embedded_images": 0,
            "diagram_summary_status": "failed",
            "diagram_summaries_completed": 0,
            "diagram_summaries_failed": 0,
            "diagram_summaries_skipped": 0,
            "pages": [],
            "logical_tables": [],
        }



def _rollback_document(document_id):
    """
    Remove partial records if the primary document transaction
    fails. MongoDB transactions are not assumed to be enabled.
    """
    collections = (
        pages_collection,
        documents_collection,
        page_index_trees_collection,
        visual_extractions_collection,
    )

    for collection in collections:
        try:
            collection.delete_many({
                "document_id": document_id
            })

        except Exception:
            logger.exception(
                "Rollback failed for collection %s, document %s",
                getattr(collection, "name", "unknown"),
                document_id,
            )


def _store_primary_records(
    document_record,
    page_records,
    page_index_tree,
):
    document_id = document_record["document_id"]

    try:
        if page_records:
            pages_collection.insert_many(
                page_records,
                ordered=True,
            )

        documents_collection.insert_one(
            document_record
        )

        page_index_trees_collection.insert_one(
            page_index_tree
        )

    except Exception:
        logger.exception(
            "Primary indexing persistence failed for %s",
            document_id,
        )

        _rollback_document(document_id)
        raise


def _store_visual_records(
    document_id,
    visual_result,
):
    """
    Persist visual metadata separately.

    A visual persistence failure must not delete the original
    PDF, page text, formatted document, or PageIndex tree.
    """
    try:
        visual_extractions_collection.update_one(
            {"document_id": document_id},
            {"$set": visual_result},
            upsert=True,
        )

        return True

    except Exception:
        logger.exception(
            "Visual extraction metadata could not be stored "
            "for document %s",
            document_id,
        )

        return False



def index_pdf(
    filename: str,
    pdf_bytes: bytes,
) -> dict:
    """
    Index an uploaded PDF for the document analyser.

    Pipeline:
        1. Extract page text and metadata.
        2. Build the PageIndex hierarchy.
        3. Format document text.
        4. Extract visual regions and tables.
        5. Persist core document records.
        6. Persist visual records separately.

    Original PDF bytes are stored for the Preview endpoint.
    """
    if not isinstance(pdf_bytes, bytes) or not pdf_bytes:
        raise ValueError("PDF data is empty or invalid.")

    if not filename:
        filename = "document.pdf"

    document_id = str(uuid4())

  

    extracted_pages = extract_pages(
        pdf_bytes
    )

    if not isinstance(extracted_pages, list):
        raise ValueError(
            "PDF extraction returned an invalid page list."
        )

    total_pages = len(extracted_pages)

    if total_pages <= 0:
        raise ValueError(
            "No pages could be extracted from the PDF."
        )

    logger.info(
        "Extracted %s pages from %s",
        total_pages,
        filename,
    )

    extracted_pages = _add_page_block_ids(
        extracted_pages
    )

    document_record = {
        "document_id": document_id,
        "filename": filename,
        "total_pages": total_pages,
        "pdf_bytes": pdf_bytes,
    }

    page_records = [
        {
            **page,
            "document_id": document_id,
            "filename": filename,
        }
        for page in extracted_pages
        if isinstance(page, dict)
    ]


    page_index_tree = build_page_index_tree(
        document_id=document_id,
        filename=filename,
        pages=extracted_pages,
    )

    if not isinstance(page_index_tree, dict):
        raise ValueError(
            "PageIndex tree builder returned an invalid result."
        )

    page_index_tree["document_id"] = document_id

  

    try:
        formatted_document = format_document(
            filename=filename,
            pages=extracted_pages,
        )

        if not isinstance(formatted_document, dict):
            raise ValueError(
                "Document formatter returned an invalid result."
            )

        formatted_document = _add_text_index_ids(
            formatted_document,
            extracted_pages=extracted_pages,

        )

        document_record["formatted_document"] = (
            formatted_document
        )

        formatting_status = formatted_document.get(
            "formatting_status",
            "completed",
        )

    except Exception:
        logger.exception(
            "Document formatting failed for %s",
            filename,
        )

        formatting_status = "failed"

        document_record["formatted_document"] = {
            "document_title": filename.rsplit(
                ".",
                1,
            )[0],
            "total_pages": total_pages,
            "formatted_content": [],
            "markdown_content": "",
            "summary": "",
            "formatting_status": "failed",
        }


    visual_result = _extract_visual_data(
        pdf_bytes=pdf_bytes,
        document_id=document_id,
    )

  

    _store_primary_records(
        document_record=document_record,
        page_records=page_records,
        page_index_tree=page_index_tree,
    )

  

    visual_storage_success = _store_visual_records(
        document_id=document_id,
        visual_result=visual_result,
    )

    returned_visual_status = visual_result.get(
        "visual_status",
        "unknown",
    )

    if not visual_storage_success:
        returned_visual_status = (
            "storage_failed"
        )

   

    logger.info(
        "Document indexed: document_id=%s, pages=%s, "
        "formatting_status=%s, visual_status=%s, "
        "regions=%s, logical_tables=%s, embedded_images=%s, "
        "diagram_summaries_completed=%s, diagram_summaries_failed=%s",
        document_id,
        total_pages,
        formatting_status,
        returned_visual_status,
        visual_result.get("total_regions", 0),
        visual_result.get("total_tables", 0),
        visual_result.get(
            "total_embedded_images",
            0,
        ),
        visual_result.get("diagram_summaries_completed", 0),
        visual_result.get("diagram_summaries_failed", 0),
    )

    return {
        "document_id": document_id,
        "filename": filename,
        "total_pages": total_pages,
        "pages_stored": len(page_records),
        "formatting_status": formatting_status,
        "visual_status": returned_visual_status,
        "total_visual_regions": visual_result.get(
            "total_regions",
            0,
        ),
        "total_tables": visual_result.get(
            "total_tables",
            0,
        ),
        "total_embedded_images": visual_result.get(
            "total_embedded_images",
            0,
        ),
        "diagram_summary_status": visual_result.get(
            "diagram_summary_status",
            "not_applicable",
        ),
        "diagram_summaries_completed": visual_result.get(
            "diagram_summaries_completed",
            0,
        ),
        "diagram_summaries_failed": visual_result.get(
            "diagram_summaries_failed",
            0,
        ),
    }
