
import json
import logging
import re
from typing import Any
from uuid import uuid4

from services.llm_service import generate_content_with_retry


logger = logging.getLogger(__name__)


MAX_BATCH_CHARS = 12000
MAX_OUTPUT_TOKENS = 8192

MAX_SUMMARY_CHARS = 15000
MAX_SUMMARY_OUTPUT_TOKENS = 180

MAX_FORMATTING_DEPTH = 5
MIN_SPLIT_CHARS = 1500

def _clean_text(text: str) -> str:
    """Normalize extracted text without removing meaningful content."""

    if not isinstance(text, str):
        return ""

    text = text.replace("\x00", "")
    text = text.replace("\r\n", "\n")
    text = text.replace("\r", "\n")

    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def _normalize_for_matching(text: str) -> tuple[str, list[int]]:
    """
    Normalize text for matching while retaining a mapping to
    the original character positions.

    This allows formatted text to be matched against extracted
    PDF text even when whitespace or punctuation differs.
    """

    if not isinstance(text, str):
        return "", []

    normalized_chars = []
    original_positions = []

    for index, char in enumerate(text):

        if char.isalnum():

            normalized_chars.append(char.casefold())
            original_positions.append(index)

    return "".join(normalized_chars), original_positions


def _find_source_match(
    target_text: str,
    source_text: str,
    search_start: int = 0,
) -> dict | None:
    """
    Find formatted text inside its original extracted page text.

    Returns the exact original source substring and its character
    positions when a reliable match is found.
    """

    if not target_text or not source_text:
        return None

    normalized_target, _ = _normalize_for_matching(target_text)

    normalized_source, source_positions = (
        _normalize_for_matching(source_text)
    )

    if not normalized_target or not normalized_source:
        return None

    normalized_start = 0

    for index, original_position in enumerate(source_positions):

        if original_position >= search_start:
            normalized_start = index
            break

    else:
        return None

    match_position = normalized_source.find(
        normalized_target,
        normalized_start,
    )

    if match_position < 0:
        return None

    match_end = match_position + len(normalized_target)

    original_start = source_positions[match_position]
    original_end = source_positions[match_end - 1] + 1

    return {
        "text": source_text[original_start:original_end],
        "start": original_start,
        "end": original_end,
    }


def _get_block_text_segments(block: dict) -> list[str]:
    """Get the text portions of a formatted block."""

    block_type = block.get("type")

    if block_type in {"heading", "paragraph"}:

        content = block.get("content", "")

        return [content] if isinstance(content, str) and content.strip() else []

    if block_type == "list":

        items = block.get("items", [])

        return [
            item
            for item in items
            if isinstance(item, str) and item.strip()
        ]

    return []


def _attach_source_metadata(
    blocks: list[dict],
    batch: list[dict],
) -> list[dict]:
    """
    Attach original extracted text to formatted text blocks.

    The matching is performed against the source text supplied
    to Gemini for the same page.

    This metadata will later be used by indexing_service.py
    to map formatted blocks to PDF text coordinates.

    Tables are excluded because their visual coordinates are
    handled by the existing table extraction pipeline.
    """

    source_by_page: dict[int, list[dict]] = {}

    for unit_index, unit in enumerate(batch):

        page_number = unit.get("page_number")
        source_text = unit.get("text", "")

        if not isinstance(page_number, int):
            continue

        if not isinstance(source_text, str) or not source_text:
            continue

        source_by_page.setdefault(page_number, []).append({
            "unit_index": unit_index,
            "text": source_text,
            "cursor": 0,
        })

    for block in blocks:

        block_type = block.get("type")

        if block_type not in {"heading", "paragraph", "list"}:
            continue

        page_number = block.get("page")

        source_units = source_by_page.get(page_number, [])

        segments = _get_block_text_segments(block)

        matched_segments = []

        # Search through the source units in order.
        for segment in segments:

            matched = None
            matched_unit = None

            for source_unit in source_units:

                result = _find_source_match(
                    target_text=segment,
                    source_text=source_unit["text"],
                    search_start=source_unit["cursor"],
                )

                if result:

                    matched = result
                    matched_unit = source_unit
                    break

            if matched and matched_unit:

                matched_unit["cursor"] = matched["end"]

                matched_segments.append({
                    "text": matched["text"],
                    "unit_index": matched_unit["unit_index"],
                    "source_start": matched["start"],
                    "source_end": matched["end"],
                })

        block["source_text_segments"] = matched_segments

        block["source_text"] = "\n".join(
            item["text"]
            for item in matched_segments
        )

        block["source_match_status"] = (
            "matched"
            if len(matched_segments) == len(segments)
            and len(segments) > 0
            else "partially_matched"
            if matched_segments
            else "unmatched"
        )

    return blocks



def _split_long_page(
    page_number: int,
    text: str,
    max_chars: int = MAX_BATCH_CHARS,
) -> list[dict]:
    """Split exceptionally long pages into smaller units."""

    if len(text) <= max_chars:

        return [
            {
                "page_number": page_number,
                "text": text,
            }
        ]

    paragraphs = text.split("\n\n")

    units = []
    current_text = ""

    for paragraph in paragraphs:

        paragraph = paragraph.strip()

        if not paragraph:
            continue

        if len(paragraph) > max_chars:

            if current_text:

                units.append({
                    "page_number": page_number,
                    "text": current_text.strip(),
                })

                current_text = ""

            for start in range(0, len(paragraph), max_chars):

                units.append({
                    "page_number": page_number,
                    "text": paragraph[start:start + max_chars],
                })

            continue

        if (
            current_text
            and len(current_text) + len(paragraph) + 2 > max_chars
        ):

            units.append({
                "page_number": page_number,
                "text": current_text.strip(),
            })

            current_text = paragraph

        else:

            current_text = (
                f"{current_text}\n\n{paragraph}"
                if current_text
                else paragraph
            )

    if current_text:

        units.append({
            "page_number": page_number,
            "text": current_text.strip(),
        })

    return units


def _prepare_page_units(pages: list[dict]) -> list[dict]:
    """Prepare extracted PDF pages for formatting."""

    units = []

    for page in pages:

        page_number = page.get("page_number")

        if not isinstance(page_number, int):
            continue

        page_text = _clean_text(page.get("text", ""))

        if not page_text:
            continue

        page_units = _split_long_page(
            page_number=page_number,
            text=page_text,
        )

        units.extend(page_units)

    return units


def _create_batches(units: list[dict]) -> list[list[dict]]:
    """Group page units into manageable Gemini requests."""

    batches = []
    current_batch = []
    current_size = 0

    for unit in units:

        unit_size = len(unit["text"])

        if (
            current_batch
            and current_size + unit_size > MAX_BATCH_CHARS
        ):

            batches.append(current_batch)

            current_batch = []
            current_size = 0

        current_batch.append(unit)
        current_size += unit_size

    if current_batch:
        batches.append(current_batch)

    return batches

def _extract_json(response_text: str) -> dict:
    """Extract and parse JSON returned by Gemini."""

    if not response_text or not response_text.strip():

        raise ValueError(
            "Gemini returned an empty formatting response."
        )

    cleaned = response_text.strip()

    cleaned = re.sub(
        r"^```(?:json)?\s*",
        "",
        cleaned,
        flags=re.IGNORECASE,
    )

    cleaned = re.sub(
        r"\s*```$",
        "",
        cleaned,
    )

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

                raise ValueError(
                    "Gemini returned malformed or incomplete JSON."
                )

    if not isinstance(result, dict):

        raise ValueError(
            "Gemini formatting response must be a JSON object."
        )

    return result


def _escape_markdown_table_cell(value: Any) -> str:
    """Escape characters that could break Markdown table cells."""

    value = str(value)

    value = value.replace("|", "\\|")
    value = value.replace("\n", "<br>")

    return value


def _block_to_markdown(block: dict) -> str:
    """Convert one structured block into its Markdown representation."""

    if not isinstance(block, dict):
        return ""

    block_type = block.get("type")

    if block_type == "heading":

        level = block.get("level", 2)
        level = max(1, min(int(level), 6))

        return f"{'#' * level} {block.get('content', '')}"

    if block_type == "paragraph":

        return block.get("content", "")

    if block_type == "list":

        items = block.get("items", [])
        ordered = block.get("ordered", False)

        markdown_items = []

        for index, item in enumerate(items):

            prefix = f"{index + 1}." if ordered else "-"

            markdown_items.append(
                f"{prefix} {item}"
            )

        return "\n".join(markdown_items)

    if block_type == "table":

        headers = block.get("headers", [])
        rows = block.get("rows", [])

        markdown_parts = []

        if headers:

            header_cells = [
                f"**{_escape_markdown_table_cell(value)}**"
                for value in headers
            ]

            markdown_parts.append(
                "| " + " | ".join(header_cells) + " |"
            )

            markdown_parts.append(
                "| "
                + " | ".join(["---"] * len(headers))
                + " |"
            )

            for row in rows:

                normalized_row = [
                    _escape_markdown_table_cell(value)
                    for value in row
                ]

                normalized_row = (
                    normalized_row[:len(headers)]
                    + [""] * max(
                        0,
                        len(headers) - len(normalized_row),
                    )
                )

                markdown_parts.append(
                    "| " + " | ".join(normalized_row) + " |"
                )

        else:

            for row in rows:

                markdown_parts.append(
                    "| "
                    + " | ".join(
                        _escape_markdown_table_cell(value)
                        for value in row
                    )
                    + " |"
                )

        return "\n".join(markdown_parts)

    return ""


def _blocks_to_markdown(blocks: list[dict]) -> str:
    """Convert structured document blocks into document-level Markdown."""

    markdown_parts = []

    for block in blocks:

        block_markdown = _block_to_markdown(block)

        if block_markdown:
            markdown_parts.append(block_markdown)

    return "\n\n".join(markdown_parts).strip()



def _normalize_block(
    block: dict,
    allowed_pages: set[int],
) -> dict | None:
    """Validate and normalize a generated document block."""

    if not isinstance(block, dict):
        return None

    block_type = block.get("type")

    allowed_types = {
        "heading",
        "paragraph",
        "list",
        "table",
    }

    if block_type not in allowed_types:
        return None

    try:

        page_number = int(block.get("page", 0))

    except (TypeError, ValueError):
        return None

    if page_number not in allowed_pages:
        return None

    normalized_block = None

  

    if block_type == "heading":

        content = block.get("content")

        if not isinstance(content, str) or not content.strip():
            return None

        try:

            level = int(block.get("level", 2))

        except (TypeError, ValueError):
            level = 2

        level = max(1, min(level, 6))

        normalized_block = {
            "type": "heading",
            "level": level,
            "content": content.strip(),
            "page": page_number,
        }


    elif block_type == "paragraph":

        content = block.get("content")

        if not isinstance(content, str) or not content.strip():
            return None

        normalized_block = {
            "type": "paragraph",
            "content": content.strip(),
            "page": page_number,
        }


    elif block_type == "list":

        items = block.get("items")

        if not isinstance(items, list):
            return None

        normalized_items = [
            item.strip()
            for item in items
            if isinstance(item, str) and item.strip()
        ]

        if not normalized_items:
            return None

        normalized_block = {
            "type": "list",
            "ordered": bool(block.get("ordered", False)),
            "items": normalized_items,
            "page": page_number,
        }



    elif block_type == "table":

        headers = block.get("headers", [])
        rows = block.get("rows", [])

        if not isinstance(headers, list):
            return None

        if not isinstance(rows, list):
            return None

        normalized_headers = [
            str(value).strip()
            for value in headers
        ]

        normalized_rows = []

        for row in rows:

            if not isinstance(row, list):
                continue

            normalized_rows.append([
                str(value).strip()
                for value in row
            ])

        if not normalized_headers and not normalized_rows:
            return None

        normalized_block = {
            "type": "table",
            "headers": normalized_headers,
            "rows": normalized_rows,
            "page": page_number,
        }

    if not normalized_block:
        return None

 

    normalized_block["record_id"] = str(uuid4())

    normalized_block["markdown_content"] = (
        _block_to_markdown(normalized_block)
    )

    return normalized_block


def _normalize_blocks(
    blocks: Any,
    allowed_pages: set[int],
) -> list[dict]:
    """Validate all generated blocks."""

    if not isinstance(blocks, list):
        return []

    normalized_blocks = []

    for block in blocks:

        normalized = _normalize_block(
            block=block,
            allowed_pages=allowed_pages,
        )

        if normalized:
            normalized_blocks.append(normalized)

    return normalized_blocks



def _build_formatting_prompt(
    filename: str,
    batch: list[dict],
) -> str:
    """Build the Gemini prompt for document formatting."""

    page_content = []

    for unit in batch:

        page_content.append(
            f"""
--- PAGE {unit['page_number']} ---

{unit['text']}
"""
        )

    source_text = "\n".join(page_content)

    prompt = f"""
You are an expert document structure and formatting engine.

Transform the extracted PDF text into a clean, readable,
structured document representation.

The document may be a business report, research paper,
technical document, invoice, bill, contract, manual,
financial statement, proposal or general document.

DOCUMENT NAME:
{filename}

SOURCE CONTENT:
{source_text}

YOUR TASK:

Identify the document structure and represent it using JSON blocks.

SUPPORTED BLOCK TYPES:

1. HEADING

Use for document titles, section headings and subheadings.

Structure:
{{
    "type": "heading",
    "level": 1,
    "content": "Heading text",
    "page": 1
}}

Heading levels:
- 1: Main document title
- 2: Major sections
- 3: Subsections
- 4 to 6: Deeper subsections

2. PARAGRAPH

Use for normal paragraphs, descriptions and explanations.

Structure:
{{
    "type": "paragraph",
    "content": "Paragraph text",
    "page": 1
}}

3. LIST

Use for numbered lists and bullet lists.

Structure:
{{
    "type": "list",
    "ordered": false,
    "items": ["First item", "Second item"],
    "page": 1
}}

4. TABLE

Use for tabular information.

Structure:
{{
    "type": "table",
    "headers": ["Column 1", "Column 2"],
    "rows": [
        ["Value 1", "Value 2"],
        ["Value 3", "Value 4"]
    ],
    "page": 1
}}

IMPORTANT RULES:

1. Preserve the original meaning and information.
2. Do not invent facts, values, names or headings.
3. Do not remove important information.
4. Preserve numbers, dates, amounts, identifiers and technical terms.
5. Preserve the original sequence of the document.
6. Use the page number provided in the source.
7. Do not create content for pages not included in this request.
8. Do not assume every document follows a standard structure.
9. Identify headings based on context, not merely because a sentence
   is short or written in capital letters.
10. Do not convert normal paragraphs into headings unnecessarily.
11. Reconstruct tables only when sufficient evidence exists.
12. Never invent missing table values.
13. Keep list items in their original order.
14. If OCR text is unclear, preserve available text rather than guessing.
15. Include all meaningful source content.
16. For tables, distinguish column headings from ordinary cell values.

Return ONLY valid JSON in this format:

{{
    "blocks": [
        {{
            "type": "heading",
            "level": 1,
            "content": "Document title",
            "page": 1
        }},
        {{
            "type": "paragraph",
            "content": "Document paragraph.",
            "page": 1
        }}
    ]
}}

Do not include Markdown fences or explanations.
"""

    return prompt


def _create_fallback_blocks(
    batch: list[dict],
) -> list[dict]:
    """Preserve extracted content as paragraph blocks if Gemini fails."""

    fallback_blocks = []

    for unit in batch:

        text = _clean_text(unit.get("text", ""))

        if not text:
            continue

        paragraphs = text.split("\n\n")

        for paragraph in paragraphs:

            paragraph = paragraph.strip()

            if not paragraph:
                continue

            fallback_blocks.append({
                "type": "paragraph",
                "content": paragraph,
                "page": unit["page_number"],
            })

    return fallback_blocks



def _split_formatting_unit(unit: dict) -> list[dict]:
    """Split a long page unit into two smaller units."""

    text = unit.get("text", "")

    if len(text) <= 1:
        return [unit]

    midpoint = len(text) // 2

    split_position = text.rfind(" ", 0, midpoint)

    if split_position <= 0:
        split_position = text.find(" ", midpoint)

    if split_position <= 0:
        split_position = midpoint

    first_text = text[:split_position].strip()
    second_text = text[split_position:].strip()

    result = []

    if first_text:

        result.append({
            "page_number": unit["page_number"],
            "text": first_text,
        })

    if second_text:

        result.append({
            "page_number": unit["page_number"],
            "text": second_text,
        })

    return result


def _format_batch(
    filename: str,
    batch: list[dict],
    depth: int = 0,
) -> tuple[list[dict], bool]:
    """
    Format a batch using Gemini.

    If formatting fails, recursively divide the batch.

    Returns:
        (formatted_blocks, used_fallback)
    """

    allowed_pages = {
        unit["page_number"]
        for unit in batch
    }

    prompt = _build_formatting_prompt(
        filename=filename,
        batch=batch,
    )

    try:

        response = generate_content_with_retry(
            prompt,
            config={
                "response_mime_type": "application/json",
                "temperature": 0.2,
                "max_output_tokens": MAX_OUTPUT_TOKENS,
            },
        )

        response_text = getattr(response, "text", None)

        parsed_response = _extract_json(response_text)

        blocks = _normalize_blocks(
            blocks=parsed_response.get("blocks"),
            allowed_pages=allowed_pages,
        )

        if not blocks:

            raise ValueError(
                "Gemini returned no valid document blocks."
            )

        logger.info(
            "Successfully formatted pages %s",
            sorted(allowed_pages),
        )

        blocks = _attach_source_metadata(
            blocks=blocks,
            batch=batch,
        )

        return blocks, False

    except Exception:

        logger.warning(
            "Formatting failed for pages %s at retry depth %s.",
            sorted(allowed_pages),
            depth,
            exc_info=True,
        )

    if depth < MAX_FORMATTING_DEPTH:

        smaller_batches = []

        if len(batch) > 1:

            midpoint = len(batch) // 2

            smaller_batches = [
                batch[:midpoint],
                batch[midpoint:],
            ]

        elif (
            len(batch) == 1
            and len(batch[0].get("text", "")) > MIN_SPLIT_CHARS
        ):

            smaller_units = _split_formatting_unit(batch[0])

            if len(smaller_units) > 1:

                smaller_batches = [
                    [unit]
                    for unit in smaller_units
                ]

        if smaller_batches:

            recovered_blocks = []
            used_fallback = False

            for smaller_batch in smaller_batches:

                blocks, batch_used_fallback = _format_batch(
                    filename=filename,
                    batch=smaller_batch,
                    depth=depth + 1,
                )

                recovered_blocks.extend(blocks)

                if batch_used_fallback:
                    used_fallback = True

            return recovered_blocks, used_fallback


    logger.warning(
        "Using extracted text fallback for pages %s.",
        sorted(allowed_pages),
    )

    fallback_blocks = _create_fallback_blocks(batch)

    fallback_blocks = _attach_source_metadata(
        blocks=fallback_blocks,
        batch=batch,
    )

    return fallback_blocks, True



def _get_document_title(
    filename: str,
    blocks: list[dict],
) -> str:
    """Identify the document title from the generated structure."""

    for block in blocks:

        if (
            block.get("type") == "heading"
            and block.get("level") == 1
        ):

            return block["content"]

    for block in blocks:

        if block.get("type") == "heading":
            return block["content"]

    return filename.rsplit(".", 1)[0]



def _create_document_summary(
    blocks: list[dict],
) -> str:
    """
    Generate one concise document-level summary.

    Target: 2-3 sentences and approximately 60 words.
    """

    text_parts = []

    for block in blocks:

        if block["type"] == "heading":
            text_parts.append(block["content"])

        elif block["type"] == "paragraph":
            text_parts.append(block["content"])

        elif block["type"] == "list":
            text_parts.extend(block["items"])

        elif block["type"] == "table":

            text_parts.extend(block.get("headers", []))

            for row in block.get("rows", []):
                text_parts.append(" | ".join(row))

    document_text = "\n".join(text_parts).strip()

    if not document_text:
        return "No document summary available."

    document_text = document_text[:MAX_SUMMARY_CHARS]

    prompt = f"""
You are an expert document summarization assistant.

Summarize the following document.

STRICT REQUIREMENTS:

1. Write only 2 to 3 sentences.
2. Keep the summary within approximately 60 words.
3. Explain the main purpose and important topics.
4. Mention important findings or key information when relevant.
5. Do not introduce information that is not in the document.
6. Avoid unnecessary introductions and repetition.
7. Do not return headings or bullet points.
8. Return only the summary.

DOCUMENT CONTENT:

{document_text}
"""

    try:

        response = generate_content_with_retry(
            prompt,
            config={
                "temperature": 0.2,
                "max_output_tokens": MAX_SUMMARY_OUTPUT_TOKENS,
            },
        )

        summary = getattr(response, "text", None)

        if summary and summary.strip():

            summary = summary.strip()

            words = summary.split()

            if len(words) > 75:

                summary = " ".join(
                    words[:75]
                ).rstrip(" ,;:-")

            return summary

    except Exception:

        logger.exception(
            "Could not generate the document summary."
        )

    fallback_words = document_text.split()

    if fallback_words:
        return " ".join(fallback_words[:60])

    return "No document summary available."



def format_document(
    filename: str,
    pages: list[dict],
) -> dict:
    """
    Generate a structured, human-readable representation
    of an uploaded PDF.

    Every formatted block contains:
        - record_id
        - type
        - page
        - markdown_content
        - type-specific structured content

    Text blocks additionally contain:
        - source_text
        - source_text_segments
        - source_match_status

    Document-level output contains:
        - document_title
        - total_pages
        - formatted_content
        - markdown_content
        - summary
        - formatting_status
    """

    if not isinstance(filename, str) or not filename.strip():
        raise ValueError("Document filename cannot be empty")

    if not isinstance(pages, list):
        raise TypeError("pages must be a list")

    total_pages = len(pages)

    if not pages:

        return {
            "document_title": filename,
            "total_pages": 0,
            "formatted_content": [],
            "markdown_content": "",
            "summary": "No document summary available.",
            "formatting_status": "empty",
        }

    logger.info(
        "Starting document formatting for %s (%s pages)",
        filename,
        total_pages,
    )

    page_units = _prepare_page_units(pages)

    if not page_units:

        return {
            "document_title": filename.rsplit(".", 1)[0],
            "total_pages": total_pages,
            "formatted_content": [],
            "markdown_content": "",
            "summary": "No readable text was extracted from this document.",
            "formatting_status": "empty",
        }

    batches = _create_batches(page_units)

    all_blocks = []

    successful_batches = 0
    fallback_batches = 0

    for batch_number, batch in enumerate(batches, start=1):

        logger.info(
            "Formatting batch %s/%s for %s",
            batch_number,
            len(batches),
            filename,
        )

        blocks, used_fallback = _format_batch(
            filename=filename,
            batch=batch,
        )

        if blocks:

            all_blocks.extend(blocks)

            if used_fallback:
                fallback_batches += 1
            else:
                successful_batches += 1


    for block in all_blocks:

        if not block.get("record_id"):
            block["record_id"] = str(uuid4())

        block["markdown_content"] = _block_to_markdown(block)

    markdown_content = _blocks_to_markdown(all_blocks)

    document_title = _get_document_title(
        filename=filename,
        blocks=all_blocks,
    )

    summary = _create_document_summary(
        blocks=all_blocks,
    )

  

    if fallback_batches == 0:
        formatting_status = "completed"

    elif successful_batches > 0:
        formatting_status = "partially_completed"

    else:
        formatting_status = "fallback"

    formatted_document = {
        "document_title": document_title,
        "total_pages": total_pages,
        "formatted_content": all_blocks,
        "markdown_content": markdown_content,
        "summary": summary,
        "formatting_status": formatting_status,
    }

    logger.info(
        "Document formatting completed for %s. "
        "Generated %s blocks across %s batches. "
        "Successful batches: %s, fallback batches: %s, status: %s",
        filename,
        len(all_blocks),
        len(batches),
        successful_batches,
        fallback_batches,
        formatting_status,
    )

    return formatted_document
