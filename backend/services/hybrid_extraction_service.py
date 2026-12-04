
import re
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import pymupdf

from services.ocr_service import extract_text_from_image


# =========================================================
# CONFIGURATION
# =========================================================

MIN_NATIVE_TEXT_LENGTH = 30

RENDER_SCALE = 2

# Header words used to identify likely table header rows.
TABLE_HEADER_KEYWORDS = {
    "sr",
    "no",
    "sno",
    "serial",
    "item",
    "items",
    "description",
    "qty",
    "quantity",
    "uom",
    "unit",
    "rate",
    "amount",
    "total",
    "value",
    "price",
}

# Recognizes numeric serial numbers such as:
# 1, 1.1, 1.2, 7.3.7, 10.10
SERIAL_NUMBER_PATTERN = re.compile(
    r"^\s*(\d+(?:\.\d+)*)\s*[.)]?\s*"
)

# Recognizes alphabetic section identifiers such as:
# A, B, C
ALPHA_SECTION_PATTERN = re.compile(
    r"^\s*([A-Z])\s*[.)\-:]?\s+(.+)$"
)


# =========================================================
# GENERAL HELPERS
# =========================================================

def _normalize_text(value: str) -> str:
    """Normalize text for structural comparison."""

    return re.sub(
        r"\s+",
        " ",
        str(value or ""),
    ).strip()


def _get_serial_number(text: str) -> str | None:
    """
    Extract a leading serial number.

    Examples:
        1.1  Pump                  -> 1.1
        7.3.7 RO CIP Tank          -> 7.3.7
        10.10 Static Mixer         -> 10.10
    """

    text = _normalize_text(text)

    match = SERIAL_NUMBER_PATTERN.match(text)

    if not match:
        return None

    return match.group(1)


def _get_alpha_section(text: str) -> dict | None:
    """
    Detect alphabetic section labels.

    Example:
        B ELECTRICAL
        A MECHANICAL
    """

    text = _normalize_text(text)

    match = ALPHA_SECTION_PATTERN.match(text)

    if not match:
        return None

    label = match.group(1)
    title = match.group(2).strip()

    if not title:
        return None

    return {
        "section_label": label,
        "section_title": title,
    }


def _is_likely_table_header(text: str) -> bool:
    """
    Detect likely table header lines.

    This is a candidate detector, not a final table classifier.
    """

    normalized = _normalize_text(text).lower()

    if not normalized:
        return False

    words = re.findall(r"[a-z]+", normalized)

    matched_keywords = {
        word
        for word in words
        if word in TABLE_HEADER_KEYWORDS
    }

    # Require multiple table-related terms to avoid
    # treating ordinary document text as a table header.
    return len(matched_keywords) >= 2


def _is_uppercase_heading_candidate(text: str) -> bool:
    """
    Identify possible major section headings.

    A candidate must contain alphabetic characters and
    predominantly uppercase text.

    Final section classification should also consider
    serial-number patterns and document context.
    """

    text = _normalize_text(text)

    if len(text) < 2:
        return False

    letters = [
        character
        for character in text
        if character.isalpha()
    ]

    if not letters:
        return False

    uppercase_count = sum(
        character.isupper()
        for character in letters
    )

    uppercase_ratio = uppercase_count / len(letters)

    return uppercase_ratio >= 0.85


def _build_line_hints(text: str) -> dict:
    """
    Generate structural hints for downstream table grouping.
    """

    text = _normalize_text(text)

    serial_number = _get_serial_number(text)

    alpha_section = _get_alpha_section(text)

    header_candidate = _is_likely_table_header(text)

    uppercase_heading = _is_uppercase_heading_candidate(text)

    return {
        "serial_number": serial_number,

        "has_serial_number": serial_number is not None,

        "is_header_candidate": header_candidate,

        "is_uppercase_heading_candidate": uppercase_heading,

        "alpha_section": alpha_section,

        "is_alpha_section_candidate": (
            alpha_section is not None
            and uppercase_heading
        ),
    }


# =========================================================
# OCR BOUNDING BOX MAPPING
# =========================================================

def _map_ocr_bbox_to_pdf(
    bbox: list,
    page_width: float,
    page_height: float,
    image_width: int,
    image_height: int,
) -> list | None:
    """
    Convert OCR image-pixel coordinates into PDF page-point
    coordinates.
    """

    if not bbox or len(bbox) != 4:
        return None

    if image_width <= 0 or image_height <= 0:
        return None

    try:
        x1, y1, x2, y2 = bbox

        x_scale = page_width / image_width
        y_scale = page_height / image_height

        return [
            float(x1 * x_scale),
            float(y1 * y_scale),
            float(x2 * x_scale),
            float(y2 * y_scale),
        ]

    except (TypeError, ValueError):
        return None


# =========================================================
# PAGE DRAWING / TABLE GRID EXTRACTION
# =========================================================

def _extract_page_drawings(page: Any) -> dict:
    """
    Extract horizontal and vertical drawing lines.

    These lines can help the downstream table processor
    determine actual table boundaries and column positions.

    Coordinates are in PDF page-point coordinates.
    """

    horizontal_lines = []
    vertical_lines = []
    rectangles = []

    try:
        drawings = page.get_drawings()

    except Exception:
        return {
            "horizontal_lines": [],
            "vertical_lines": [],
            "rectangles": [],
        }

    for drawing in drawings:

        for item in drawing.get("items", []):

            item_type = item[0]

            # Straight line
            if item_type == "l":

                try:
                    point1 = item[1]
                    point2 = item[2]

                    x1 = float(point1.x)
                    y1 = float(point1.y)

                    x2 = float(point2.x)
                    y2 = float(point2.y)

                    # Horizontal line
                    if abs(y1 - y2) <= 2:

                        horizontal_lines.append({
                            "x1": min(x1, x2),
                            "y": (y1 + y2) / 2,
                            "x2": max(x1, x2),
                        })

                    # Vertical line
                    elif abs(x1 - x2) <= 2:

                        vertical_lines.append({
                            "x": (x1 + x2) / 2,
                            "y1": min(y1, y2),
                            "y2": max(y1, y2),
                        })

                except (AttributeError, TypeError, ValueError):
                    continue

            # Rectangle
            elif item_type == "re":

                try:
                    rect = item[1]

                    rectangles.append([
                        float(rect.x0),
                        float(rect.y0),
                        float(rect.x1),
                        float(rect.y1),
                    ])

                except (AttributeError, TypeError, ValueError):
                    continue

    return {
        "horizontal_lines": horizontal_lines,
        "vertical_lines": vertical_lines,
        "rectangles": rectangles,
    }


# =========================================================
# NATIVE PDF EXTRACTION
# =========================================================

def _extract_native_page(page: Any) -> dict:
    """
    Extract native text, blocks, lines and word coordinates.

    Also extracts drawing information and structural hints
    for logical table recognition.
    """

    page_data = page.get_text("dict")

    blocks = []
    lines = []
    words = []

    for block_index, block in enumerate(
        page_data.get("blocks", [])
    ):

        if block.get("type") != 0:
            continue

        block_lines = []

        for line in block.get("lines", []):

            spans = line.get("spans", [])

            line_text = "".join(
                span.get("text", "")
                for span in spans
            ).strip()

            if not line_text:
                continue

            bbox = [
                float(value)
                for value in line.get("bbox", [])
            ]

            hints = _build_line_hints(line_text)

            block_lines.append(line_text)

            lines.append({
                "line_no": len(lines),
                "block_no": block_index,
                "text": line_text,
                "bbox": bbox,
                "structural_hints": hints,
                "coordinate_system": "pdf_points",
            })

        block_text = "\n".join(block_lines)

        if block_text:

            blocks.append({
                "block_no": block_index,
                "text": block_text,
                "bbox": [
                    float(value)
                    for value in block.get("bbox", [])
                ],
                "coordinate_system": "pdf_points",
            })

    for word_data in page.get_text("words"):

        x0, y0, x1, y1 = word_data[:4]

        words.append({
            "text": word_data[4],

            "bbox": [
                float(x0),
                float(y0),
                float(x1),
                float(y1),
            ],

            "block_no": int(word_data[5]),
            "line_no": int(word_data[6]),
            "word_no": int(word_data[7]),

            "coordinate_system": "pdf_points",
        })

    drawings = _extract_page_drawings(page)

    header_candidates = [
        line
        for line in lines
        if line["structural_hints"]["is_header_candidate"]
    ]

    serial_candidates = [
        line
        for line in lines
        if line["structural_hints"]["has_serial_number"]
    ]

    section_candidates = [
        line
        for line in lines
        if (
            line["structural_hints"]["is_alpha_section_candidate"]
            or line["structural_hints"][
                "is_uppercase_heading_candidate"
            ]
        )
    ]

    return {
        "text": page.get_text("text").strip(),

        "blocks": blocks,
        "lines": lines,
        "words": words,

        "line_count": len(lines),
        "word_count": len(words),

        "table_hints": {
            "header_candidates": header_candidates,
            "serial_candidates": serial_candidates,
            "section_candidates": section_candidates,
        },

        "table_grid": drawings,

        "coordinate_system": "pdf_points",
    }


# =========================================================
# SCANNED PDF / OCR EXTRACTION
# =========================================================

def _extract_ocr_page(page: Any) -> dict:
    """
    Render a scanned PDF page and extract text using PaddleOCR.

    Original OCR boxes are retained in image-pixel coordinates.
    Mapped boxes are provided in PDF page-point coordinates.

    Structural hints are generated using the same rules as
    native PDF extraction.
    """

    matrix = pymupdf.Matrix(
        RENDER_SCALE,
        RENDER_SCALE,
    )

    pixmap = page.get_pixmap(
        matrix=matrix,
        alpha=False,
    )

    with NamedTemporaryFile(
        suffix=".png",
        delete=False,
    ) as temp_file:

        image_path = Path(temp_file.name)

    try:

        pixmap.save(str(image_path))

        ocr_result = extract_text_from_image(
            str(image_path)
        )

    finally:

        image_path.unlink(missing_ok=True)

    image_width = pixmap.width
    image_height = pixmap.height

    page_width = float(page.rect.width)
    page_height = float(page.rect.height)

    ocr_lines = []

    for line_index, line in enumerate(
        ocr_result.get("lines", [])
    ):

        original_bbox = line.get("bbox")

        pdf_bbox = _map_ocr_bbox_to_pdf(
            bbox=original_bbox,
            page_width=page_width,
            page_height=page_height,
            image_width=image_width,
            image_height=image_height,
        )

        line_text = str(
            line.get("text", "")
        ).strip()

        if not line_text:
            continue

        hints = _build_line_hints(line_text)

        ocr_lines.append({
            **line,

            "line_no": line_index,

            "image_bbox": original_bbox,

            "pdf_bbox": pdf_bbox,

            "structural_hints": hints,

            "coordinate_system": "image_pixels",

            "pdf_coordinate_system": "pdf_points",
        })

    blocks = []

    for line_index, line in enumerate(ocr_lines):

        blocks.append({
            "block_no": line.get(
                "block_no",
                line_index,
            ),

            "text": line["text"],

            "bbox": line["pdf_bbox"],

            "image_bbox": line["image_bbox"],

            "confidence": line.get("confidence"),

            "structural_hints": line["structural_hints"],

            "coordinate_system": "pdf_points",
        })

    header_candidates = [
        line
        for line in ocr_lines
        if line["structural_hints"]["is_header_candidate"]
    ]

    serial_candidates = [
        line
        for line in ocr_lines
        if line["structural_hints"]["has_serial_number"]
    ]

    section_candidates = [
        line
        for line in ocr_lines
        if (
            line["structural_hints"]["is_alpha_section_candidate"]
            or line["structural_hints"][
                "is_uppercase_heading_candidate"
            ]
        )
    ]

    # OCR pages may not contain vector drawing information.
    # We still expose the same structure for downstream processing.
    return {
        "text": ocr_result.get("text", ""),

        "blocks": blocks,
        "lines": ocr_lines,
        "words": [],

        "line_count": len(ocr_lines),
        "word_count": 0,

        "table_hints": {
            "header_candidates": header_candidates,
            "serial_candidates": serial_candidates,
            "section_candidates": section_candidates,
        },

        "table_grid": {
            "horizontal_lines": [],
            "vertical_lines": [],
            "rectangles": [],
        },

        "coordinate_system": "pdf_points",

        "original_coordinate_system": "image_pixels",

        "image_width": image_width,
        "image_height": image_height,

        "render_scale": RENDER_SCALE,
    }


# =========================================================
# HYBRID PDF EXTRACTION
# =========================================================

def extract_pdf_hybrid(
    pdf_path: str,
    min_native_text_length: int = MIN_NATIVE_TEXT_LENGTH,
) -> dict:
    """
    Extract a PDF using page-level hybrid extraction.

    Digital pages:
        PyMuPDF text, words, drawings and coordinates.

    Scanned pages:
        PaddleOCR text, bounding boxes and structural hints.

    The output contains the structural information required
    for downstream logical table recognition.

    Important:
        This function does not split logical tables itself.
        Logical grouping must be performed after page extraction,
        using the metadata returned here across the full document.
    """

    pdf_path = Path(pdf_path)

    if not pdf_path.exists():

        raise FileNotFoundError(
            f"PDF file not found: {pdf_path}"
        )

    if not pdf_path.is_file():

        raise ValueError(
            "The supplied path must be a PDF file."
        )

    if min_native_text_length < 1:

        raise ValueError(
            "min_native_text_length must be at least 1."
        )

    document = pymupdf.open(str(pdf_path))

    pages = []

    try:

        for page_index, page in enumerate(document):

            page_number = page_index + 1

            native_text = page.get_text("text").strip()

            page_width = float(page.rect.width)
            page_height = float(page.rect.height)

            page_rotation = int(page.rotation)

            if len(native_text) >= min_native_text_length:

                result = _extract_native_page(page)

                extraction_source = "native"

            else:

                result = _extract_ocr_page(page)

                extraction_source = "ocr"

            page_result = {
                "page_number": page_number,

                "extraction_source": extraction_source,

                "text": result["text"],

                "blocks": result["blocks"],

                "lines": result["lines"],

                "words": result["words"],

                "line_count": result["line_count"],

                "word_count": result["word_count"],

                "page_width": page_width,

                "page_height": page_height,

                "page_rotation": page_rotation,

                "coordinate_system": result["coordinate_system"],

                "original_coordinate_system": result.get(
                    "original_coordinate_system"
                ),

                "image_width": result.get("image_width"),

                "image_height": result.get("image_height"),

                "render_scale": result.get("render_scale"),

                # New structural metadata
                "table_hints": result.get(
                    "table_hints",
                    {
                        "header_candidates": [],
                        "serial_candidates": [],
                        "section_candidates": [],
                    },
                ),

                "table_grid": result.get(
                    "table_grid",
                    {
                        "horizontal_lines": [],
                        "vertical_lines": [],
                        "rectangles": [],
                    },
                ),
            }

            pages.append(page_result)

    finally:

        document.close()

    return {
        "filename": pdf_path.name,

        "total_pages": len(pages),

        "pages": pages,
    }
