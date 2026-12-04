
import io
import os
import logging
import hashlib
from pathlib import Path
from uuid import uuid4

import pymupdf
from PIL import Image

# Set this before importing PaddleOCR.
os.environ["FLAGS_use_mkldnn"] = "0"

from paddleocr import LayoutDetection


logger = logging.getLogger(__name__)


BASE_DIR = Path(__file__).resolve().parent.parent

VISUAL_OUTPUT_DIR = (
    BASE_DIR / "storage" / "visual_extractions"
)

RENDER_SCALE = 1.5

DEVICE = "cpu"
CPU_THREADS = 1

CROP_PADDING_RATIO = 0.015
MIN_CROP_PADDING = 5
MAX_CROP_PADDING = 30
TABLE_CROP_PADDING = 4

MIN_LAYOUT_CONFIDENCE = 0.25

VISUAL_REGION_LABELS = {
    "table",
    "figure",
    "chart",
    "image",
    "formula",
    "inline_formula",
    "display_formula",
    "seal",
    "footer_image",
}

TABLE_DETECTION_STRATEGIES = (
    "lines",
    "text",
)

MIN_TABLE_ROWS = 2
MIN_TABLE_COLUMNS = 2
MIN_POPULATED_CELLS_PER_ROW = 2
MIN_TABLE_DENSITY = 0.25

DUPLICATE_IOU_THRESHOLD = 0.90
CROSS_TYPE_OVERLAP_THRESHOLD = 0.85

TABLE_MERGE_OVERLAP_THRESHOLD = 0.80
TABLE_MERGE_IOU_THRESHOLD = 0.70

MIN_EMBEDDED_IMAGE_WIDTH = 20
MIN_EMBEDDED_IMAGE_HEIGHT = 20

SUPPORTED_IMAGE_EXTENSIONS = {
    "png",
    "jpg",
    "jpeg",
    "jpx",
    "jp2",
    "bmp",
    "gif",
    "tif",
    "tiff",
    "webp",
}

_PIPELINE = None



def _get_image_content_hash(image_bytes):
    """
    Hash decoded pixels rather than raw image bytes.

    This detects identical images even when their embedded
    formats or metadata differ.
    """
    try:
        with Image.open(
            io.BytesIO(image_bytes)
        ) as image:
            image.load()

            normalized = image.convert("RGBA")
            width, height = normalized.size

            hasher = hashlib.sha256()
            hasher.update(
                f"{width}x{height}:".encode("utf-8")
            )
            hasher.update(normalized.tobytes())

            return hasher.hexdigest()

    except Exception:
        logger.warning(
            "Could not hash embedded image.",
            exc_info=True,
        )
        return None




def get_visual_pipeline():
    """
    Initialize LayoutDetection once per backend process.
    """
    global _PIPELINE

    if _PIPELINE is not None:
        return _PIPELINE

    logger.info(
        "Initializing PaddleOCR LayoutDetection on CPU."
    )

    _PIPELINE = LayoutDetection(
        device=DEVICE,
        enable_mkldnn=False,
        cpu_threads=CPU_THREADS,
    )

    logger.info(
        "PaddleOCR LayoutDetection initialized."
    )

    return _PIPELINE



def _result_to_dict(result):
    if isinstance(result, dict):
        return result

    result_json = getattr(result, "json", None)

    if callable(result_json):
        result_json = result_json()

    if isinstance(result_json, dict):
        return result_json

    raise ValueError(
        "Could not normalize PaddleOCR prediction."
    )


def _get_result_payload(result):
    result_data = _result_to_dict(result)

    payload = result_data.get(
        "res",
        result_data,
    )

    if not isinstance(payload, dict):
        raise ValueError(
            "Invalid PaddleOCR prediction payload."
        )

    return payload



def _normalize_region_type(label):
    if not label:
        return "unknown"

    return (
        str(label)
        .strip()
        .lower()
        .replace(" ", "_")
        .replace("-", "_")
    )


def _is_visual_region(region_type):
    return (
        region_type in VISUAL_REGION_LABELS
    )


def _normalize_bbox(bbox):
    """
    Normalize coordinates to [x0, y0, x1, y1].
    """
    if not isinstance(bbox, (list, tuple)):
        return None

    if len(bbox) != 4:
        return None

    try:
        x0, y0, x1, y1 = map(float, bbox)

    except (TypeError, ValueError):
        return None

    if x1 <= x0 or y1 <= y0:
        return None

    return [x0, y0, x1, y1]


def _bbox_area(bbox):
    x0, y0, x1, y1 = bbox

    return (
        max(0.0, x1 - x0)
        * max(0.0, y1 - y0)
    )


def _bbox_intersection(box_a, box_b):
    ax0, ay0, ax1, ay1 = box_a
    bx0, by0, bx1, by1 = box_b

    x0 = max(ax0, bx0)
    y0 = max(ay0, by0)
    x1 = min(ax1, bx1)
    y1 = min(ay1, by1)

    return (
        max(0.0, x1 - x0)
        * max(0.0, y1 - y0)
    )


def _bbox_iou(box_a, box_b):
    intersection = _bbox_intersection(
        box_a,
        box_b,
    )

    union = (
        _bbox_area(box_a)
        + _bbox_area(box_b)
        - intersection
    )

    if union <= 0:
        return 0.0

    return intersection / union


def _bbox_overlap_ratio(box_a, box_b):
    intersection = _bbox_intersection(
        box_a,
        box_b,
    )

    smaller_area = min(
        _bbox_area(box_a),
        _bbox_area(box_b),
    )

    if smaller_area <= 0:
        return 0.0

    return intersection / smaller_area



def _region_priority(region):
    region_type = region.get("region_type")

    if region_type == "table":
        return 3

    if region_type in {
        "figure",
        "chart",
        "image",
    }:
        return 2

    return 1



def _remove_duplicate_regions(regions):
    """
    Remove near-identical detections.

    A large table region must not automatically suppress
    a smaller unrelated image or diagram inside it.
    """
    valid_regions = []

    for original_region in regions:
        if not isinstance(original_region, dict):
            continue

        region = dict(original_region)

        bbox = _normalize_bbox(
            region.get("bbox")
        )

        if bbox is None:
            continue

        region["bbox"] = bbox

        duplicate_index = None
        discard_current = False

        for index, existing in enumerate(
            valid_regions
        ):
            existing_bbox = existing["bbox"]

            iou = _bbox_iou(
                bbox,
                existing_bbox,
            )

            overlap = _bbox_overlap_ratio(
                bbox,
                existing_bbox,
            )

            same_type = (
                region.get("region_type")
                == existing.get("region_type")
            )

            if (
                same_type
                and iou >= DUPLICATE_IOU_THRESHOLD
            ):
                duplicate_index = index
                break

            if (
                not same_type
                and iou >= CROSS_TYPE_OVERLAP_THRESHOLD
            ):
                current_priority = (
                    _region_priority(region)
                )

                existing_priority = (
                    _region_priority(existing)
                )

                if current_priority > existing_priority:
                    duplicate_index = index
                    break

                if existing_priority > current_priority:
                    discard_current = True
                    break

          
            if (
                not same_type
                and overlap >= 0.98
                and iou >= 0.90
            ):
                if (
                    _region_priority(region)
                    <= _region_priority(existing)
                ):
                    discard_current = True
                    break

        if discard_current:
            continue

        if duplicate_index is not None:
            valid_regions.pop(duplicate_index)

        valid_regions.append(region)

    return valid_regions




def _normalize_text(text):
    if not text:
        return ""

    return " ".join(
        str(text).lower().split()
    )


def _is_title_block_text(text):
    """
    Conservative drawing-title-block detection.

    Avoid rejecting ordinary tables just because they contain
    words such as 'date', 'title', or 'standard'.
    """
    normalized = _normalize_text(text)

    strong_keywords = (
        "drawn by",
        "checked by",
        "approved by",
        "drawing no",
        "drawing number",
        "sheet no",
        "sheet number",
        "original no",
        "org no",
        "based on dwg",
        "amendment",
    )

    matches = sum(
        keyword in normalized
        for keyword in strong_keywords
    )

    return matches >= 2



def _extract_table_rows(table):
    try:
        return table.extract() or []

    except Exception:
        logger.debug(
            "Could not extract native table cells.",
            exc_info=True,
        )
        return []


def _is_meaningful_table(table, page=None):
    """
    Validate a native table without rejecting legitimate
    sparse engineering tables too aggressively.
    """
    rows = _extract_table_rows(table)

    if len(rows) < MIN_TABLE_ROWS:
        return False

    total_cells = 0
    populated_cells = 0
    populated_columns = set()
    populated_rows = 0

    for row in rows:
        if not row:
            continue

        total_cells += len(row)
        row_populated = 0

        for column_index, cell in enumerate(row):
            if cell is None:
                continue

            if not str(cell).strip():
                continue

            populated_cells += 1
            row_populated += 1
            populated_columns.add(column_index)

        if (
            row_populated
            >= MIN_POPULATED_CELLS_PER_ROW
        ):
            populated_rows += 1

    if populated_rows < MIN_TABLE_ROWS:
        return False

    if len(populated_columns) < MIN_TABLE_COLUMNS:
        return False

    density = (
        populated_cells / total_cells
        if total_cells
        else 0.0
    )

    if density < MIN_TABLE_DENSITY:
        return False

    extracted_text = " ".join(
        str(cell)
        for row in rows
        if row
        for cell in row
        if cell is not None
    )

    if page is not None:
        try:
            bbox = _normalize_bbox(
                getattr(table, "bbox", None)
            )

            if bbox:
                clipped_text = page.get_text(
                    "text",
                    clip=pymupdf.Rect(bbox),
                )

                extracted_text += (
                    " " + clipped_text
                )

        except Exception:
            logger.debug(
                "Could not inspect native table text.",
                exc_info=True,
            )

    if _is_title_block_text(extracted_text):
        logger.info(
            "Rejected probable drawing title block."
        )
        return False

    return True



def _extract_regions(result):
    payload = _get_result_payload(result)

    boxes = payload.get("boxes", [])

    if not isinstance(boxes, list):
        return []

    regions = []

    for index, box in enumerate(boxes):
        if not isinstance(box, dict):
            continue

        region_type = _normalize_region_type(
            box.get("label")
        )

        if not _is_visual_region(region_type):
            continue

        bbox = _normalize_bbox(
            box.get("coordinate")
        )

        if bbox is None:
            continue

        try:
            confidence = float(
                box.get("score", 0.0)
            )
        except (TypeError, ValueError):
            confidence = 0.0

        if confidence < MIN_LAYOUT_CONFIDENCE:
            continue

        regions.append({
            "region_id": (
                f"layout-region-{index + 1}"
            ),
            "region_type": region_type,
            "confidence": confidence,
            "bbox": bbox,
            "source": "layout_detection",
        })

    return regions



def _render_page(page, output_path):
    matrix = pymupdf.Matrix(
        RENDER_SCALE,
        RENDER_SCALE,
    )

    pixmap = page.get_pixmap(
        matrix=matrix,
        alpha=False,
    )

    pixmap.save(str(output_path))

    return {
        "width": pixmap.width,
        "height": pixmap.height,
    }



def _detect_native_tables(page, dimensions):
    detected_tables = []

    page_rect = page.rect

    if (
        page_rect.width <= 0
        or page_rect.height <= 0
    ):
        return detected_tables

    scale_x = (
        dimensions["width"] / page_rect.width
    )

    scale_y = (
        dimensions["height"] / page_rect.height
    )

    for strategy in TABLE_DETECTION_STRATEGIES:
        try:
            finder = page.find_tables(
                strategy=strategy
            )

            tables = getattr(
                finder,
                "tables",
                [],
            )

            for table_index, table in enumerate(
                tables,
                start=1,
            ):
                bbox = _normalize_bbox(
                    getattr(table, "bbox", None)
                )

                if bbox is None:
                    continue

                row_count = getattr(
                    table,
                    "row_count",
                    0,
                )

                column_count = getattr(
                    table,
                    "col_count",
                    0,
                )

                if (
                    row_count < MIN_TABLE_ROWS
                    or column_count < MIN_TABLE_COLUMNS
                ):
                    continue

                if not _is_meaningful_table(
                    table,
                    page,
                ):
                    continue

                x0, y0, x1, y1 = bbox

                detected_tables.append({
                    "region_id": (
                        f"native-table-{strategy}-"
                        f"{table_index}"
                    ),
                    "region_type": "table",
                    "confidence": 1.0,
                    "bbox": [
                        x0 * scale_x,
                        y0 * scale_y,
                        x1 * scale_x,
                        y1 * scale_y,
                    ],
                    "source": (
                        f"pymupdf_{strategy}"
                    ),
                    "row_count": row_count,
                    "column_count": column_count,
                    "detection_strategy": strategy,
                })

        except Exception:
            logger.debug(
                "Native table detection failed for %s.",
                strategy,
                exc_info=True,
            )

    return _remove_duplicate_regions(
        detected_tables
    )



def _detect_layout_regions(
    pipeline,
    image_path,
):
    predictions = pipeline.predict(
        str(image_path),
        batch_size=1,
    )

    if predictions is None:
        return []

    if isinstance(predictions, dict):
        predictions = [predictions]

    detected_regions = []

    for prediction in predictions:
        try:
            detected_regions.extend(
                _extract_regions(prediction)
            )

        except Exception:
            logger.exception(
                "Could not normalize layout prediction."
            )

    return _remove_duplicate_regions(
        detected_regions
    )



def _merge_table_detections(
    native_tables,
    layout_tables,
):
    """
    Prefer native table geometry when both detectors find
    the same table. Keep additional PaddleOCR detections.
    """
    merged = []

    for table in native_tables:
        bbox = _normalize_bbox(
            table.get("bbox")
        )

        if bbox is None:
            continue

        table = dict(table)
        table["bbox"] = bbox

        merged.append(table)

    for table in layout_tables:
        bbox = _normalize_bbox(
            table.get("bbox")
        )

        if bbox is None:
            continue

        duplicate = False

        for existing in merged:
            existing_bbox = _normalize_bbox(
                existing.get("bbox")
            )

            if existing_bbox is None:
                continue

            overlap = _bbox_overlap_ratio(
                bbox,
                existing_bbox,
            )

            iou = _bbox_iou(
                bbox,
                existing_bbox,
            )

            if (
                overlap >= TABLE_MERGE_OVERLAP_THRESHOLD
                or iou >= TABLE_MERGE_IOU_THRESHOLD
            ):
                duplicate = True
                break

        if not duplicate:
            table = dict(table)
            table["bbox"] = bbox
            merged.append(table)

    return _remove_duplicate_regions(merged)



def _is_probable_title_block_region(
    region,
    page,
    dimensions,
):
    if region.get("region_type") != "table":
        return False

    bbox = _normalize_bbox(
        region.get("bbox")
    )

    if bbox is None:
        return False

    scale_x = (
        dimensions["width"] / page.rect.width
        if page.rect.width
        else 1.0
    )

    scale_y = (
        dimensions["height"] / page.rect.height
        if page.rect.height
        else 1.0
    )

    x0, y0, x1, y1 = bbox

    pdf_bbox = pymupdf.Rect(
        x0 / scale_x,
        y0 / scale_y,
        x1 / scale_x,
        y1 / scale_y,
    )

    try:
        text = page.get_text(
            "text",
            clip=pdf_bbox,
        )

    except Exception:
        return False

    if not text.strip():
        
        return False

    return _is_title_block_text(text)



def _detect_page_regions(
    page,
    pipeline,
    image_path,
    dimensions,
):
    native_tables = _detect_native_tables(
        page,
        dimensions,
    )

    layout_regions = _detect_layout_regions(
        pipeline,
        image_path,
    )

    layout_tables = []
    visual_regions = []

    for region in layout_regions:
        if region.get("region_type") == "table":
            if _is_probable_title_block_region(
                region,
                page,
                dimensions,
            ):
                logger.info(
                    "Filtered probable drawing title block."
                )
                continue

            layout_tables.append(region)

        else:
            visual_regions.append(region)

    table_regions = _merge_table_detections(
        native_tables,
        layout_tables,
    )

    combined = (
        table_regions + visual_regions
    )

    combined = _remove_duplicate_regions(
        combined
    )

    combined.sort(
        key=lambda region: (
            region["bbox"][1],
            region["bbox"][0],
        )
    )

    logger.info(
        "Detected %s table region(s) and %s other "
        "visual region(s).",
        len(table_regions),
        len(visual_regions),
    )

    return combined


def _calculate_crop_padding(
    bbox,
    region_type,
):
    if region_type == "table":
        return TABLE_CROP_PADDING

    x0, y0, x1, y1 = bbox

    width = max(1, x1 - x0)
    height = max(1, y1 - y0)

    padding = int(
        max(width, height)
        * CROP_PADDING_RATIO
    )

    return max(
        MIN_CROP_PADDING,
        min(
            padding,
            MAX_CROP_PADDING,
        ),
    )



def _crop_region(
    page_image_path,
    bbox,
    image_width,
    image_height,
    output_path,
    region_type="figure",
):
    bbox = _normalize_bbox(bbox)

    if bbox is None:
        raise ValueError(
            "Invalid region bounding box."
        )

    x0, y0, x1, y1 = bbox

    padding = _calculate_crop_padding(
        bbox,
        region_type,
    )

    x0 = max(0, int(x0 - padding))
    y0 = max(0, int(y0 - padding))

    x1 = min(
        image_width,
        int(x1 + padding),
    )

    y1 = min(
        image_height,
        int(y1 + padding),
    )

    if x1 <= x0 or y1 <= y0:
        raise ValueError(
            "Crop coordinates are invalid."
        )

    with Image.open(page_image_path) as image:
        crop = image.crop(
            (x0, y0, x1, y1)
        )

        crop.save(
            output_path,
            format="PNG",
        )

    return {
        "x0": x0,
        "y0": y0,
        "x1": x1,
        "y1": y1,
        "padding": padding,
        "width": x1 - x0,
        "height": y1 - y0,
    }



def _get_image_extension(image_info):
    extension = str(
        image_info.get("ext", "")
    ).lower().strip().lstrip(".")

    if extension in SUPPORTED_IMAGE_EXTENSIONS:
        return extension

    return "png"


def _get_embedded_image_rectangles(page, xref):
    try:
        return [
            rect
            for rect in page.get_image_rects(xref)
            if not rect.is_empty
        ]

    except Exception:
        logger.debug(
            "Could not get image placement rectangles.",
            exc_info=True,
        )
        return []


def _pdf_bbox_to_render_bbox(
    bbox,
    page,
    dimensions,
):
    if bbox is None:
        return None

    try:
        rect = pymupdf.Rect(bbox)

        scale_x = (
            dimensions["width"] / page.rect.width
        )

        scale_y = (
            dimensions["height"] / page.rect.height
        )

        return [
            round(rect.x0 * scale_x, 2),
            round(rect.y0 * scale_y, 2),
            round(rect.x1 * scale_x, 2),
            round(rect.y1 * scale_y, 2),
        ]

    except Exception:
        logger.debug(
            "Could not convert image coordinates.",
            exc_info=True,
        )
        return None



def _extract_embedded_images(
    page,
    page_number,
    page_output_dir,
    dimensions,
    seen_image_hashes=None,
):
    """
    Extract embedded images.

    Duplicate image bytes are stored once per document.
    Each page placement is still recorded, so the analyser
    can display an image on every page where it occurs.
    """
    embedded_images = []

    if seen_image_hashes is None:
        seen_image_hashes = {}

    try:
        image_list = page.get_images(full=True)

    except Exception:
        logger.exception(
            "Could not enumerate page images."
        )
        return embedded_images

    seen_placements = set()

    for image_info in image_list:
        if not image_info:
            continue

        try:
            xref = int(image_info[0])
        except (TypeError, ValueError, IndexError):
            continue

        if xref <= 0:
            continue

        try:
            extracted = page.parent.extract_image(
                xref
            )

        except Exception:
            logger.exception(
                "Could not extract image XREF %s.",
                xref,
            )
            continue

        if not isinstance(extracted, dict):
            continue

        image_bytes = extracted.get("image")

        if not image_bytes:
            continue

        extension = _get_image_extension(
            extracted
        )

        try:
            with Image.open(
                io.BytesIO(image_bytes)
            ) as image:
                image.load()

                width, height = image.size

        except Exception:
            logger.warning(
                "Invalid embedded image XREF %s.",
                xref,
            )
            continue

        if (
            width < MIN_EMBEDDED_IMAGE_WIDTH
            or height < MIN_EMBEDDED_IMAGE_HEIGHT
        ):
            continue

        content_hash = _get_image_content_hash(
            image_bytes
        )

        rectangles = (
            _get_embedded_image_rectangles(
                page,
                xref,
            )
        )

        if not rectangles:
            rectangles = [None]

        for placement_index, rect in enumerate(
            rectangles,
            start=1,
        ):
            if rect is not None:
                bbox = [
                    float(rect.x0),
                    float(rect.y0),
                    float(rect.x1),
                    float(rect.y1),
                ]

                placement_key = (
                    xref,
                    tuple(
                        round(value, 2)
                        for value in bbox
                    ),
                )

            else:
                bbox = None
                placement_key = (xref, None)

            if placement_key in seen_placements:
                continue

            seen_placements.add(
                placement_key
            )

            image_index = (
                len(embedded_images) + 1
            )

            image_filename = (
                f"embedded_{image_index}.{extension}"
            )

            image_path = (
                page_output_dir / image_filename
            )

            existing_path = (
                seen_image_hashes.get(content_hash)
                if content_hash
                else None
            )

            if existing_path and Path(
                existing_path
            ).exists():
                image_path = Path(existing_path)

            else:
                try:
                    image_path.write_bytes(
                        image_bytes
                    )

                except OSError:
                    logger.exception(
                        "Could not save embedded image."
                    )
                    continue

                if content_hash:
                    seen_image_hashes[
                        content_hash
                    ] = str(image_path)

            render_bbox = (
                _pdf_bbox_to_render_bbox(
                    bbox,
                    page,
                    dimensions,
                )
                if bbox is not None
                else None
            )

            embedded_images.append({
                "image_id": (
                    f"page-{page_number}-"
                    f"embedded-{image_index}"
                ),
                "image_index": image_index,
                "page_number": page_number,
                "xref": xref,
                "content_hash": content_hash,
                "image_name": image_filename,
                "file_path": str(image_path),
                "image_path": str(image_path),
                "extension": extension,
                "mime_type": (
                    "image/jpeg"
                    if extension in {"jpg", "jpeg"}
                    else f"image/{extension}"
                ),
                "width": width,
                "height": height,
                "bbox": bbox,
                "render_bbox": render_bbox,
                "placement_index": placement_index,
                "source": "embedded_pdf_image",
                "extraction_status": "completed",
                "ocr_text": None,
                "ai_description": None,
                "diagram_summary": None,
                "markdown_content": None,
                "summary_status": "pending",
                "description_status": "pending",
                "summary_error": None,
            })

    return embedded_images



def _process_page(
    page,
    page_number,
    pipeline,
    document_output_dir,
    seen_image_hashes=None,
):
    page_output_dir = (
        document_output_dir
        / f"page_{page_number}"
    )

    page_output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    full_page_path = (
        page_output_dir / "full_page.png"
    )

    dimensions = _render_page(
        page,
        full_page_path,
    )

    embedded_images = (
        _extract_embedded_images(
            page=page,
            page_number=page_number,
            page_output_dir=page_output_dir,
            dimensions=dimensions,
            seen_image_hashes=seen_image_hashes,
        )
    )

    detected_regions = _detect_page_regions(
        page=page,
        pipeline=pipeline,
        image_path=full_page_path,
        dimensions=dimensions,
    )

    processed_regions = []

    for region_number, region in enumerate(
        detected_regions,
        start=1,
    ):
        region = dict(region)

        region_id = (
            f"page-{page_number}-"
            f"region-{region_number}"
        )

        region["region_id"] = region_id
        region["segment_id"] = region_id
        region["page_number"] = page_number
        if region.get("region_type") == "table":
            region["ai_description"] = None
            region["diagram_summary"] = None
            region["markdown_content"] = None
            region["summary_status"] = "not_applicable"
            region["description_status"] = "not_applicable"
        else:
            region["ai_description"] = None
            region["diagram_summary"] = None
            region["markdown_content"] = None
            region["summary_status"] = "pending"
            region["description_status"] = "pending"

        region["table_detection_method"] = (
            region.get("source")
            or region.get("detection_strategy")
        )

        region_image_path = (
            page_output_dir
            / f"region_{region_number}.png"
        )

        try:
            crop_bbox = _crop_region(
                page_image_path=full_page_path,
                bbox=region["bbox"],
                image_width=dimensions["width"],
                image_height=dimensions["height"],
                output_path=region_image_path,
                region_type=region["region_type"],
            )

            region["region_image_path"] = str(
                region_image_path
            )

            region["crop_bbox"] = crop_bbox
            region["crop_status"] = "completed"

        except Exception as exc:
            logger.exception(
                "Could not crop region %s.",
                region_id,
            )

            region["region_image_path"] = None
            region["crop_status"] = "failed"
            region["crop_error"] = str(exc)

        processed_regions.append(region)

    return {
        "page_number": page_number,
        "page_image_path": str(full_page_path),
        "page_width": float(page.rect.width),
        "page_height": float(page.rect.height),
        "page_rotation": int(page.rotation),
        "render_width": dimensions["width"],
        "render_height": dimensions["height"],
        "render_scale": RENDER_SCALE,
        "regions": processed_regions,
        "region_count": len(processed_regions),
        "embedded_images": embedded_images,
        "embedded_image_count": len(
            embedded_images
        ),
        "visual_status": "completed",
    }



def extract_visual_content(
    pdf_bytes: bytes,
    document_id: str | None = None,
) -> dict:
    """
    Extract visual regions and embedded images from a PDF.

    Returns:
        document_id
        total_pages
        processed_pages
        failed_pages
        total_regions
        total_embedded_images
        visual_pages
        visual_status
        output_directory
    """
    if not isinstance(pdf_bytes, bytes) or not pdf_bytes:
        raise ValueError(
            "PDF data is empty or invalid."
        )

    document_id = (
        document_id or str(uuid4())
    )

    document_output_dir = (
        VISUAL_OUTPUT_DIR / document_id
    )

    document_output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    visual_pages = []
    failed_pages = []

  
    seen_image_hashes = {}

    try:
        pipeline = get_visual_pipeline()

    except Exception as exc:
        logger.exception(
            "Could not initialize visual pipeline."
        )

        return {
            "document_id": document_id,
            "total_pages": 0,
            "processed_pages": 0,
            "failed_pages": [],
            "total_regions": 0,
            "total_embedded_images": 0,
            "visual_pages": [],
            "visual_status": "failed",
            "error": str(exc),
            "output_directory": str(
                document_output_dir
            ),
        }

    total_pages = 0

    try:
        with pymupdf.open(
            stream=io.BytesIO(pdf_bytes),
            filetype="pdf",
        ) as document:

            total_pages = len(document)

            for page_index, page in enumerate(
                document
            ):
                page_number = page_index + 1

                try:
                    page_result = _process_page(
                        page=page,
                        page_number=page_number,
                        pipeline=pipeline,
                        document_output_dir=(
                            document_output_dir
                        ),
                        seen_image_hashes=(
                            seen_image_hashes
                        ),
                    )

                    visual_pages.append(
                        page_result
                    )

                except Exception as exc:
                    logger.exception(
                        "Visual extraction failed on page %s.",
                        page_number,
                    )

                    failed_pages.append({
                        "page_number": page_number,
                        "error": str(exc),
                    })

    except Exception as exc:
        logger.exception(
            "Could not open or process PDF."
        )

        return {
            "document_id": document_id,
            "total_pages": total_pages,
            "processed_pages": len(
                visual_pages
            ),
            "failed_pages": failed_pages,
            "total_regions": sum(
                page.get("region_count", 0)
                for page in visual_pages
            ),
            "total_embedded_images": sum(
                page.get(
                    "embedded_image_count",
                    0,
                )
                for page in visual_pages
            ),
            "visual_pages": visual_pages,
            "visual_status": "failed",
            "error": str(exc),
            "output_directory": str(
                document_output_dir
            ),
        }

    if failed_pages and visual_pages:
        visual_status = "partial"

    elif failed_pages:
        visual_status = "failed"

    else:
        visual_status = "completed"

    total_regions = sum(
        page.get("region_count", 0)
        for page in visual_pages
    )

    total_embedded_images = sum(
        page.get(
            "embedded_image_count",
            0,
        )
        for page in visual_pages
    )

    logger.info(
        "Visual extraction finished for %s. "
        "Pages=%s, processed=%s, failed=%s, "
        "regions=%s, embedded images=%s",
        document_id,
        total_pages,
        len(visual_pages),
        len(failed_pages),
        total_regions,
        total_embedded_images,
    )

    return {
        "document_id": document_id,
        "total_pages": total_pages,
        "processed_pages": len(visual_pages),
        "failed_pages": failed_pages,
        "total_regions": total_regions,
        "total_embedded_images": (
            total_embedded_images
        ),
        "visual_pages": visual_pages,
        "visual_status": visual_status,
        "output_directory": str(
            document_output_dir
        ),
    }
