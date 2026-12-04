
import logging
import mimetypes
import os
from contextlib import nullcontext
from pathlib import Path
from urllib.parse import quote

from dotenv import load_dotenv
from fastapi import (
    APIRouter,
    File,
    HTTPException,
    Query,
    UploadFile,
)
from fastapi.encoders import jsonable_encoder
from fastapi.responses import Response, FileResponse
from pydantic import BaseModel, Field, field_validator
from pymongo.errors import PyMongoError

from database import (
    documents_collection,
    pages_collection,
    page_index_trees_collection,
    visual_extractions_collection,
)

from services.indexing_service import index_pdf
from services.retrieval_service import retrieve_relevant_pages
from services.answer_service import generate_answer
from utils.file_validation import validate_pdf


BASE_DIR = Path(__file__).resolve().parents[1]

ENV_PATH = BASE_DIR / ".env"
load_dotenv(dotenv_path=ENV_PATH)

VISUAL_STORAGE_DIR = (
    BASE_DIR / "storage" / "visual_extractions"
).resolve()

logger = logging.getLogger(__name__)

LANGFUSE_ENABLED = (
    os.getenv("LANGFUSE_ENABLED", "false").lower() == "true"
)

LANGFUSE_LOG_CONTENT = (
    os.getenv("LANGFUSE_LOG_CONTENT", "false").lower() == "true"
)

langfuse = None

if LANGFUSE_ENABLED:
    try:
        from langfuse import get_client

        langfuse = get_client()

        logger.info("Langfuse query tracing initialized.")

    except Exception:
        logger.exception(
            "Langfuse initialization failed. "
            "Query processing will continue without route-level tracing."
        )



router = APIRouter(
    prefix="/documents",
    tags=["Documents"],
)


def start_query_observation(
    question: str,
    document_id: str | None,
    top_k: int,
):
    """
    Starts the parent observation for the complete
    document question-answering workflow.
    """

    if not LANGFUSE_ENABLED or langfuse is None:
        return nullcontext(None)

    metadata = {
        "document_id": document_id,
        "top_k": top_k,
        "workflow": "page-indexing-question-answering",
    }

    observation_input = {
        "question": question,
        "document_id": document_id,
        "top_k": top_k,
    }

    if LANGFUSE_LOG_CONTENT:
        metadata["content_logging_enabled"] = True

    return langfuse.start_as_current_observation(
        as_type="span",
        name="pageindex-question-answering",
        input=observation_input,
        metadata=metadata,
    )


def update_observation(observation, **kwargs):
    """Safely updates a Langfuse observation."""

    if observation is None:
        return

    try:
        observation.update(**kwargs)

    except Exception:
        logger.exception(
            "Failed to update Langfuse observation."
        )


def _get_page_number(record: dict):
    """Read the page number from supported stored field names."""

    if not isinstance(record, dict):
        return None

    page_number = record.get("page_number")

    if page_number is None:
        page_number = record.get("page")

    return page_number


def _safe_list(value):
    """Return a list only when the supplied value is a list."""

    return value if isinstance(value, list) else []


def _get_visual_pages(visual_data: dict | None) -> list[dict]:
    """Read pages from either the legacy ``pages`` or ``visual_pages`` key."""
    if not isinstance(visual_data, dict):
        return []

    pages = _safe_list(visual_data.get("pages"))
    if pages:
        return pages

    return _safe_list(visual_data.get("visual_pages"))



def _resolve_visual_image_path(
    image_path: str | None,
) -> Path:
    """
    Resolve an image path stored in MongoDB.

    Supports backend-relative paths and absolute paths.

    Access is restricted to:
        backend/storage/visual_extractions/

    Prevents path traversal and access to arbitrary files.
    """

    if not image_path or not isinstance(image_path, str):
        raise HTTPException(
            status_code=404,
            detail="Image path is not available.",
        )

    try:
        supplied_path = Path(image_path)

        if supplied_path.is_absolute():
            image_file = supplied_path.resolve()
        else:
            image_file = (
                BASE_DIR / supplied_path
            ).resolve()

        image_file.relative_to(VISUAL_STORAGE_DIR)

    except ValueError:
        logger.warning(
            "Blocked access to image outside visual storage: %s",
            image_path,
        )

        raise HTTPException(
            status_code=403,
            detail="Access to this image is not allowed.",
        )

    except (OSError, TypeError):
        logger.exception(
            "Could not resolve visual image path: %s",
            image_path,
        )

        raise HTTPException(
            status_code=400,
            detail="Invalid image path.",
        )

    if not image_file.is_file():
        logger.warning(
            "Visual image file does not exist: %s",
            image_file,
        )

        raise HTTPException(
            status_code=404,
            detail="Image file not found.",
        )

    return image_file


def _serve_visual_image(image_path: str | None):
    """Validate and serve an image with its detected MIME type."""

    image_file = _resolve_visual_image_path(image_path)

    media_type, _ = mimetypes.guess_type(
        image_file.name
    )

    if not media_type or not media_type.startswith("image/"):
        media_type = "application/octet-stream"

    return FileResponse(
        path=str(image_file),
        media_type=media_type,
        filename=image_file.name,
        content_disposition_type="inline",
        headers={
            "Cache-Control": "private, max-age=3600",
            "X-Content-Type-Options": "nosniff",
        },
    )


def _get_embedded_image_path(
    image_data: dict,
) -> str | None:
    """Extract the image path from supported metadata fields."""

    return (
        image_data.get("file_path")
        or image_data.get("image_path")
        or image_data.get("path")
        or image_data.get("region_image_path")
    )


def _build_embedded_image_url(
    document_id: str,
    page_number: int,
    image_index: int,
) -> str:
    """Build the API URL for an extracted embedded image."""

    return (
        f"/documents/{quote(document_id, safe='')}"
        f"/visual-extractions/embedded-images/"
        f"{page_number}/{image_index}"
    )


def _build_visual_region_image_url(
    document_id: str,
    page_number: int,
    region_id: str,
) -> str:
    """Build the API URL for an individual cropped visual region."""

    return (
        f"/documents/{quote(document_id, safe='')}"
        f"/visual-extractions/images/"
        f"{page_number}/{quote(region_id, safe='')}"
    )


def _prepare_visual_response(
    visual_data: dict,
    document_id: str,
) -> dict:
    """
    Prepare stored visual extraction data for the frontend.

    Does not generate replacement record IDs.
    Preserves IDs already stored by the indexing service.
    Adds API URLs for extracted image files.
    """

    pages = _get_visual_pages(visual_data)

    for page in pages:

        if not isinstance(page, dict):
            continue

        page_number = page.get("page_number")

        if not isinstance(page_number, int):
            continue


        embedded_images = _safe_list(
            page.get("embedded_images", [])
        )

        page["embedded_images"] = embedded_images

        for image_index, image in enumerate(embedded_images):

            if not isinstance(image, dict):
                continue

            image["image_index"] = image_index

            image["image_url"] = _build_embedded_image_url(
                document_id=document_id,
                page_number=page_number,
                image_index=image_index,
            )

        page["embedded_image_count"] = len(
            embedded_images
        )


        regions = _safe_list(
            page.get("regions", [])
        )

        page["regions"] = regions

        for region in regions:

            if not isinstance(region, dict):
                continue

            region_id = region.get("region_id")

            if not region_id:
                continue

            image_path = _get_embedded_image_path(region)

            if image_path:
                region["image_url"] = (
                    _build_visual_region_image_url(
                        document_id=document_id,
                        page_number=page_number,
                        region_id=str(region_id),
                    )
                )

        page["region_count"] = len(regions)

    visual_data["pages"] = pages
    visual_data.pop("visual_pages", None)

    return visual_data




def _get_text_index_records(
    document: dict,
) -> list[dict]:
    """
    Read Text Index records from the stored formatted document.

    Includes PDF coordinate metadata so the frontend can
    highlight the original text block in the PDF.

    Only existing persistent index IDs are used.
    """

    formatted_document = document.get(
        "formatted_document",
        {},
    )

    if not isinstance(formatted_document, dict):
        return []

    formatted_content = _safe_list(
        formatted_document.get("formatted_content", [])
    )

    records = []

    for block in formatted_content:

        if not isinstance(block, dict):
            continue

        index_id = block.get("index_id")

        if not index_id:
            continue

        record = {
            "index_id": str(index_id),

            "index_type": block.get(
                "index_type",
                "text",
            ),

            "record_type": "text_block",

            "page_number": _get_page_number(block),

            "block_type": (
                block.get("block_type")
                or block.get("type")
                or block.get("content_type")
            ),

            "title": (
                block.get("title")
                or block.get("heading")
                or block.get("section_title")
                or block.get("label")
                or block.get("block_type")
                or "Text Block"
            ),

            "bbox": block.get("bbox"),

            "bboxes": _safe_list(
                block.get("bboxes", [])
            ),

            "source_block_ids": _safe_list(
                block.get("source_block_ids", [])
            ),

            "coordinate_system": block.get(
                "coordinate_system"
            ),

            "coordinate_status": block.get(
                "coordinate_status",
                "unmatched",
            ),
        }

        records.append(record)

    return records


def _get_table_index_records(
    visual_data: dict | None,
) -> list[dict]:
    """
    Build metadata-only records from visual_extractions.logical_tables.

    Includes:
    - Persistent table index ID.
    - Table ID and title.
    - Start/end pages and page numbers.
    - Row and column counts.
    - Confidence and continuation status.
    - Segment metadata.

    Does not expose table rows or cell contents.
    """

    if not isinstance(visual_data, dict):
        return []

    logical_tables = _safe_list(
        visual_data.get("logical_tables", [])
    )

    records = []

    for table in logical_tables:

        if not isinstance(table, dict):
            continue

        index_id = table.get("index_id")

        if not index_id:
            continue

        

        page_numbers = table.get("page_numbers", [])

        if not isinstance(page_numbers, list):
            page_numbers = []

        normalized_pages = []

        for page_number in page_numbers:

            if (
                isinstance(page_number, int)
                and not isinstance(page_number, bool)
                and page_number not in normalized_pages
            ):
                normalized_pages.append(page_number)

        for key in ("start_page", "end_page"):

            page_number = table.get(key)

            if (
                isinstance(page_number, int)
                and not isinstance(page_number, bool)
                and page_number not in normalized_pages
            ):
                normalized_pages.append(page_number)


        segments = _safe_list(
            table.get("segments", [])
        )

        segment_records = []

        for segment in segments:

            if not isinstance(segment, dict):
                continue

            segment_page = _get_page_number(segment)

            if (
                isinstance(segment_page, int)
                and not isinstance(segment_page, bool)
                and segment_page not in normalized_pages
            ):
                normalized_pages.append(segment_page)

            segment_records.append({
                "index_id": segment.get("index_id"),

                "index_type": segment.get(
                    "index_type",
                    "table_segment",
                ),

                "page_number": segment_page,

                "region_id": segment.get("region_id"),

                "table_index": segment.get("table_index"),

                "section_index": segment.get("section_index"),

                "row_count": segment.get("row_count", 0),

                "confidence": segment.get("confidence"),

                "extraction_status": segment.get(
                    "extraction_status"
                ),
            })

      

        rows = _safe_list(
            table.get("rows", [])
        )

        headers = _safe_list(
            table.get("headers", [])
        )

        column_count = len(headers)

        if column_count == 0:

            for row in rows:

                if not isinstance(row, dict):
                    continue

                cells = row.get("cells", [])

                if isinstance(cells, list):
                    column_count = max(
                        column_count,
                        len(cells),
                    )

        notes = _safe_list(
            table.get("notes", [])
        )

        footnotes = _safe_list(
            table.get("footnotes", [])
        )

     

        records.append({
            "index_id": str(index_id),

            "index_type": table.get(
                "index_type",
                "table",
            ),

            "record_type": "logical_table",

            "table_id": table.get("table_id"),

            "title": (
                table.get("table_title")
                or table.get("title")
                or table.get("caption")
                or table.get("name")
                or "Untitled Table"
            ),

            "start_page": table.get("start_page"),

            "end_page": table.get("end_page"),

            "page_numbers": sorted(normalized_pages),

            "continuation_status": table.get(
                "continuation_status"
            ),

            "row_count": len(rows),

            "column_count": column_count,

            "segment_count": len(segment_records),

            "segments": segment_records,

            "confidence": table.get("confidence"),

            "notes_count": len(notes),

            "footnotes_count": len(footnotes),
        })

    return records



TABLE_REGION_TYPES = {
    "table",
    "table_cell",
    "table_caption",
    "table_header",
    "table_row",
    "table_region",
    "table_segment",
}


def _get_diagram_index_records(
    visual_data: dict | None,
) -> list[dict]:
    """
    Build metadata-only Diagram / Image Index records.

    Sources:
        pages[].regions
        pages[].embedded_images

    Includes:
    - Non-table visual regions.
    - Embedded PDF images.

    Excludes:
    - Table-related visual regions.
    - OCR text.
    - AI descriptions.
    - Markdown content.
    - Image previews.

    Only existing persisted index IDs are used.
    """

    if not isinstance(visual_data, dict):
        return []

    pages = _get_visual_pages(visual_data)

    records = []

    for page in pages:

        if not isinstance(page, dict):
            continue

        page_number = page.get("page_number")


        regions = _safe_list(
            page.get("regions", [])
        )

        for region in regions:

            if not isinstance(region, dict):
                continue

            index_id = region.get("index_id")

            if not index_id:
                continue

            region_type = str(
                region.get("region_type")
                or region.get("index_type")
                or "visual_region"
            ).strip().lower()

            if (
                region_type in TABLE_REGION_TYPES
                or region_type.startswith("table_")
            ):
                continue

            records.append({
                "index_id": str(index_id),

                "index_type": region.get(
                    "index_type",
                    "visual_region",
                ),

                "record_type": "visual_region",

                "title": (
                    region.get("title")
                    or region.get("label")
                    or region.get("name")
                    or region_type.replace("_", " ").title()
                ),

                "page_number": (
                    _get_page_number(region)
                    if _get_page_number(region) is not None
                    else page_number
                ),

                "region_id": region.get("region_id"),

                "region_type": region_type,

                "confidence": region.get("confidence"),

                "source": region.get("source"),

                "detection_strategy": region.get(
                    "detection_strategy"
                ),

                "crop_status": region.get("crop_status"),

                "bbox": region.get("bbox"),
            })

     

        embedded_images = _safe_list(
            page.get("embedded_images", [])
        )

        for image in embedded_images:

            if not isinstance(image, dict):
                continue

            index_id = image.get("index_id")

            if not index_id:
                continue

            records.append({
                "index_id": str(index_id),

                "index_type": image.get(
                    "index_type",
                    "embedded_image",
                ),

                "record_type": "embedded_image",

                "title": (
                    image.get("image_name")
                    or image.get("filename")
                    or image.get("name")
                    or "Embedded Image"
                ),

                "page_number": (
                    image.get("page_number")
                    if image.get("page_number") is not None
                    else page_number
                ),

                "image_id": image.get("image_id"),

                "image_index": image.get("image_index"),

                "image_name": image.get("image_name"),

                "extension": image.get("extension"),

                "mime_type": image.get("mime_type"),

                "width": image.get("width"),

                "height": image.get("height"),

                "source": image.get("source"),

                "extraction_status": image.get(
                    "extraction_status"
                ),

                "bbox": image.get("bbox"),
            })

    return records


def _find_stored_markdown(
    document: dict,
    visual_data: dict | None,
    category: str,
    index_id: str,
) -> str | None:
    """
    Find Markdown already stored for an existing index record.

    Searches the correct MongoDB document structure.

    Does not generate Markdown or create replacement IDs.
    """

    if category == "text":

        formatted_document = document.get(
            "formatted_document",
            {},
        )

        if not isinstance(formatted_document, dict):
            return None

        formatted_content = _safe_list(
            formatted_document.get("formatted_content", [])
        )

        for block in formatted_content:

            if not isinstance(block, dict):
                continue

            if str(block.get("index_id")) != index_id:
                continue

            markdown = block.get("markdown_content")

            if isinstance(markdown, str) and markdown.strip():
                return markdown

        return None

    if not isinstance(visual_data, dict):
        return None


    if category == "table":

        logical_tables = _safe_list(
            visual_data.get("logical_tables", [])
        )

        for table in logical_tables:

            if not isinstance(table, dict):
                continue

            if str(table.get("index_id")) != index_id:
                continue

            markdown = table.get("markdown_content")

            if isinstance(markdown, str) and markdown.strip():
                return markdown

        return None

   

    if category == "diagram":

        pages = _get_visual_pages(visual_data)

        for page in pages:

            if not isinstance(page, dict):
                continue

            # Visual regions
            regions = _safe_list(
                page.get("regions", [])
            )

            for region in regions:

                if not isinstance(region, dict):
                    continue

                if str(region.get("index_id")) != index_id:
                    continue

                region_type = str(
                    region.get("region_type")
                    or region.get("index_type")
                    or ""
                ).strip().lower()

                if (
                    region_type in TABLE_REGION_TYPES
                    or region_type.startswith("table_")
                ):
                    continue

                markdown = region.get("markdown_content")

                if (
                    isinstance(markdown, str)
                    and markdown.strip()
                ):
                    return markdown

            embedded_images = _safe_list(
                page.get("embedded_images", [])
            )

            for image in embedded_images:

                if not isinstance(image, dict):
                    continue

                if str(image.get("index_id")) != index_id:
                    continue

                markdown = image.get("markdown_content")

                if (
                    isinstance(markdown, str)
                    and markdown.strip()
                ):
                    return markdown

        return None

    return None

class QueryRequest(BaseModel):

    question: str = Field(min_length=1)
    document_id: str | None = None
    top_k: int = Field(default=3, ge=1, le=20)

    @field_validator("question")
    @classmethod
    def validate_question(cls, value: str):

        value = value.strip()

        if not value:
            raise ValueError("Question cannot be empty.")

        return value

    @field_validator("document_id")
    @classmethod
    def validate_document_id(cls, value: str | None):

        if value is not None:
            value = value.strip()

            if not value:
                return None

        return value


@router.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):
    """
    Upload a PDF and execute the complete indexing workflow.
    """

    try:
        pdf_bytes = await validate_pdf(file)

        filename = file.filename or "document.pdf"

        result = index_pdf(
            filename=filename,
            pdf_bytes=pdf_bytes,
        )

        response = {
            "message": "PDF uploaded and indexed successfully",

            "document_id": str(result["document_id"]),
            "filename": str(result["filename"]),
            "total_pages": int(result["total_pages"]),
            "pages_stored": int(result["pages_stored"]),

            "formatting_status": result.get(
                "formatting_status",
                "unknown",
            ),

            "visual_status": result.get(
                "visual_status",
                "unknown",
            ),

            "total_visual_regions": result.get(
                "total_visual_regions",
                0,
            ),

            "total_tables": result.get(
                "total_tables",
                0,
            ),

            "total_embedded_images": result.get(
                "total_embedded_images",
                0,
            ),
        }

        logger.info(
            "PDF indexed successfully: filename=%s, "
            "document_id=%s, pages=%s, visual_status=%s, "
            "visual_regions=%s, tables=%s, embedded_images=%s",
            response["filename"],
            response["document_id"],
            response["pages_stored"],
            response["visual_status"],
            response["total_visual_regions"],
            response["total_tables"],
            response["total_embedded_images"],
        )

        return jsonable_encoder(response)

    except HTTPException:
        raise

    except PyMongoError:
        logger.exception(
            "MongoDB error during PDF upload"
        )

        raise HTTPException(
            status_code=500,
            detail="Failed to store PDF in MongoDB.",
        )

    except Exception:
        logger.exception(
            "Unexpected error during PDF upload"
        )

        raise HTTPException(
            status_code=500,
            detail=(
                "PDF processing failed. "
                "Check the backend terminal."
            ),
        )

    finally:
        await file.close()


@router.post("/query")
def query_documents(request: QueryRequest):
    """
    Retrieve relevant PDF pages and generate an answer
    with verified citations and PDF highlight coordinates.
    """

    try:
        with start_query_observation(
            question=request.question,
            document_id=request.document_id,
            top_k=request.top_k,
        ) as query_observation:

            retrieval_result = retrieve_relevant_pages(
                question=request.question,
                document_id=request.document_id,
                top_k=request.top_k,
            )

            sections = retrieval_result.get("results", [])

            query_analysis = retrieval_result.get(
                "query_analysis"
            )

            retrieval_trace = retrieval_result.get(
                "retrieval_trace",
                [],
            )

            retrieval_summary = {
                "sections_found": len(sections),
                "retrieval_rounds": len(retrieval_trace),
                "query_analysis": query_analysis,
            }

            if LANGFUSE_LOG_CONTENT:
                retrieval_summary["retrieval_trace"] = retrieval_trace

                retrieval_summary["retrieved_sections"] = [
                    {
                        "filename": section.get("filename"),
                        "document_id": section.get("document_id"),
                        "section_title": section.get("section_title"),
                        "start_page": section.get("start_page"),
                        "end_page": section.get("end_page"),
                        "content": section.get("content"),
                    }
                    for section in sections
                ]

            if not sections:
                response = {
                    "question": request.question,
                    "document_id": request.document_id,
                    "query_analysis": query_analysis,
                    "sections_found": 0,
                    "answer": (
                        "I could not find relevant information "
                        "in the uploaded documents."
                    ),
                    "citations": [],
                    "sources": [],
                }

                update_observation(
                    query_observation,
                    output={
                        "status": "no_relevant_sections_found",
                        "sections_found": 0,
                        "citations_generated": 0,
                    },
                    metadata={
                        "retrieval_status": "no_results",
                    },
                )

                logger.info(
                    "No relevant document sections found: "
                    "document_id=%s",
                    request.document_id,
                )

                return jsonable_encoder(response)

            answer_result = generate_answer(
                question=request.question,
                retrieved_sections=sections,
            )

            citations = answer_result.get("citations", [])

            sources = []

            for section in sections:
                sources.append({
                    "filename": section.get(
                        "filename",
                        "Unknown document",
                    ),
                    "document_id": section.get("document_id"),
                    "section": section.get(
                        "section_title",
                        "Unknown section",
                    ),
                    "start_page": section.get("start_page"),
                    "end_page": section.get("end_page"),
                    "relevance_score": section.get(
                        "relevance_score"
                    ),
                })

            answer_text = answer_result.get("answer", "")

            response = {
                "question": request.question,
                "document_id": request.document_id,
                "query_analysis": query_analysis,
                "sections_found": len(sections),
                "answer": answer_text,
                "citations": citations,
                "sources": sources,
            }

            trace_output = {
                "status": "success",
                "sections_found": len(sections),
                "citations_generated": len(citations),
                "sources_found": len(sources),
                "retrieval_rounds": len(retrieval_trace),
            }

            if LANGFUSE_LOG_CONTENT:
                trace_output["answer"] = answer_text
                trace_output["citations"] = citations
                trace_output["sources"] = sources

            update_observation(
                query_observation,
                output=trace_output,
                metadata={
                    "retrieval_status": "completed",
                    "answer_status": "generated",
                },
            )

            logger.info(
                "Document query completed: document_id=%s, "
                "sections=%s, citations=%s",
                request.document_id,
                len(sections),
                len(citations),
            )

            return jsonable_encoder(response)

    except ValueError as exc:
        logger.warning(
            "Invalid document query: %s",
            str(exc),
        )

        raise HTTPException(
            status_code=400,
            detail=str(exc),
        )

    except PyMongoError:
        logger.exception(
            "MongoDB error during document retrieval"
        )

        raise HTTPException(
            status_code=500,
            detail="Failed to retrieve documents from MongoDB.",
        )

    except Exception:
        logger.exception(
            "Unexpected error during document query"
        )

        raise HTTPException(
            status_code=500,
            detail=(
                "Document query failed. "
                "Check the backend terminal."
            ),
        )


@router.get("/{document_id}/pdf")
def get_document_pdf(
    document_id: str,
    page: int | None = Query(
        default=None,
        ge=1,
    ),
):
    """
    Retrieve and serve the original uploaded PDF.

    Used by the original PDF Preview.
    """

    try:
        document = documents_collection.find_one(
            {"document_id": document_id},
            {
                "filename": 1,
                "pdf_bytes": 1,
            },
        )

        if not document:
            raise HTTPException(
                status_code=404,
                detail="Document not found.",
            )

        pdf_bytes = document.get("pdf_bytes")

        if not isinstance(pdf_bytes, bytes) or not pdf_bytes:
            raise HTTPException(
                status_code=404,
                detail=(
                    "Original PDF is not stored for this document. "
                    "Re-upload it after enabling PDF storage."
                ),
            )

        filename = document.get(
            "filename",
            "document.pdf",
        )

        safe_filename = quote(
            filename,
            safe="",
        )

        headers = {
            "Content-Disposition": (
                f"inline; filename*=UTF-8''{safe_filename}"
            ),
            "Accept-Ranges": "bytes",
            "Cache-Control": "private, no-cache",
            "X-Content-Type-Options": "nosniff",
        }

        return Response(
            content=pdf_bytes,
            media_type="application/pdf",
            headers=headers,
        )

    except HTTPException:
        raise

    except PyMongoError:
        logger.exception(
            "MongoDB error while retrieving original PDF"
        )

        raise HTTPException(
            status_code=500,
            detail="Failed to retrieve the original PDF.",
        )

    except Exception:
        logger.exception(
            "Unexpected error while retrieving original PDF"
        )

        raise HTTPException(
            status_code=500,
            detail="Unable to open the original PDF.",
        )


@router.get("/{document_id}/formatted")
def get_formatted_document(document_id: str):
    """Retrieve the formatted representation of an uploaded PDF."""

    try:
        document = documents_collection.find_one(
            {"document_id": document_id},
            {
                "_id": 1,
                "document_id": 1,
                "filename": 1,
                "total_pages": 1,
                "formatted_document": 1,
            },
        )

        if not document:
            raise HTTPException(
                status_code=404,
                detail="Document not found.",
            )

        formatted_document = document.get(
            "formatted_document"
        )

        if not isinstance(formatted_document, dict):
            raise HTTPException(
                status_code=404,
                detail="Formatted document is not available.",
            )

        filename = document.get(
            "filename",
            "document.pdf",
        )

        formatted_content = _safe_list(
            formatted_document.get("formatted_content", [])
        )

        response = {
            "document_id": document.get("document_id"),

            "mongo_id": (
                str(document["_id"])
                if document.get("_id") is not None
                else None
            ),

            "filename": filename,

            "document_title": formatted_document.get(
                "document_title",
                filename,
            ),

            "total_pages": formatted_document.get(
                "total_pages",
                document.get("total_pages", 0),
            ),

            "formatted_content": formatted_content,

            "markdown_content": formatted_document.get(
                "markdown_content",
                "",
            ),

            "summary": formatted_document.get(
                "summary",
                "",
            ),

            "formatting_status": formatted_document.get(
                "formatting_status",
                "unknown",
            ),
        }

        return jsonable_encoder(response)

    except HTTPException:
        raise

    except PyMongoError:
        logger.exception(
            "MongoDB error while retrieving formatted document"
        )

        raise HTTPException(
            status_code=500,
            detail=(
                "Database error while retrieving "
                "formatted document."
            ),
        )

    except Exception:
        logger.exception(
            "Unexpected error while retrieving formatted document"
        )

        raise HTTPException(
            status_code=500,
            detail="Unable to retrieve formatted document.",
        )


@router.get("/{document_id}/index-structure")
def get_index_structure(document_id: str):
    """
    Retrieve the saved PageIndex tree and existing
    text, table, and diagram indexes.
    """

    try:
  

        document = documents_collection.find_one(
            {"document_id": document_id},
            {
                "_id": 0,
                "document_id": 1,
                "filename": 1,
                "total_pages": 1,
                "formatted_document.document_title": 1,
            },
        )

        if not document:
            raise HTTPException(
                status_code=404,
                detail="Document not found.",
            )


        page_index_tree = (
            page_index_trees_collection.find_one(
                {"document_id": document_id},
                {"_id": 0},
            )
        )

        if not page_index_tree:
            logger.warning(
                "PageIndex tree not found for document_id=%s",
                document_id,
            )

       

        visual_data = (
            visual_extractions_collection.find_one(
                {"document_id": document_id},
                {
                    "_id": 0,
                    "logical_tables": 1,
                    "pages.page_number": 1,
                    "pages.regions": 1,
                    "pages.embedded_images": 1,
                    "visual_pages.page_number": 1,
                    "visual_pages.regions": 1,
                    "visual_pages.embedded_images": 1,
                },
            )
        )


        text_records = _get_text_index_records(
            document
        )

        table_records = _get_table_index_records(
            visual_data
        )

        diagram_records = _get_diagram_index_records(
            visual_data
        )

     

        formatted_document = document.get(
            "formatted_document",
            {},
        )

        if not isinstance(formatted_document, dict):
            formatted_document = {}

        document_title = (
            formatted_document.get("document_title")
            or document.get("filename")
            or "Untitled document"
        )

    

        response = {
            "document_id": document_id,
            "filename": document.get(
                "filename",
                "document.pdf",
            ),
            "document_title": document_title,
            "total_pages": document.get(
                "total_pages",
                0,
            ),

            "page_index_tree": page_index_tree,

            "indexes": {
                "text": {
                    "label": "Text Index",
                    "count": len(text_records),
                    "records": text_records,
                },
                "table": {
                    "label": "Table Index",
                    "count": len(table_records),
                    "records": table_records,
                },
                "diagram": {
                    "label": "Diagram / Image Index",
                    "count": len(diagram_records),
                    "records": diagram_records,
                },
            },

            "total_index_records": (
                len(text_records)
                + len(table_records)
                + len(diagram_records)
            ),
        }

        logger.info(
            "Index structure retrieved: "
            "document_id=%s, tree_found=%s, "
            "text=%s, tables=%s, diagrams=%s",
            document_id,
            bool(page_index_tree),
            len(text_records),
            len(table_records),
            len(diagram_records),
        )

        return jsonable_encoder(response)

    except HTTPException:
        raise

    except PyMongoError:
        logger.exception(
            "MongoDB error while retrieving index structure"
        )

        raise HTTPException(
            status_code=500,
            detail=(
                "Database error while retrieving "
                "index structure."
            ),
        )

    except Exception:
        logger.exception(
            "Unexpected error while retrieving index structure"
        )

        raise HTTPException(
            status_code=500,
            detail=(
                "Unable to retrieve document "
                "index structure."
            ),
        )


@router.get(
    "/{document_id}/index-structure/{category}/{index_id}/markdown"
)
def get_index_record_markdown(
    document_id: str,
    category: str,
    index_id: str,
):
    """
    Retrieve the already-stored Markdown for one index record.

    Supported categories:
        text
        table
        diagram

    Uses the record's existing persistent index_id.

    Does not generate Markdown, create IDs, re-run extraction,
    or call an LLM.
    """

    category = category.strip().lower()
    index_id = index_id.strip()

    if category not in {"text", "table", "diagram"}:
        raise HTTPException(
            status_code=400,
            detail=(
                "Invalid index category. "
                "Supported categories are text, table, and diagram."
            ),
        )

    if not index_id:
        raise HTTPException(
            status_code=400,
            detail="Index ID cannot be empty.",
        )

    try:
        document = documents_collection.find_one(
            {"document_id": document_id},
            {
                "_id": 0,
                "document_id": 1,
                "filename": 1,
                "formatted_document.formatted_content": 1,
            },
        )

        if not document:
            raise HTTPException(
                status_code=404,
                detail="Document not found.",
            )

        visual_data = None

        if category in {"table", "diagram"}:

            visual_data = visual_extractions_collection.find_one(
                {"document_id": document_id},
                {
                    "_id": 0,
                    "logical_tables": 1,
                    "pages.page_number": 1,
                    "pages.regions": 1,
                    "pages.embedded_images": 1,
                    "visual_pages.page_number": 1,
                    "visual_pages.regions": 1,
                    "visual_pages.embedded_images": 1,
                },
            )

        markdown = _find_stored_markdown(
            document=document,
            visual_data=visual_data,
            category=category,
            index_id=index_id,
        )

        if markdown is None:
            raise HTTPException(
                status_code=404,
                detail=(
                    "Stored Markdown was not found for "
                    "the requested index record."
                ),
            )

        logger.info(
            "Stored Markdown retrieved: document_id=%s, "
            "category=%s, index_id=%s",
            document_id,
            category,
            index_id,
        )

        return jsonable_encoder({
            "document_id": document_id,
            "category": category,
            "index_id": index_id,
            "filename": document.get("filename"),
            "markdown_content": markdown,
        })

    except HTTPException:
        raise

    except PyMongoError:
        logger.exception(
            "MongoDB error while retrieving index Markdown"
        )

        raise HTTPException(
            status_code=500,
            detail="Database error while retrieving stored Markdown.",
        )

    except Exception:
        logger.exception(
            "Unexpected error while retrieving index Markdown"
        )

        raise HTTPException(
            status_code=500,
            detail="Unable to retrieve stored Markdown.",
        )




@router.get("/{document_id}/visual-extractions")
def get_visual_extractions(document_id: str):
    """
    Retrieve all visual extraction data for an uploaded PDF.

    Returns the existing detailed visual extraction response.
    """

    try:
        visual_data = visual_extractions_collection.find_one(
            {"document_id": document_id},
        )

        if not visual_data:
            raise HTTPException(
                status_code=404,
                detail=(
                    "Visual extraction data not found "
                    "for this document."
                ),
            )

        mongo_id = visual_data.get("_id")

        visual_data.pop("_id", None)
        visual_data.pop("output_directory", None)

        visual_data["mongo_id"] = (
            str(mongo_id)
            if mongo_id is not None
            else None
        )

        visual_data = _prepare_visual_response(
            visual_data=visual_data,
            document_id=document_id,
        )

        logger.info(
            "Visual extraction retrieved: document_id=%s, "
            "pages=%s, logical_tables=%s",
            document_id,
            len(visual_data.get("pages", [])),
            len(visual_data.get("logical_tables", [])),
        )

        return jsonable_encoder(visual_data)

    except HTTPException:
        raise

    except PyMongoError:
        logger.exception(
            "MongoDB error while retrieving visual extraction data"
        )

        raise HTTPException(
            status_code=500,
            detail=(
                "Database error while retrieving "
                "visual extraction data."
            ),
        )

    except Exception:
        logger.exception(
            "Unexpected error while retrieving visual extraction data"
        )

        raise HTTPException(
            status_code=500,
            detail="Unable to retrieve visual extraction data.",
        )




@router.get(
    "/{document_id}/visual-extractions/images/{page_number}/{region_id}"
)
def get_visual_region_image(
    document_id: str,
    page_number: int,
    region_id: str,
):
    """Retrieve a cropped visual region image."""

    try:
        visual_data = visual_extractions_collection.find_one(
            {"document_id": document_id},
            {
                "_id": 0,
                "pages": 1,
                "visual_pages": 1,
            },
        )

        if not visual_data:
            raise HTTPException(
                status_code=404,
                detail="Visual extraction data not found.",
            )

        pages = _get_visual_pages(visual_data)

        page_data = next(
            (
                page
                for page in pages
                if isinstance(page, dict)
                and page.get("page_number") == page_number
            ),
            None,
        )

        if not page_data:
            raise HTTPException(
                status_code=404,
                detail=f"Page {page_number} not found.",
            )

        regions = _safe_list(
            page_data.get("regions", [])
        )

        region_data = next(
            (
                region
                for region in regions
                if isinstance(region, dict)
                and region.get("region_id") == region_id
            ),
            None,
        )

        if not region_data:
            raise HTTPException(
                status_code=404,
                detail="Visual region not found.",
            )

        image_path = _get_embedded_image_path(
            region_data
        )

        return _serve_visual_image(image_path)

    except HTTPException:
        raise

    except PyMongoError:
        logger.exception(
            "MongoDB error while retrieving visual region image"
        )

        raise HTTPException(
            status_code=500,
            detail=(
                "Database error while retrieving "
                "visual region image."
            ),
        )

    except Exception:
        logger.exception(
            "Unexpected error while retrieving visual region image"
        )

        raise HTTPException(
            status_code=500,
            detail="Unable to retrieve visual region image.",
        )


@router.get(
    "/{document_id}/visual-extractions/embedded-images/"
    "{page_number}/{image_index}"
)
def get_embedded_image(
    document_id: str,
    page_number: int,
    image_index: int,
):
    """
    Retrieve an individual embedded image from a PDF page.

    image_index is the image's array position.
    It is not a persistent record ID.
    """

    try:
        if page_number < 1:
            raise HTTPException(
                status_code=400,
                detail="Page number must be greater than zero.",
            )

        if image_index < 0:
            raise HTTPException(
                status_code=400,
                detail="Image index cannot be negative.",
            )

        visual_data = visual_extractions_collection.find_one(
            {"document_id": document_id},
            {
                "_id": 0,
                "pages": 1,
                "visual_pages": 1,
            },
        )

        if not visual_data:
            raise HTTPException(
                status_code=404,
                detail="Visual extraction data not found.",
            )

        pages = _get_visual_pages(visual_data)

        page_data = next(
            (
                page
                for page in pages
                if isinstance(page, dict)
                and page.get("page_number") == page_number
            ),
            None,
        )

        if not page_data:
            raise HTTPException(
                status_code=404,
                detail=f"Page {page_number} not found.",
            )

        embedded_images = page_data.get(
            "embedded_images",
            [],
        )

        if not isinstance(embedded_images, list):
            raise HTTPException(
                status_code=404,
                detail="Embedded images are not available.",
            )

        if image_index >= len(embedded_images):
            raise HTTPException(
                status_code=404,
                detail=(
                    f"Embedded image {image_index} "
                    f"not found on page {page_number}."
                ),
            )

        image_data = embedded_images[image_index]

        if not isinstance(image_data, dict):
            raise HTTPException(
                status_code=404,
                detail="Invalid embedded image metadata.",
            )

        image_path = _get_embedded_image_path(
            image_data
        )

        if not image_path:
            raise HTTPException(
                status_code=404,
                detail="Embedded image file path is unavailable.",
            )

        logger.info(
            "Serving embedded image: document_id=%s, "
            "page=%s, image_index=%s",
            document_id,
            page_number,
            image_index,
        )

        return _serve_visual_image(image_path)

    except HTTPException:
        raise

    except PyMongoError:
        logger.exception(
            "MongoDB error while retrieving embedded image"
        )

        raise HTTPException(
            status_code=500,
            detail=(
                "Database error while retrieving "
                "embedded image."
            ),
        )

    except Exception:
        logger.exception(
            "Unexpected error while retrieving embedded image"
        )

        raise HTTPException(
            status_code=500,
            detail="Unable to retrieve embedded image.",
        )
