import { useEffect, useMemo, useRef, useState } from "react";
import {
  ChevronLeft,
  ChevronRight,
  Minus,
  Plus,
} from "lucide-react";

import { Document, Page, pdfjs } from "react-pdf";
import { getDocumentPdfUrl } from "../services/api";

import "react-pdf/dist/Page/AnnotationLayer.css";
import "react-pdf/dist/Page/TextLayer.css";

pdfjs.GlobalWorkerOptions.workerSrc = new URL(
  "pdfjs-dist/build/pdf.worker.min.mjs",
  import.meta.url
).toString();

function clamp(value, min, max) {
  return Math.min(Math.max(value, min), max);
}

function normalizeRotation(value) {
  return ((Number(value) || 0) % 360 + 360) % 360;
}

function getBlockPage(block) {
  const page = Number(
    block?.page_number ??
      block?.source_page ??
      block?.page ??
      block?.page_num ??
      1
  );

  return Number.isFinite(page) && page > 0 ? page : 1;
}

function getBlockId(block, index = 0) {
  return String(
    block?.block_id ??
      block?.index_id ??
      block?.region_id ??
      block?.id ??
      `${block?.type || "block"}-${getBlockPage(block)}-${index}`
  );
}

function getBlockColorType(block) {
  const type = String(
    block?.type ||
      block?.category ||
      block?.kind ||
      block?.region_type ||
      "text"
  ).toLowerCase();

  if (type.includes("table")) return "table";

  if (
    type.includes("figure") ||
    type.includes("diagram") ||
    type.includes("image") ||
    type.includes("chart") ||
    type.includes("visual") ||
    type.includes("graphic")
  ) {
    return "diagram";
  }

  return "text";
}



function normalizeRect(rect) {
  if (Array.isArray(rect) && rect.length >= 4) {
    const values = rect.slice(0, 4).map(Number);

    if (!values.every(Number.isFinite)) return null;

    return {
      x0: Math.min(values[0], values[2]),
      y0: Math.min(values[1], values[3]),
      x1: Math.max(values[0], values[2]),
      y1: Math.max(values[1], values[3]),
    };
  }

  if (!rect || typeof rect !== "object") return null;

  const x0 = Number(
    rect.x0 ?? rect.x ?? rect.left
  );

  const y0 = Number(
    rect.y0 ?? rect.y ?? rect.top
  );

  let x1 = Number(
    rect.x1 ?? rect.right
  );

  let y1 = Number(
    rect.y1 ?? rect.bottom
  );

  if (!Number.isFinite(x1) && Number.isFinite(Number(rect.width))) {
    x1 = x0 + Number(rect.width);
  }

  if (!Number.isFinite(y1) && Number.isFinite(Number(rect.height))) {
    y1 = y0 + Number(rect.height);
  }

  if (![x0, y0, x1, y1].every(Number.isFinite)) {
    return null;
  }

  return {
    x0: Math.min(x0, x1),
    y0: Math.min(y0, y1),
    x1: Math.max(x0, x1),
    y1: Math.max(y0, y1),
  };
}

function getRectFromItem(item) {
  if (Array.isArray(item)) return item;

  if (!item || typeof item !== "object") return null;

  return (
    item.bbox ??
    item.rect ??
    item.bounding_box ??
    item.boundingBox ??
    item.coordinates ??
    null
  );
}



function normalizeCoordinateSystem(value) {
  const system = String(value || "")
    .toLowerCase()
    .trim();

  if (!system) return "";

  if (
    system.includes("layout_detection") ||
    system.includes("render_pixels") ||
    system.includes("render_pixel") ||
    system.includes("rendered_image") ||
    system.includes("image_pixels") ||
    system === "render"
  ) {
    return "render_pixels";
  }

  if (
    system.includes("pymupdf") ||
    system.includes("pdf_points") ||
    system.includes("unrotated")
  ) {
    return "pymupdf_unrotated";
  }

  if (system.includes("rotated_page")) {
    return "rotated_page";
  }

  if (
    system.includes("display_coordinates") ||
    system.includes("display")
  ) {
    return "display_coordinates";
  }

  return system;
}

function getCoordinateSystem(
  block,
  rect,
  geometry,
  explicitSystem,
  renderWidth,
  renderHeight
) {
  const declaredSystem = normalizeCoordinateSystem(
    explicitSystem ||
      block?.coordinate_system ||
      block?.bbox_coordinate_system ||
      block?.metadata?.coordinate_system
  );

  if (declaredSystem) return declaredSystem;

  const source = String(
    block?.source ||
      block?.extraction_source ||
      block?.metadata?.source ||
      ""
  ).toLowerCase();

  if (
    source.includes("layout_detection") ||
    source.includes("render_pixels") ||
    source.includes("rendered_image")
  ) {
    return "render_pixels";
  }

  const box = normalizeRect(rect);

  const rw = Number(
    renderWidth ??
      block?.render_width ??
      block?.page_render_width ??
      block?.image_width
  );

  const rh = Number(
    renderHeight ??
      block?.render_height ??
      block?.page_render_height ??
      block?.image_height
  );

  const pw = Number(geometry?.width);
  const ph = Number(geometry?.height);

  if (
    box &&
    rw > 0 &&
    rh > 0 &&
    pw > 0 &&
    ph > 0
  ) {
    const exceedsPdf =
      box.x1 > pw * 1.05 ||
      box.y1 > ph * 1.05;

    const fitsRendered =
      box.x1 <= rw * 1.05 &&
      box.y1 <= rh * 1.05;

    if (exceedsPdf && fitsRendered) {
      return "render_pixels";
    }
  }

  // Default to PyMuPDF PDF-point coordinates.
  return "pymupdf_unrotated";
}


function getBlockRectangles(block, geometry) {
  if (!block) return [];

  const commonRenderWidth =
    block.render_width ??
    block.page_render_width ??
    block.image_width ??
    block.page_geometry?.render_width;

  const commonRenderHeight =
    block.render_height ??
    block.page_render_height ??
    block.image_height ??
    block.page_geometry?.render_height;

  const commonCoordinateSystem =
    block.coordinate_system ||
    block.bbox_coordinate_system ||
    block.page_geometry?.coordinate_system;

  const makeRectangle = ({
    rect,
    page,
    coordinateSystem,
    renderWidth,
    renderHeight,
    sourceBlockId,
  }) => {
    if (!rect || !normalizeRect(rect)) return null;

    const pageNumber = Number(
      page || getBlockPage(block)
    );

    const effectiveRenderWidth =
      renderWidth ?? commonRenderWidth;

    const effectiveRenderHeight =
      renderHeight ?? commonRenderHeight;

    return {
      rect,
      page: pageNumber,
      coordinateSystem: getCoordinateSystem(
        block,
        rect,
        geometry,
        coordinateSystem || commonCoordinateSystem,
        effectiveRenderWidth,
        effectiveRenderHeight
      ),
      renderWidth: effectiveRenderWidth,
      renderHeight: effectiveRenderHeight,
      sourceBlockId: sourceBlockId || null,
    };
  };



  if (
    Array.isArray(block.page_rectangles) &&
    block.page_rectangles.length > 0
  ) {
    return block.page_rectangles
      .map((item) =>
        makeRectangle({
          rect: getRectFromItem(item),
          page:
            item.page_number ??
            item.page ??
            block.page_number,
          coordinateSystem:
            item.coordinate_system ??
            item.bbox_coordinate_system,
          renderWidth: item.render_width,
          renderHeight: item.render_height,
          sourceBlockId: item.source_block_id,
        })
      )
      .filter(Boolean);
  }



  const highlightRectangles =
    block.highlight_rectangles ??
    block.rectangles ??
    null;

  if (
    Array.isArray(highlightRectangles) &&
    highlightRectangles.length > 0
  ) {
    const results = highlightRectangles
      .map((item) => {
        const isObject =
          item &&
          typeof item === "object" &&
          !Array.isArray(item);

        return makeRectangle({
          rect: getRectFromItem(item),
          page: isObject
            ? item.page_number ??
              item.page ??
              block.page_number
            : block.page_number,
          coordinateSystem: isObject
            ? item.coordinate_system ??
              item.bbox_coordinate_system
            : commonCoordinateSystem,
          renderWidth: isObject
            ? item.render_width
            : undefined,
          renderHeight: isObject
            ? item.render_height
            : undefined,
          sourceBlockId: isObject
            ? item.source_block_id
            : undefined,
        });
      })
      .filter(Boolean);

    if (results.length) return results;
  }


  if (
    Array.isArray(block.bboxes) &&
    block.bboxes.length > 0
  ) {
    const results = block.bboxes
      .map((item) => {
        const isObject =
          item &&
          typeof item === "object" &&
          !Array.isArray(item);

        return makeRectangle({
          rect: getRectFromItem(item),
          page: isObject
            ? item.page_number ??
              item.page ??
              item.source_page ??
              block.page_number
            : block.page_number,
          coordinateSystem: isObject
            ? item.coordinate_system ??
              item.bbox_coordinate_system ??
              block.coordinate_system
            : block.coordinate_system,
          renderWidth: isObject
            ? item.render_width
            : undefined,
          renderHeight: isObject
            ? item.render_height
            : undefined,
          sourceBlockId: isObject
            ? item.source_block_id ??
              item.source_block_index_id ??
              item.block_id
            : undefined,
        });
      })
      .filter(Boolean);

    if (results.length) return results;
  }

  

  const mainRect =
    block.bbox ??
    block.bounding_box ??
    block.boundingBox ??
    block.rect ??
    block.coordinates;

  if (mainRect) {
    const result = makeRectangle({
      rect: mainRect,
      page: getBlockPage(block),
    });

    if (result) return [result];
  }


  if (Array.isArray(block.segments)) {
    return block.segments
      .map((segment) =>
        makeRectangle({
          rect: getRectFromItem(segment),
          page:
            segment?.page_number ??
            segment?.page ??
            segment?.source_page ??
            getBlockPage(block),
          coordinateSystem:
            segment?.coordinate_system ??
            segment?.bbox_coordinate_system,
          renderWidth: segment?.render_width,
          renderHeight: segment?.render_height,
          sourceBlockId: segment?.source_block_id,
        })
      )
      .filter(Boolean);
  }

  return [];
}


function transformRectangle({
  rect,
  coordinateSystem,
  pageWidth,
  pageHeight,
  displayWidth,
  displayHeight,
  rotation,
  renderWidth,
  renderHeight,
}) {
  const box = normalizeRect(rect);

  if (!box) return null;

  const angle = normalizeRotation(rotation);

  const visibleWidth =
    Number(displayWidth) ||
    (angle === 90 || angle === 270
      ? pageHeight
      : pageWidth);

  const visibleHeight =
    Number(displayHeight) ||
    (angle === 90 || angle === 270
      ? pageWidth
      : pageHeight);

  const originalWidth = Number(pageWidth);
  const originalHeight = Number(pageHeight);

  if (
    !originalWidth ||
    !originalHeight ||
    !visibleWidth ||
    !visibleHeight
  ) {
    return null;
  }

  let { x0, y0, x1, y1 } = box;

  const system = normalizeCoordinateSystem(
    coordinateSystem || "pymupdf_unrotated"
  );

 

  if (system === "render_pixels") {
    const sourceWidth = Number(renderWidth);
    const sourceHeight = Number(renderHeight);

    if (
      !Number.isFinite(sourceWidth) ||
      !Number.isFinite(sourceHeight) ||
      sourceWidth <= 0 ||
      sourceHeight <= 0
    ) {
      return null;
    }

    const scaleX = visibleWidth / sourceWidth;
    const scaleY = visibleHeight / sourceHeight;

    x0 *= scaleX;
    x1 *= scaleX;
    y0 *= scaleY;
    y1 *= scaleY;
  }


  else if (
    system === "rotated_page" ||
    system === "display_coordinates"
  ) {
  }

  

  else {
    const original = {
      x0,
      y0,
      x1,
      y1,
    };

    if (angle === 90) {
      x0 = originalHeight - original.y1;
      x1 = originalHeight - original.y0;
      y0 = original.x0;
      y1 = original.x1;
    } else if (angle === 180) {
      x0 = originalWidth - original.x1;
      x1 = originalWidth - original.x0;
      y0 = originalHeight - original.y1;
      y1 = originalHeight - original.y0;
    } else if (angle === 270) {
      x0 = original.y0;
      x1 = original.y1;
      y0 = originalWidth - original.x1;
      y1 = originalWidth - original.x0;
    }
  }


  x0 = clamp(x0, 0, visibleWidth);
  x1 = clamp(x1, 0, visibleWidth);

  y0 = clamp(y0, 0, visibleHeight);
  y1 = clamp(y1, 0, visibleHeight);

  if (
    ![x0, y0, x1, y1].every(Number.isFinite) ||
    x1 <= x0 ||
    y1 <= y0
  ) {
    return null;
  }

  return {
    left: `${(x0 / visibleWidth) * 100}%`,
    top: `${(y0 / visibleHeight) * 100}%`,
    width: `${((x1 - x0) / visibleWidth) * 100}%`,
    height: `${((y1 - y0) / visibleHeight) * 100}%`,
  };
}


export default function PdfViewer({
  documentId,
  initialPage = 1,
  citation = null,
  selectedBlock = null,
  contentBlocks = [],
  onBlockSelect = () => {},
}) {
  const [pdfError, setPdfError] = useState("");
  const [numPages, setNumPages] = useState(0);

  const [pageNumber, setPageNumber] = useState(
    Math.max(1, Number(initialPage) || 1)
  );

  const [pageWidth, setPageWidth] = useState(650);
  const [zoom, setZoom] = useState(1);

  const [pageGeometry, setPageGeometry] = useState(null);
  const [hoveredHighlightId, setHoveredHighlightId] = useState(null);

  const documentAreaRef = useRef(null);

 

  const pdfUrl = useMemo(() => {
    if (!documentId) return "";

    try {
      return getDocumentPdfUrl(documentId);
    } catch (error) {
      console.error("Unable to create PDF URL:", error);
      return "";
    }
  }, [documentId]);


  useEffect(() => {
    setPdfError("");
    setNumPages(0);
    setPageGeometry(null);
    setHoveredHighlightId(null);

    setPageNumber(
      Math.max(1, Number(initialPage) || 1)
    );

    setZoom(1);
  }, [documentId, initialPage]);

 

  useEffect(() => {
    if (!selectedBlock) return;

    const selectedPage = getBlockPage(selectedBlock);

    setPageNumber(
      numPages > 0
        ? clamp(selectedPage, 1, numPages)
        : selectedPage
    );
  }, [selectedBlock, numPages]);


  useEffect(() => {
    const element = documentAreaRef.current;

    if (!element) return undefined;

    const updateWidth = () => {
      const availableWidth = element.clientWidth - 40;

      setPageWidth(
        Math.max(220, Math.min(900, availableWidth))
      );
    };

    updateWidth();

    const observer = new ResizeObserver(updateWidth);

    observer.observe(element);

    return () => observer.disconnect();
  }, []);


  const pageBlocks = useMemo(() => {
    if (!Array.isArray(contentBlocks)) return [];

    return contentBlocks.flatMap((block, index) => {
      const rectangles = getBlockRectangles(
        block,
        pageGeometry
      );

      return rectangles
        .filter(
          (item) =>
            Number(item.page) === Number(pageNumber)
        )
        .map((item, rectIndex) => ({
          block,
          blockId: getBlockId(block, index),
          colorType: getBlockColorType(block),
          rect: item.rect,
          coordinateSystem: item.coordinateSystem,
          renderWidth: item.renderWidth,
          renderHeight: item.renderHeight,
          sourceBlockId: item.sourceBlockId,
          page: item.page,
          rectIndex,
        }));
    });
  }, [contentBlocks, pageNumber, pageGeometry]);

  const selectedBlockId = selectedBlock
    ? getBlockId(selectedBlock)
    : null;


  function handleDocumentLoad({ numPages: totalPages }) {
    setNumPages(totalPages);
    setPdfError("");

    setPageNumber((current) =>
      clamp(current, 1, totalPages)
    );
  }

  function handlePageLoad(pdfPage) {
    const originalViewport = pdfPage.getViewport({
      scale: 1,
      rotation: 0,
    });

    const displayViewport = pdfPage.getViewport({
      scale: 1,
      rotation: pdfPage.rotate,
    });

    setPageGeometry({
      width: originalViewport.width,
      height: originalViewport.height,

      displayWidth: displayViewport.width,
      displayHeight: displayViewport.height,

      rotation: normalizeRotation(pdfPage.rotate),
    });

    setPdfError("");
  }

  function handlePdfError(error) {
    console.error("PDF viewer error:", error);

    setPdfError(
      error?.message ||
        "Unable to load or render this PDF."
    );
  }


  function changePage(nextPage) {
    setPageNumber(
      clamp(nextPage, 1, Math.max(1, numPages))
    );

    setPageGeometry(null);
    setHoveredHighlightId(null);
  }


  function changeZoom(amount) {
    setZoom((current) =>
      clamp(
        Number((current + amount).toFixed(2)),
        0.6,
        1.8
      )
    );
  }


  function handlePdfBlockClick(block, item, event) {
    event.preventDefault();
    event.stopPropagation();

    onBlockSelect?.({
      ...block,
      page_number: item.page,
      _selected_source_block_id:
        item.sourceBlockId || null,
    });
  }


  const categoryColors = {
    text: {
      border: "rgba(234, 179, 8, 0.95)",
      background: "rgba(250, 204, 21, 0.16)",
      hoverBorder: "rgba(202, 138, 4, 1)",
      hoverBackground: "rgba(250, 204, 21, 0.27)",
      selectedBorder: "rgba(161, 98, 7, 1)",
      selectedBackground: "rgba(250, 204, 21, 0.30)",
    },

    table: {
      border: "rgba(59, 130, 246, 0.95)",
      background: "rgba(59, 130, 246, 0.13)",
      hoverBorder: "rgba(37, 99, 235, 1)",
      hoverBackground: "rgba(59, 130, 246, 0.24)",
      selectedBorder: "rgba(29, 78, 216, 1)",
      selectedBackground: "rgba(59, 130, 246, 0.28)",
    },

    diagram: {
      border: "rgba(139, 92, 246, 0.95)",
      background: "rgba(139, 92, 246, 0.14)",
      hoverBorder: "rgba(124, 58, 237, 1)",
      hoverBackground: "rgba(139, 92, 246, 0.25)",
      selectedBorder: "rgba(109, 40, 217, 1)",
      selectedBackground: "rgba(139, 92, 246, 0.29)",
    },
  };


  function renderBlockHighlights() {
    if (!pageGeometry) return null;

    return pageBlocks.map((item) => {
      const position = transformRectangle({
        rect: item.rect,
        coordinateSystem: item.coordinateSystem,

        pageWidth: pageGeometry.width,
        pageHeight: pageGeometry.height,

        displayWidth: pageGeometry.displayWidth,
        displayHeight: pageGeometry.displayHeight,

        rotation: pageGeometry.rotation,

        renderWidth: item.renderWidth,
        renderHeight: item.renderHeight,
      });

      if (!position) return null;

      const isSelected =
        selectedBlockId === item.blockId;

      const highlightId =
        `${item.blockId}-${item.rectIndex}-${item.page}`;

      const colors =
        categoryColors[item.colorType] ||
        categoryColors.text;

      const isHovered =
        hoveredHighlightId === highlightId;

      const highlightStyle = {
        ...position,

        border: `${isSelected ? 3 : 2}px solid ${
          isSelected
            ? colors.selectedBorder
            : isHovered
              ? colors.hoverBorder
              : colors.border
        }`,

        backgroundColor: isSelected
          ? colors.selectedBackground
          : isHovered
            ? colors.hoverBackground
            : colors.background,

        boxSizing: "border-box",
        pointerEvents: "auto",
        cursor: "pointer",

        transition:
          "background-color 120ms ease, border-color 120ms ease, box-shadow 120ms ease",

        zIndex: isSelected ? 3 : isHovered ? 2 : 1,

        boxShadow: isSelected
          ? `0 0 0 1px ${colors.selectedBorder}`
          : isHovered
            ? `0 0 0 1px ${colors.hoverBorder}`
            : "none",
      };

      return (
        <div
          key={highlightId}
          role="button"
          tabIndex={0}
          title={`Select ${item.colorType} on page ${item.page}`}
          aria-label={`Select extracted ${item.colorType}`}
          aria-pressed={isSelected}
          className={[
            "pdf-highlight",
            "clickable-block-highlight",
            `pdf-highlight-${item.colorType}`,
            isSelected ? "selected-block-highlight" : "",
          ]
            .filter(Boolean)
            .join(" ")}
          style={highlightStyle}
          onMouseEnter={() =>
            setHoveredHighlightId(highlightId)
          }
          onMouseLeave={() =>
            setHoveredHighlightId(null)
          }
          onClick={(event) =>
            handlePdfBlockClick(
              item.block,
              item,
              event
            )
          }
          onKeyDown={(event) => {
            if (
              event.key === "Enter" ||
              event.key === " "
            ) {
              handlePdfBlockClick(
                item.block,
                item,
                event
              );
            }
          }}
        />
      );
    });
  }


  function renderCitationHighlights() {
    if (!citation || !pageGeometry) return null;

    const citationPage = Number(
      citation.page_number || 1
    );

    if (citationPage !== pageNumber) return null;

    const rectangles = Array.isArray(
      citation.highlight_rectangles
    )
      ? citation.highlight_rectangles
      : [];

    return rectangles.map((rect, index) => {
      const position = transformRectangle({
        rect,
        coordinateSystem:
          citation.coordinate_system ||
          "pymupdf_unrotated",

        pageWidth: pageGeometry.width,
        pageHeight: pageGeometry.height,

        displayWidth: pageGeometry.displayWidth,
        displayHeight: pageGeometry.displayHeight,

        rotation: pageGeometry.rotation,

        renderWidth: citation.render_width,
        renderHeight: citation.render_height,
      });

      if (!position) return null;

      return (
        <div
          key={`citation-${index}`}
          className="pdf-highlight active"
          style={position}
        />
      );
    });
  }


  return (
    <div className="pdf-viewer-container">

      {/* PDF TOOLBAR */}

      <div className="pdf-viewer-toolbar">
        <div className="pdf-page-controls">
          <button
            type="button"
            onClick={() => changePage(pageNumber - 1)}
            disabled={!pdfUrl || pageNumber <= 1}
            title="Previous page"
          >
            <ChevronLeft size={17} />
          </button>

          <span className="pdf-page-indicator">
            Page {pageNumber} of {numPages || "—"}
          </span>

          <button
            type="button"
            onClick={() => changePage(pageNumber + 1)}
            disabled={
              !pdfUrl ||
              !numPages ||
              pageNumber >= numPages
            }
            title="Next page"
          >
            <ChevronRight size={17} />
          </button>
        </div>

        <div className="pdf-page-controls">
          <button
            type="button"
            onClick={() => changeZoom(-0.1)}
            disabled={zoom <= 0.6}
            title="Zoom out"
          >
            <Minus size={15} />
          </button>

          <span className="pdf-page-indicator">
            {Math.round(zoom * 100)}%
          </span>

          <button
            type="button"
            onClick={() => changeZoom(0.1)}
            disabled={zoom >= 1.8}
            title="Zoom in"
          >
            <Plus size={15} />
          </button>
        </div>
      </div>

      {/* PDF DOCUMENT */}

      <div
        className="pdf-document-area"
        ref={documentAreaRef}
      >
        {!documentId && (
          <div className="pdf-error">
            Document ID is missing.
          </div>
        )}

        {documentId && !pdfError && (
          <Document
            key={documentId}
            file={pdfUrl}
            onLoadSuccess={handleDocumentLoad}
            onLoadError={handlePdfError}
            loading={
              <div className="pdf-loading">
                Loading document...
              </div>
            }
            error={
              <div className="pdf-error">
                Unable to load this PDF.
              </div>
            }
          >
            <div
              className="pdf-page-wrapper"
              style={{
                position: "relative",
                display: "inline-block",
                lineHeight: 0,
                maxWidth: "100%",
              }}
            >
              <Page
                key={`${documentId}-${pageNumber}`}
                pageNumber={pageNumber}
                width={pageWidth * zoom}
                onLoadSuccess={handlePageLoad}
                onLoadError={handlePdfError}
                renderTextLayer={false}
                renderAnnotationLayer={false}
                loading={
                  <div className="pdf-loading">
                    Rendering page...
                  </div>
                }
                error={
                  <div className="pdf-error">
                    Unable to render this page.
                  </div>
                }
              />

              {/* HIGHLIGHT OVERLAY */}

              {pageGeometry && (
                <div
                  className="pdf-highlight-layer"
                  style={{
                    position: "absolute",
                    inset: 0,
                    width: "100%",
                    height: "100%",
                    overflow: "hidden",
                    pointerEvents: "none",
                  }}
                >
                  {renderBlockHighlights()}

                  {renderCitationHighlights()}
                </div>
              )}
            </div>
          </Document>
        )}

        {pdfError && (
          <div className="pdf-error">
            {pdfError}
          </div>
        )}
      </div>
    </div>
  );
}