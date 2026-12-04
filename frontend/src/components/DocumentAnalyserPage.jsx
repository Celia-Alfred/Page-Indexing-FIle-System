
import { useEffect, useMemo, useRef, useState } from "react";
import "./DocumentAnalyser.css";

import {
  getDocumentAnalyserData,
  getVisualRegionImageUrl,
} from "../services/api";

import {
  FileSearch,
  FileText,
  Table2,
  Image as ImageIcon,
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  Copy,
  Download,
  Sparkles,
  MapPin,
  MoreHorizontal,
  Code2,
  RefreshCw,
  Pencil,
  Eye,
  Check,
} from "lucide-react";

import PdfViewer from "./PdfViewer";



function firstValue(...values) {
  return values.find(
    (value) => value !== undefined && value !== null && value !== ""
  );
}

function toText(value) {
  if (typeof value === "string") return value;
  if (typeof value === "number") return String(value);

  if (Array.isArray(value)) {
    return value.map(toText).filter(Boolean).join("\n");
  }

  if (value && typeof value === "object") {
    return String(
      firstValue(
        value.markdown_content,
        value.markdown,
        value.content,
        value.text,
        value.value,
        ""
      )
    );
  }

  return "";
}

function getPageNumber(block, fallback = 1) {
  const value = Number(
    firstValue(
      block?.page_number,
      block?.source_page,
      block?.page,
      block?.page_num,
      fallback
    )
  );

  return Number.isFinite(value) && value > 0 ? value : fallback;
}

function getBlockColorType(block) {
  const type = String(
    block?.type ||
      block?.category ||
      block?.kind ||
      block?.region_type ||
      "text"
  ).toLowerCase();

  if (type.includes("table") || type.includes("tabular")) {
    return "table";
  }

  if (
    type.includes("figure") ||
    type.includes("diagram") ||
    type.includes("image") ||
    type.includes("chart") ||
    type.includes("visual") ||
    type.includes("graphic")
  ) {
    return "figure";
  }

  return "text";
}

function getDocumentId(doc) {
  if (!doc) return null;

  const id =
    doc.document_id ||
    doc.id ||
    doc._id?.$oid ||
    doc._id ||
    null;

  return id ? String(id) : null;
}

function getDocumentName(doc) {
  return (
    doc?.filename ||
    doc?.file_name ||
    doc?.name ||
    "Untitled document"
  );
}

function getBlockContent(block) {
  if (!block) return "";

  if (block.type === "table") {
    return toText(
      firstValue(
        block.markdown_content,
        block.table_markdown,
        block.markdown_table,
        block.markdown,
        block.content,
        ""
      )
    );
  }

  return toText(
    firstValue(
      block.content,
      block.markdown,
      block.ai_description,
      block.description,
      ""
    )
  );
}



function getPageGeometry(page) {
  return {
    page_width:
      Number(firstValue(page?.page_width, page?.width, page?.pdf_width)) ||
      null,

    page_height:
      Number(firstValue(page?.page_height, page?.height, page?.pdf_height)) ||
      null,

    render_width:
      Number(
        firstValue(
          page?.render_width,
          page?.image_width,
          page?.rendered_width
        )
      ) || null,

    render_height:
      Number(
        firstValue(
          page?.render_height,
          page?.image_height,
          page?.rendered_height
        )
      ) || null,

    page_rotation:
      Number(firstValue(page?.page_rotation, page?.rotation, 0)) || 0,
  };
}

function getBoundingBoxValues(rect) {
  if (Array.isArray(rect) && rect.length >= 4) {
    const values = rect.slice(0, 4).map(Number);
    return values.every(Number.isFinite) ? values : null;
  }

  if (rect && typeof rect === "object") {
    const values = [
      Number(firstValue(rect.x0, rect.x, rect.left)),
      Number(firstValue(rect.y0, rect.y, rect.top)),
      Number(firstValue(rect.x1, rect.right)),
      Number(firstValue(rect.y1, rect.bottom)),
    ];

    return values.every(Number.isFinite) ? values : null;
  }

  return null;
}

function normalizeCoordinateSystem(value) {
  const system = String(value || "").toLowerCase().trim();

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

  if (system.includes("rotated_page")) return "rotated_page";

  if (system.includes("display_coordinates")) {
    return "display_coordinates";
  }

  return system;
}

function getBoundingBoxCoordinateSystem(
  rect,
  page,
  explicitSystem = null,
  source = "",
  defaultSystem = "pymupdf_unrotated"
) {
  const explicit = normalizeCoordinateSystem(explicitSystem);

  if (explicit) return explicit;

  const sourceName = String(source || "").toLowerCase();

  if (
    sourceName.includes("layout_detection") ||
    sourceName.includes("render") ||
    sourceName.includes("image_pixels")
  ) {
    return "render_pixels";
  }

  const geometry = getPageGeometry(page);
  const values = getBoundingBoxValues(rect);

  if (
    !values ||
    !geometry.page_width ||
    !geometry.page_height ||
    !geometry.render_width ||
    !geometry.render_height
  ) {
    return defaultSystem;
  }

  const maxX = Math.max(values[0], values[2]);
  const maxY = Math.max(values[1], values[3]);

  const exceedsPdfDimensions =
    maxX > geometry.page_width * 1.05 ||
    maxY > geometry.page_height * 1.05;

  const fitsRenderDimensions =
    maxX <= geometry.render_width * 1.05 &&
    maxY <= geometry.render_height * 1.05;

  if (exceedsPdfDimensions && fitsRenderDimensions) {
    return "render_pixels";
  }

  return defaultSystem;
}

function createPageGeometryMap(visualPages) {
  const map = new Map();

  visualPages.forEach((page, index) => {
    const pageNumber = getPageNumber(page, index + 1);

    map.set(pageNumber, {
      ...getPageGeometry(page),
      page_number: pageNumber,
    });
  });

  return map;
}

function getGeometryForPage(pageGeometryMap, pageNumber) {
  return (
    pageGeometryMap.get(Number(pageNumber)) || {
      page_width: null,
      page_height: null,
      render_width: null,
      render_height: null,
      page_rotation: 0,
      page_number: Number(pageNumber) || 1,
    }
  );
}



function normalizeTextSourceBboxes(block, pageNumber, pageGeometryMap) {
  const rawBboxes = Array.isArray(block?.bboxes)
    ? [...block.bboxes]
    : [];

  const standaloneBbox = firstValue(
    block?.bbox,
    block?.bounding_box,
    block?.boundingBox,
    block?.rect,
    block?.coordinates,
    null
  );

  if (standaloneBbox && getBoundingBoxValues(standaloneBbox)) {
    const alreadyIncluded = rawBboxes.some((item) => {
      const existing = getBoundingBoxValues(
        firstValue(
          item?.bbox,
          item?.bounding_box,
          item?.boundingBox,
          item?.rect,
          item?.coordinates
        )
      );

      const incoming = getBoundingBoxValues(standaloneBbox);

      return (
        existing &&
        incoming &&
        existing.every(
          (value, index) =>
            Math.abs(value - incoming[index]) < 0.01
        )
      );
    });

    if (!alreadyIncluded) {
      rawBboxes.unshift({
        bbox: standaloneBbox,
        page_number: getPageNumber(block, pageNumber),
        coordinate_system: firstValue(
          block.coordinate_system,
          block.coordinateSystem,
          "pymupdf_unrotated"
        ),
        source_block_id: firstValue(
          block.source_block_id,
          block.block_id,
          block.index_id,
          null
        ),
      });
    }
  }

  return rawBboxes
    .map((item) => {
      if (!item || typeof item !== "object") return null;

      const itemPage = getPageNumber(item, pageNumber);
      const itemGeometry = getGeometryForPage(
        pageGeometryMap,
        itemPage
      );

      const rect = firstValue(
        item.bbox,
        item.bounding_box,
        item.boundingBox,
        item.rect,
        item.coordinates,
        null
      );

      if (!rect || !getBoundingBoxValues(rect)) return null;

      const coordinateSystem = getBoundingBoxCoordinateSystem(
        rect,
        itemGeometry,
        firstValue(
          item.coordinate_system,
          item.coordinateSystem,
          block.coordinate_system,
          block.coordinateSystem,
          null
        ),
        firstValue(item.source, block.source, ""),
        "pymupdf_unrotated"
      );

      return {
        ...item,
        bbox: rect,
        page_number: itemPage,
        coordinate_system: coordinateSystem,
        ...itemGeometry,

        source_block_id: firstValue(
          item.source_block_id,
          item.block_id,
          item.index_id,
          block.source_block_id,
          block.block_id,
          block.index_id,
          null
        ),
      };
    })
    .filter(Boolean);
}



function getRegionImageUrl(documentId, region, pageNumber) {
  const regionId = firstValue(
    region?.region_id,
    region?.id,
    region?.index_id
  );

  if (documentId && regionId) {
    try {
      return getVisualRegionImageUrl(
        documentId,
        getPageNumber(region, pageNumber),
        String(regionId)
      );
    } catch (error) {
      console.error(
        "Unable to build visual region image URL:",
        error
      );
    }
  }

  return toText(
    firstValue(
      region?.image_url,
      region?.imageUrl,
      region?.crop_url,
      region?.preview_url,
      ""
    )
  );
}



function renderInlineMarkdown(value, keyPrefix = "inline") {
  const text = String(value ?? "");
  const tokenPattern = /(\*\*[^*]+\*\*|`[^`]+`|\*[^*]+\*)/g;
  const pieces = text.split(tokenPattern);

  return pieces.map((piece, index) => {
    if (!piece) return null;

    if (piece.startsWith("**") && piece.endsWith("**")) {
      return (
        <strong key={`${keyPrefix}-${index}`}>
          {piece.slice(2, -2)}
        </strong>
      );
    }

    if (piece.startsWith("`") && piece.endsWith("`")) {
      return (
        <code key={`${keyPrefix}-${index}`}>
          {piece.slice(1, -1)}
        </code>
      );
    }

    if (piece.startsWith("*") && piece.endsWith("*")) {
      return (
        <em key={`${keyPrefix}-${index}`}>
          {piece.slice(1, -1)}
        </em>
      );
    }

    return <span key={`${keyPrefix}-${index}`}>{piece}</span>;
  });
}

function parseMarkdownTableRow(row) {
  return row
    .trim()
    .replace(/^\|/, "")
    .replace(/\|$/, "")
    .split("|")
    .map((cell) => cell.trim());
}

function isMarkdownTableSeparator(line) {
  const trimmed = line.trim();

  return (
    /^\|?[\s:|-]+\|?$/.test(trimmed) &&
    trimmed.includes("-")
  );
}

function MarkdownDocument({ content = "" }) {
  const lines = String(content || "")
    .replace(/\r\n/g, "\n")
    .split("\n");

  const nodes = [];
  let index = 0;

  while (index < lines.length) {
    const line = lines[index];
    const trimmed = line.trim();

    if (!trimmed) {
      index++;
      continue;
    }


    if (
      trimmed.includes("|") &&
      index + 1 < lines.length &&
      isMarkdownTableSeparator(lines[index + 1])
    ) {
      const tableLines = [line];
      index += 2;

      while (
        index < lines.length &&
        lines[index].trim().includes("|") &&
        lines[index].trim()
      ) {
        tableLines.push(lines[index]);
        index++;
      }

      const headers = parseMarkdownTableRow(tableLines[0]);
      const rows = tableLines.slice(1).map(parseMarkdownTableRow);

      nodes.push(
        <div
          className="analyser-markdown-table-wrap"
          key={`table-${index}`}
        >
          <table className="analyser-markdown-table">
            <thead>
              <tr>
                {headers.map((cell, cellIndex) => (
                  <th key={cellIndex}>
                    {renderInlineMarkdown(
                      cell,
                      `th-${index}-${cellIndex}`
                    )}
                  </th>
                ))}
              </tr>
            </thead>

            <tbody>
              {rows.map((row, rowIndex) => (
                <tr key={rowIndex}>
                  {headers.map((_, cellIndex) => (
                    <td key={cellIndex}>
                      {renderInlineMarkdown(
                        row[cellIndex] || "",
                        `td-${index}-${rowIndex}-${cellIndex}`
                      )}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      );

      continue;
    }

    const heading = trimmed.match(/^(#{1,6})\s+(.+)$/);

    if (heading) {
      const level = heading[1].length;
      const children = renderInlineMarkdown(
        heading[2],
        `heading-${index}`
      );

      const key = `heading-${index}`;

      if (level === 1) nodes.push(<h1 key={key}>{children}</h1>);
      else if (level === 2) nodes.push(<h2 key={key}>{children}</h2>);
      else if (level === 3) nodes.push(<h3 key={key}>{children}</h3>);
      else nodes.push(<h4 key={key}>{children}</h4>);

      index++;
      continue;
    }

    if (/^[-*]\s+/.test(trimmed)) {
      const items = [];

      while (
        index < lines.length &&
        /^\s*[-*]\s+/.test(lines[index])
      ) {
        items.push(lines[index].replace(/^\s*[-*]\s+/, ""));
        index++;
      }

      nodes.push(
        <ul key={`ul-${index}`}>
          {items.map((item, itemIndex) => (
            <li key={itemIndex}>
              {renderInlineMarkdown(item, `ul-${index}-${itemIndex}`)}
            </li>
          ))}
        </ul>
      );

      continue;
    }


    if (/^\d+[.)]\s+/.test(trimmed)) {
      const items = [];

      while (
        index < lines.length &&
        /^\s*\d+[.)]\s+/.test(lines[index])
      ) {
        items.push(
          lines[index].replace(/^\s*\d+[.)]\s+/, "")
        );
        index++;
      }

      nodes.push(
        <ol key={`ol-${index}`}>
          {items.map((item, itemIndex) => (
            <li key={itemIndex}>
              {renderInlineMarkdown(item, `ol-${index}-${itemIndex}`)}
            </li>
          ))}
        </ol>
      );

      continue;
    }


    if (trimmed.startsWith(">")) {
      const quoteLines = [];

      while (
        index < lines.length &&
        /^\s*>/.test(lines[index])
      ) {
        quoteLines.push(lines[index].replace(/^\s*>\s?/, ""));
        index++;
      }

      nodes.push(
        <blockquote key={`quote-${index}`}>
          {quoteLines.map((quoteLine, quoteIndex) => (
            <p key={quoteIndex}>
              {renderInlineMarkdown(
                quoteLine,
                `quote-${index}-${quoteIndex}`
              )}
            </p>
          ))}
        </blockquote>
      );

      continue;
    }


    const paragraph = [trimmed];
    index++;

    while (
      index < lines.length &&
      lines[index].trim() &&
      !/^(#{1,6})\s+/.test(lines[index].trim()) &&
      !/^[-*]\s+/.test(lines[index].trim()) &&
      !/^\d+[.)]\s+/.test(lines[index].trim()) &&
      !lines[index].trim().startsWith("|") &&
      !lines[index].trim().startsWith(">")
    ) {
      paragraph.push(lines[index].trim());
      index++;
    }

    nodes.push(
      <p key={`p-${index}`}>
        {paragraph.map((part, partIndex) => (
          <span key={partIndex}>
            {partIndex > 0 ? " " : ""}
            {renderInlineMarkdown(part, `p-${index}-${partIndex}`)}
          </span>
        ))}
      </p>
    );
  }

  return (
    <div className="analyser-markdown-document">
      {nodes}
    </div>
  );
}



export default function DocumentAnalyserPage({
  documents = [],
  selectedDocument = null,
  setSelectedDocument = () => {},
}) {
  const [selectedBlock, setSelectedBlock] = useState(null);
  const [currentPage, setCurrentPage] = useState(1);


  const contentCardRefs = useRef(new Map());

  const [activeView, setActiveView] = useState("sections");
  const [draftMarkdown, setDraftMarkdown] = useState("");
  const [isEditing, setIsEditing] = useState(false);

  const [isRefreshing, setIsRefreshing] = useState(false);
  const [showMoreActions, setShowMoreActions] = useState(false);
  const [copyState, setCopyState] = useState("");

  const [analysisData, setAnalysisData] = useState(null);
  const [analysisLoading, setAnalysisLoading] = useState(false);
  const [analysisError, setAnalysisError] = useState("");

  const [sectionTarget, setSectionTarget] = useState("");

  const safeDocuments = Array.isArray(documents) ? documents : [];

  

  const selectedDoc = useMemo(() => {
    return (
      safeDocuments.find(
        (doc) =>
          getDocumentId(doc) === String(selectedDocument || "")
      ) || null
    );
  }, [safeDocuments, selectedDocument]);

  const selectedDocumentId = getDocumentId(selectedDoc);


  useEffect(() => {
    if (!selectedDocumentId) {
      setAnalysisData(null);
      setAnalysisError("");
      setAnalysisLoading(false);
      setSelectedBlock(null);
      setCurrentPage(1);
      setSectionTarget("");
      return undefined;
    }

    let cancelled = false;

    async function loadAnalysis() {
      setAnalysisLoading(true);
      setAnalysisError("");
      setAnalysisData(null);
      setSelectedBlock(null);
      setCurrentPage(1);
      setSectionTarget("");

      try {
        const result = await getDocumentAnalyserData(
          selectedDocumentId
        );

        if (!cancelled) {
          setAnalysisData(result || {});
        }
      } catch (error) {
        if (!cancelled) {
          setAnalysisError(
            error?.message ||
              "Unable to load extracted document content."
          );
        }
      } finally {
        if (!cancelled) {
          setAnalysisLoading(false);
        }
      }
    }

    loadAnalysis();

    return () => {
      cancelled = true;
    };
  }, [selectedDocumentId]);

 

  const contentBlocks = useMemo(() => {
    if (!analysisData) return [];

    const formatted = analysisData.formattedDocument || {};
    const visual = analysisData.visualExtractions || {};

    const formattedContent = Array.isArray(
      formatted.formatted_content
    )
      ? formatted.formatted_content
      : [];

    const visualPages = Array.isArray(visual.pages)
      ? visual.pages
      : Array.isArray(visual.visual_pages)
        ? visual.visual_pages
        : [];

    const pageGeometryMap = createPageGeometryMap(visualPages);
    const normalizedBlocks = [];


    formattedContent.forEach((block, index) => {
      if (typeof block !== "object" || block === null) {
        const text = toText(block);

        if (!text.trim()) return;

        normalizedBlocks.push({
          block_id: `formatted-text-${index}`,
          type: "text",
          page_number: 1,
          title: `Text Block ${index + 1}`,
          content: text,
          markdown: text,
          markdown_content: text,
          bbox: null,
          bboxes: [],
          source_block_ids: [],
          coordinate_status: "unmatched",
          _origin: "formatted",
        });

        return;
      }

      const rawType = String(
        firstValue(
          block.block_type,
          block.type,
          block.content_type,
          block.index_type,
          "text"
        )
      ).toLowerCase();

      const markdown = toText(
        firstValue(
          block.markdown_content,
          block.markdown,
          block.formatted_text,
          block.content,
          block.text,
          block.extracted_text,
          ""
        )
      );

      const content = toText(
        firstValue(
          block.content,
          block.text,
          block.extracted_text,
          block.markdown_content,
          block.markdown,
          ""
        )
      );

      const type = getBlockColorType({ type: rawType });

      const bbox = firstValue(
        block.bbox,
        block.bounding_box,
        block.boundingBox,
        block.rect,
        block.coordinates,
        null
      );

      const rawBboxes = Array.isArray(block.bboxes)
        ? block.bboxes
        : [];

      const firstSourcePage = rawBboxes.length
        ? getPageNumber(rawBboxes[0], 1)
        : 1;

      const pageNumber = getPageNumber(block, firstSourcePage);

      const geometry = getGeometryForPage(
        pageGeometryMap,
        pageNumber
      );

      const bboxes = normalizeTextSourceBboxes(
        block,
        pageNumber,
        pageGeometryMap
      );

      const sourceBlockIds = Array.isArray(block.source_block_ids)
        ? block.source_block_ids
        : [];

      const coordinateStatus =
        block.coordinate_status || "unmatched";

      const coordinateSystem =
        normalizeCoordinateSystem(
          firstValue(
            block.coordinate_system,
            block.coordinateSystem,
            bboxes[0]?.coordinate_system
          )
        ) ||
        getBoundingBoxCoordinateSystem(
          bbox || bboxes[0]?.bbox,
          geometry,
          null,
          block.source,
          "pymupdf_unrotated"
        );

      normalizedBlocks.push({
        ...block,

        block_id: String(
          firstValue(
            block.index_id,
            block.block_id,
            block.id,
            `formatted-text-${pageNumber}-${index}`
          )
        ),

        index_id: block.index_id,
        type,
        page_number: pageNumber,

        title: toText(
          firstValue(
            block.title,
            block.heading,
            block.section_title,
            block.label,
            block.block_type,
            `Text Block ${index + 1}`
          )
        ),

        content,
        markdown,
        markdown_content: markdown,

        bbox: bbox || bboxes[0]?.bbox || null,
        bboxes,
        source_block_ids: sourceBlockIds,
        coordinate_status: coordinateStatus,
        coordinate_system: coordinateSystem,

        ...geometry,

        has_pdf_location: bboxes.length > 0,
        _origin: "formatted",
      });
    });


    if (
      normalizedBlocks.length === 0 &&
      toText(formatted.markdown_content).trim()
    ) {
      const documentMarkdown = toText(
        formatted.markdown_content
      );

      normalizedBlocks.push({
        block_id: "formatted-document-markdown",
        type: "text",
        page_number: 1,
        title:
          formatted.document_title ||
          formatted.filename ||
          "Document Text",
        content: documentMarkdown,
        markdown: documentMarkdown,
        markdown_content: documentMarkdown,
        bbox: null,
        bboxes: [],
        source_block_ids: [],
        coordinate_status: "unmatched",
        has_pdf_location: false,
        _origin: "formatted-document",
      });
    }


    const logicalTables = Array.isArray(visual.logical_tables)
      ? visual.logical_tables
      : [];

    const logicalTableRegionKeys = new Set();

    logicalTables.forEach((table, index) => {
      if (typeof table !== "object" || table === null) return;

      const segments = Array.isArray(table.segments)
        ? table.segments
        : [];

      const firstSegment = segments[0] || {};

      const pageNumbers = Array.isArray(table.page_numbers)
        ? table.page_numbers
        : [];

      const fallbackTablePage = Number(
        firstValue(table.start_page, pageNumbers[0], 1)
      );

      const pageNumber = getPageNumber(
        table,
        getPageNumber(firstSegment, fallbackTablePage)
      );

      const pageRectangles = segments
        .map((segment, segmentIndex) => {
          if (!segment || typeof segment !== "object") return null;

          const segmentPage = getPageNumber(
            segment,
            Number(
              firstValue(pageNumbers[segmentIndex], pageNumber)
            )
          );

          const rect = firstValue(
            segment.bbox,
            segment.bounding_box,
            segment.boundingBox,
            segment.rect,
            segment.coordinates,
            null
          );

          if (!rect || !getBoundingBoxValues(rect)) return null;

          const geometry = getGeometryForPage(
            pageGeometryMap,
            segmentPage
          );

          const explicitCoordinateSystem = firstValue(
            segment.coordinate_system,
            segment.coordinateSystem,
            table.coordinate_system,
            table.coordinateSystem,
            null
          );

          const coordinateSystem = getBoundingBoxCoordinateSystem(
            rect,
            geometry,
            explicitCoordinateSystem,
            firstValue(segment.source, table.source, ""),
            "render_pixels"
          );

          return {
            rect,
            bbox: rect,
            page_number: segmentPage,
            coordinate_system: coordinateSystem,
            render_width: geometry.render_width,
            render_height: geometry.render_height,
            page_width: geometry.page_width,
            page_height: geometry.page_height,
            page_rotation: geometry.page_rotation,
            region_id: segment.region_id || null,
            segment_index: segmentIndex,
          };
        })
        .filter(Boolean);

      segments.forEach((segment, segmentIndex) => {
        if (!segment?.region_id) return;

        const segmentPage = getPageNumber(
          segment,
          Number(
            firstValue(pageNumbers[segmentIndex], pageNumber)
          )
        );

        logicalTableRegionKeys.add(
          `${segmentPage}:${segment.region_id}`
        );
      });

      const regionId = firstValue(
        firstSegment.region_id,
        table.region_id,
        table.table_id,
        null
      );

      const markdown = toText(
        firstValue(
          table.markdown_content,
          table.table_markdown,
          table.markdown,
          table.extracted_markdown,
          ""
        )
      );

      const title = toText(
        firstValue(
          table.table_title,
          table.title,
          table.caption,
          table.name,
          `Table ${index + 1}`
        )
      );

      const firstRectangle = pageRectangles[0] || null;

      normalizedBlocks.push({
        ...table,

        block_id: String(
          firstValue(
            table.index_id,
            table.table_id,
            `logical-table-${index}`
          )
        ),

        index_id: table.index_id,
        type: "table",
        page_number: pageNumber,
        source_page: pageNumber,
        region_id: regionId,
        title,

        content: markdown,
        markdown,
        markdown_content: markdown,

        bbox: firstValue(
          firstSegment.bbox,
          firstSegment.bounding_box,
          table.bbox,
          table.bounding_box,
          null
        ),

        page_rectangles: pageRectangles,

        coordinate_system:
          firstRectangle?.coordinate_system || "render_pixels",

        render_width: firstRectangle?.render_width || null,
        render_height: firstRectangle?.render_height || null,
        page_width: firstRectangle?.page_width || null,
        page_height: firstRectangle?.page_height || null,
        page_rotation: firstRectangle?.page_rotation || 0,

        page_numbers: pageRectangles.length
          ? [
              ...new Set(
                pageRectangles.map((item) => item.page_number)
              ),
            ]
          : pageNumbers.length
            ? pageNumbers
            : [pageNumber],

        segments,
        has_pdf_location: pageRectangles.length > 0,
        _origin: "logical-table",
      });
    });


    visualPages.forEach((page, pageIndex) => {
      if (typeof page !== "object" || page === null) return;

      const pageNumber = getPageNumber(page, pageIndex + 1);

      const regions = Array.isArray(page.regions)
        ? page.regions
        : [];

      regions.forEach((region, regionIndex) => {
        if (typeof region !== "object" || region === null) return;

        const regionType = String(
          firstValue(
            region.region_type,
            region.index_type,
            region.type,
            "visual_region"
          )
        ).toLowerCase();

        const indexType = String(
          region.index_type || ""
        ).toLowerCase();

        const isTable =
          regionType.includes("table") ||
          indexType.includes("table");

        const textPattern =
          /text|paragraph|heading|title|caption|header|footer|list|bullet|formula|equation|textline|text_line/;

        const isTextRegion =
          textPattern.test(regionType) ||
          textPattern.test(indexType);

        const regionId = firstValue(
          region.region_id,
          region.id,
          null
        );

        if (
          isTable &&
          regionId &&
          logicalTableRegionKeys.has(
            `${getPageNumber(region, pageNumber)}:${regionId}`
          )
        ) {
          return;
        }

        const type = isTable
          ? "table"
          : isTextRegion
            ? "text"
            : "figure";

        const markdown = toText(
          firstValue(
            region.markdown_content,
            region.markdown,
            region.extracted_markdown,
            region.content,
            region.text,
            ""
          )
        );

        const description = toText(
          firstValue(
            region.ai_description,
            region.description,
            region.explanation,
            region.caption,
            ""
          )
        );

        const bbox = firstValue(
          region.bbox,
          region.bounding_box,
          region.boundingBox,
          region.rect,
          region.coordinates,
          null
        );

        const regionPageNumber = getPageNumber(
          region,
          pageNumber
        );

        const geometry = getGeometryForPage(
          pageGeometryMap,
          regionPageNumber
        );

        const coordinateSystem = getBoundingBoxCoordinateSystem(
          bbox,
          geometry,
          firstValue(
            region.coordinate_system,
            region.coordinateSystem,
            null
          ),
          region.source,
          "render_pixels"
        );

        const imageUrl =
          type === "figure"
            ? getRegionImageUrl(
                selectedDocumentId,
                region,
                pageNumber
              )
            : "";

        normalizedBlocks.push({
          ...region,

          block_id: String(
            firstValue(
              region.index_id,
              region.region_id,
              region.id,
              `visual-region-${pageNumber}-${regionIndex}`
            )
          ),

          index_id: region.index_id,
          type,
          page_number: regionPageNumber,
          region_id: regionId,

          title: toText(
            firstValue(
              region.title,
              region.label,
              region.name,
              region.caption,
              isTable
                ? `Table on page ${pageNumber}`
                : isTextRegion
                  ? `Text region on page ${pageNumber}`
                  : `Diagram on page ${pageNumber}`
            )
          ),

          content: toText(
            firstValue(
              region.content,
              region.text,
              description,
              markdown,
              ""
            )
          ),

          markdown,
          markdown_content: markdown,
          bbox,
          coordinate_system: coordinateSystem,

          render_width: geometry.render_width,
          render_height: geometry.render_height,
          page_width: geometry.page_width,
          page_height: geometry.page_height,
          page_rotation: geometry.page_rotation,

          image_url: imageUrl,
          ai_description: description,

          has_pdf_location:
            Boolean(bbox && getBoundingBoxValues(bbox)),

          _origin: "visual-region",
        });
      });
    });

    // DEDUPLICATE

    const seen = new Set();

    const uniqueBlocks = normalizedBlocks.filter((block) => {
      const key = [
        block.type,
        block.page_number,
        block.region_id ||
          block.index_id ||
          block.block_id,
      ].join(":");

      if (seen.has(key)) return false;

      seen.add(key);
      return true;
    });

    return uniqueBlocks.sort(
      (a, b) =>
        Number(a.page_number || 1) -
        Number(b.page_number || 1)
    );
  }, [analysisData, selectedDocumentId]);

 


  const documentMarkdown = useMemo(() => {
    if (!analysisData) return "";

    const formatted = analysisData.formattedDocument || {};
    const visual = analysisData.visualExtractions || {};

    const storedDocumentMarkdown = toText(
      firstValue(
        formatted.document_markdown,
        formatted.markdown_content,
        formatted.formatted_markdown,
        formatted.markdown,
        ""
      )
    ).trim();

    const summary = toText(
      firstValue(
        formatted.ai_summary,
        formatted.document_summary,
        formatted.summary,
        visual.ai_summary,
        visual.document_summary,
        ""
      )
    ).trim();

    const textBlocks = contentBlocks.filter(
      (block) =>
        block.type === "text" &&
        getBlockContent(block).trim()
    );

    const tableBlocks = contentBlocks.filter(
      (block) =>
        block.type === "table" &&
        getBlockContent(block).trim()
    );

    const diagramBlocks = contentBlocks.filter(
      (block) => block.type === "figure"
    );

    const sections = [];


    if (storedDocumentMarkdown) {
      sections.push(storedDocumentMarkdown);
    } else {

      if (summary) {
        sections.push(
          `# Document Overview\n\n${summary}`
        );
      }


      textBlocks.forEach((block, index) => {
        const body = getBlockContent(block);

        if (!body.trim()) return;

        const title = toText(
          firstValue(
            block.title,
            `Section ${index + 1}`
          )
        );

        sections.push(
          `## ${title}\n\n${body}`
        );
      });
    }


    const existingMarkdown = sections.join("\n\n");

    tableBlocks.forEach((block, index) => {
      const body = getBlockContent(block);

      if (!body.trim()) return;

      if (existingMarkdown.includes(body)) return;

      const title = toText(
        firstValue(
          block.title,
          `Table ${index + 1}`
        )
      );

      sections.push(
        `## ${title}\n\n${body}`
      );
    });


    diagramBlocks.forEach((block, index) => {
      const description = toText(
        firstValue(
          block.ai_description,
          block.description,
          block.content,
          block.markdown,
          ""
        )
      );

      if (!description.trim() && !block.image_url) return;

      const title = toText(
        firstValue(
          block.title,
          `Diagram ${index + 1}`
        )
      );

      const page = getPageNumber(block);

      sections.push(
        `## ${title}\n\n**Source page:** ${page}\n\n${
          description ||
          "Diagram image available in the extracted region."
        }`
      );
    });

    return sections.join("\n\n").trim();

  }, [analysisData, contentBlocks]);


  useEffect(() => {
    setDraftMarkdown(documentMarkdown);
    setIsEditing(false);
  }, [documentMarkdown, selectedDocumentId]);


  const textBlocks = useMemo(
    () => contentBlocks.filter((block) => block.type === "text"),
    [contentBlocks]
  );

  const tableBlocks = useMemo(
    () => contentBlocks.filter((block) => block.type === "table"),
    [contentBlocks]
  );

  const diagramBlocks = useMemo(
    () => contentBlocks.filter((block) => block.type === "figure"),
    [contentBlocks]
  );


  const handleSectionNavigation = (event) => {
    const target = event.target.value;

    setSectionTarget(target);

    if (!target) return;

    const section = document.getElementById(
      `analyser-section-${target}`
    );

    if (section) {
      section.scrollIntoView({
        behavior: "smooth",
        block: "start",
      });
    }
  };


  const handleSelectBlock = (block) => {
    if (!block) return;

    setSelectedBlock(block);
    setActiveView("sections");

    const targetPage = getPageNumber(block, currentPage);
    setCurrentPage(targetPage);
  };

  useEffect(() => {
    if (!selectedBlock || activeView !== "sections") return;

    const blockKey = `${selectedBlock.type}:${selectedBlock.block_id}`;
    const selectedCard = contentCardRefs.current.get(blockKey);

    if (selectedCard) {
      selectedCard.scrollIntoView({
        behavior: "smooth",
        block: "center",
      });
    }
  }, [selectedBlock, activeView]);



  const handleRefreshResults = async () => {
    if (!selectedDocumentId || isRefreshing) return;

    setIsRefreshing(true);
    setAnalysisError("");

    try {
      const result = await getDocumentAnalyserData(
        selectedDocumentId
      );

      setAnalysisData(result || {});
      setSelectedBlock(null);
    } catch (error) {
      setAnalysisError(
        error?.message ||
          "Unable to refresh extracted document content."
      );
    } finally {
      setIsRefreshing(false);
    }
  };

 

  const handleCopy = async (value, stateName = "content") => {
    if (!value) return;

    try {
      await navigator.clipboard.writeText(value);

      setCopyState(stateName);

      window.setTimeout(() => {
        setCopyState("");
      }, 1600);
    } catch (error) {
      console.error("Unable to copy content:", error);
    }
  };


  const handleDownloadMarkdown = () => {
    const content = draftMarkdown || documentMarkdown;

    if (!content) return;

    const blob = new Blob([content], {
      type: "text/markdown;charset=utf-8",
    });

    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");

    const safeTitle = getDocumentName(selectedDoc)
      .replace(/\.pdf$/i, "")
      .replace(/[<>:"/\\|?*]+/g, "-")
      .trim();

    link.href = url;
    link.download = `${safeTitle || "document"}-extracted.md`;

    document.body.appendChild(link);
    link.click();
    link.remove();

    URL.revokeObjectURL(url);
  };


  const handleCopyApiCode = () => {
    if (!selectedDocumentId) return;

    const apiBase = (
      import.meta.env.VITE_API_BASE_URL ||
      "http://127.0.0.1:8000"
    ).replace(/\/+$/, "");

    const encodedId = encodeURIComponent(selectedDocumentId);

    const snippet = `const documentId = "${selectedDocumentId}";

const [formattedDocument, visualExtractions] = await Promise.all([
  fetch("${apiBase}/documents/${encodedId}/formatted").then((r) => r.json()),
  fetch("${apiBase}/documents/${encodedId}/visual-extractions").then((r) => r.json()),
]);`;

    handleCopy(snippet, "api");
    setShowMoreActions(false);
  };

 

  const handleImageError = (event) => {
    event.currentTarget.style.display = "none";
  };

 

  const renderContentCard = (block, index, type) => {
    const isSelected =
      selectedBlock?.block_id === block.block_id &&
      selectedBlock?.type === block.type;

    const content = getBlockContent(block);

    const Icon =
      type === "table"
        ? Table2
        : type === "figure"
          ? ImageIcon
          : FileText;

    const label =
      type === "table"
        ? "Table"
        : type === "figure"
          ? "Diagram"
          : "Text";

    return (
      <button
        type="button"
        key={`${block.type}-${block.block_id}-${index}`}
        ref={(element) => {
          const blockKey = `${block.type}:${block.block_id}`;

          if (element) {
            contentCardRefs.current.set(blockKey, element);
          } else {
            contentCardRefs.current.delete(blockKey);
          }
        }}
        aria-pressed={isSelected}
        className={`analyser-continuous-item analyser-item-${type} ${
          isSelected ? "selected" : ""
        }`}
        onClick={() => handleSelectBlock(block)}
      >
        <div className="analyser-continuous-item-header">
          <div className={`analyser-section-heading-icon ${type}`}>
            <Icon size={17} />
          </div>

          <div className="analyser-continuous-item-info">
            <strong>
              {block.title || `${label} ${index + 1}`}
            </strong>

            <span>
              {label} · Page {getPageNumber(block)}
            </span>
          </div>

          <span className="analyser-continuous-location">
            {isSelected ? "Selected in PDF" : "Locate in PDF"}
            <MapPin size={14} />
          </span>
        </div>

        {/* TEXT: RENDERED MARKDOWN */}

        {type === "text" && (
          <div className="analyser-continuous-text">
            {content ? (
              <MarkdownDocument content={content} />
            ) : (
              <p>No extracted text available.</p>
            )}
          </div>
        )}

        {/* TABLE: RENDERED TABLE IN EDIT SECTIONS */}

        {type === "table" && (
          <div className="analyser-continuous-table">
            {content ? (
              <MarkdownDocument content={content} />
            ) : (
              <p>No table content available.</p>
            )}
          </div>
        )}

        {/* DIAGRAM: KEEP IMAGE LAYOUT, FORMAT DESCRIPTION ONLY */}

        {type === "figure" && (
          <div className="analyser-continuous-figure">
            {block.image_url ? (
              <img
                src={block.image_url}
                alt={block.title || "Extracted diagram"}
                loading="lazy"
                onError={handleImageError}
              />
            ) : (
              <div className="analyser-image-placeholder">
                <ImageIcon size={28} />
                <span>Image preview unavailable</span>
              </div>
            )}

            {block.ai_description && (
              <div className="analyser-diagram-description">
                <pre>{block.ai_description}</pre>
              </div>
            )}
          </div>
        )}
      </button>
    );
  };


  const renderSectionsView = () => {
    const renderGroup = (
      type,
      title,
      description,
      blocks,
      Icon
    ) => {
      return (
        <section
          id={`analyser-section-${type}`}
          className="analyser-continuous-section"
        >
          <div className="analyser-section-heading">
            <div className={`analyser-section-heading-icon ${type}`}>
              <Icon size={18} />
            </div>

            <div>
              <h3>{title}</h3>
              <p>{description}</p>
            </div>

            <span className="analyser-section-count">
              {blocks.length}
            </span>
          </div>

          {blocks.length > 0 ? (
            <div className="analyser-continuous-list">
              {blocks.map((block, index) =>
                renderContentCard(
                  block,
                  index,
                  type === "diagrams"
                    ? "figure"
                    : type === "tables"
                      ? "table"
                      : "text"
                )
              )}
            </div>
          ) : (
            <p className="analyser-continuous-empty">
              No {title.toLowerCase()} extracted from this document.
            </p>
          )}
        </section>
      );
    };

    return (
      <div className="analyser-sections-view analyser-continuous-view">
        {/* NO DROPDOWN HERE.
            THE SINGLE DROPDOWN IS IN THE EDITOR HEADER. */}

        {renderGroup(
          "text",
          "Text",
          "Extracted text and document sections",
          textBlocks,
          FileText
        )}

        {renderGroup(
          "tables",
          "Tables",
          "Extracted tables",
          tableBlocks,
          Table2
        )}

        {renderGroup(
          "diagrams",
          "Diagrams",
          "Extracted diagrams, figures and images",
          diagramBlocks,
          ImageIcon
        )}
      </div>
    );
  };


  if (safeDocuments.length === 0) {
    return (
      <div className="document-analyser-empty">
        <div className="analyser-empty-icon">
          <FileSearch size={36} />
        </div>

        <h2>No documents available</h2>

        <p>
          Upload a PDF from My Documents to begin analysing
          its text, tables and diagrams.
        </p>
      </div>
    );
  }


  return (
    <div className="document-analyser analyser-parse-layout">
      {/* TOP TOOLBAR */}

      <header className="analyser-toolbar">
        <div className="analyser-toolbar-left">
          <button
            type="button"
            className="analyser-back-button"
            onClick={() => {
              setSelectedBlock(null);
              setActiveView("sections");
            }}
            title="Back to document view"
          >
            <ChevronLeft size={19} />
            <span>Parse</span>
          </button>

          <div className="analyser-document-select">
            <FileText size={16} />

            <select
              value={selectedDocumentId || ""}
              onChange={(event) => {
                setSelectedDocument(event.target.value || null);
                setSelectedBlock(null);
                setCurrentPage(1);
                setActiveView("sections");
                setSectionTarget("");
              }}
              aria-label="Select document"
            >
              <option value="">Select a document</option>

              {safeDocuments.map((doc, index) => {
                const id = getDocumentId(doc);

                return (
                  <option key={id || index} value={id || ""}>
                    {getDocumentName(doc)}
                  </option>
                );
              })}
            </select>

            <ChevronDown size={15} />
          </div>
        </div>

        <div className="analyser-toolbar-actions">
          <button
            type="button"
            className="analyser-outline-action"
            onClick={handleCopyApiCode}
            disabled={!selectedDocumentId}
          >
            {copyState === "api" ? (
              <Check size={15} />
            ) : (
              <Code2 size={15} />
            )}

            <span>
              {copyState === "api" ? "Copied" : "View API code"}
            </span>
          </button>

          <button
            type="button"
            className="analyser-download-action"
            onClick={handleDownloadMarkdown}
            disabled={!draftMarkdown && !documentMarkdown}
          >
            <Download size={16} />
            <span>Download</span>
          </button>

          <div className="analyser-more-wrapper">
            <button
              type="button"
              className="analyser-more-action"
              onClick={() =>
                setShowMoreActions((value) => !value)
              }
              aria-label="More actions"
              aria-expanded={showMoreActions}
            >
              <MoreHorizontal size={19} />
            </button>

            {showMoreActions && (
              <div className="analyser-more-menu">
                <button
                  type="button"
                  onClick={() =>
                    handleCopy(draftMarkdown || documentMarkdown)
                  }
                >
                  <Copy size={15} />
                  Copy document Markdown
                </button>

                <button
                  type="button"
                  onClick={handleRefreshResults}
                  disabled={isRefreshing}
                >
                  <RefreshCw size={15} />
                  Refresh stored results
                </button>
              </div>
            )}
          </div>
        </div>
      </header>

      {/* MAIN WORKSPACE */}

      <main className="analyser-workspace">
        {/* LEFT: ORIGINAL PDF */}

        <section className="analyser-pdf-panel">
          <div className="analyser-pdf-heading">
            <div className="analyser-pdf-heading-title">
              <h2>Original document</h2>

              <p
                title={
                  selectedDoc ? getDocumentName(selectedDoc) : ""
                }
              >
                {selectedDoc
                  ? getDocumentName(selectedDoc)
                  : "Select a PDF"}
              </p>
            </div>

            <div className="analyser-page-controls">
              <button
                type="button"
                title="Previous page"
                onClick={() =>
                  setCurrentPage((page) => Math.max(1, page - 1))
                }
                disabled={currentPage <= 1}
              >
                <ChevronLeft size={16} />
              </button>

              <span>Page {currentPage}</span>

              <button
                type="button"
                title="Next page"
                onClick={() => setCurrentPage((page) => page + 1)}
              >
                <ChevronRight size={16} />
              </button>
            </div>
          </div>

          <div className="analyser-pdf-content">
            {selectedDocumentId ? (
              <PdfViewer
                documentId={selectedDocumentId}
                initialPage={currentPage}
                selectedBlock={selectedBlock}
                contentBlocks={contentBlocks}
                onBlockSelect={handleSelectBlock}
              />
            ) : (
              <div className="analyser-pdf-placeholder">
                <FileText size={42} />
                <p>Select a document to preview</p>
              </div>
            )}
          </div>

          <div className="analyser-pdf-legend">
            <span>
              <i className="legend-table" />
              Tables
            </span>

            <span>
              <i className="legend-text" />
              Text
            </span>

            <span>
              <i className="legend-diagram" />
              Diagrams
            </span>
          </div>
        </section>

        {/* RIGHT: CONTENT PANEL */}

        <section className="analyser-content-panel">
          {/* EDITOR HEADER */}

          <div className="analyser-editor-header">
            <div
              className="analyser-editor-tabs"
              role="tablist"
              aria-label="Document content views"
            >
              <button
                type="button"
                role="tab"
                aria-selected={activeView === "sections"}
                className={
                  activeView === "sections" ? "active" : ""
                }
                onClick={() => {
                  setActiveView("sections");
                  setIsEditing(false);
                }}
              >
                Edit sections
              </button>

              <button
                type="button"
                role="tab"
                aria-selected={activeView === "markdown"}
                className={
                  activeView === "markdown" ? "active" : ""
                }
                onClick={() => {
                  setActiveView("markdown");
                  setSelectedBlock(null);
                }}
              >
                Markdown
              </button>

              <button
                type="button"
                role="tab"
                aria-selected={activeView === "preview"}
                className={
                  activeView === "preview" ? "active" : ""
                }
                onClick={() => {
                  setActiveView("preview");
                  setSelectedBlock(null);
                  setIsEditing(false);
                }}
              >
                Preview
              </button>
            </div>

            <span
              className={`analyser-save-status ${
                isEditing ? "editing" : ""
              }`}
            >
              <span />
              {isEditing ? "Editing" : "Ready"}
            </span>
          </div>

          {/* EDITOR TOOLBAR: DOCUMENT NAME FIRST */}

          <div className="analyser-editor-toolbar">
            <div className="analyser-editor-document-name">
              <Sparkles size={15} />

              <span>
                {selectedDoc
                  ? getDocumentName(selectedDoc)
                  : "Document content"}
              </span>
            </div>

            <div className="analyser-editor-tools">
              {activeView === "markdown" && (
                <button
                  type="button"
                  className="analyser-small-action"
                  onClick={() =>
                    setIsEditing((value) => !value)
                  }
                  disabled={!draftMarkdown && !documentMarkdown}
                >
                  {isEditing ? (
                    <Eye size={14} />
                  ) : (
                    <Pencil size={14} />
                  )}

                  {isEditing ? "View Markdown" : "Edit Markdown"}
                </button>
              )}

              {activeView !== "sections" && (
                <button
                  type="button"
                  className="analyser-icon-action"
                  onClick={() =>
                    handleCopy(draftMarkdown || documentMarkdown)
                  }
                  title="Copy Markdown"
                  disabled={!draftMarkdown && !documentMarkdown}
                >
                  {copyState === "content" ? (
                    <Check size={15} />
                  ) : (
                    <Copy size={15} />
                  )}
                </button>
              )}
            </div>
          </div>

          {/* SINGLE GO TO SECTION DROPDOWN */}

          {activeView === "sections" && (
            <div className="analyser-section-navigation">
              <div className="analyser-section-navigation-select">
                <select
                  value={sectionTarget}
                  onChange={handleSectionNavigation}
                  aria-label="Navigate to document section"
                >
                  <option value="">Go to section</option>

                  <option value="text">
                    Text ({textBlocks.length})
                  </option>

                  <option value="tables">
                    Tables ({tableBlocks.length})
                  </option>

                  <option value="diagrams">
                    Diagrams ({diagramBlocks.length})
                  </option>
                </select>

                <ChevronDown size={17} />
              </div>
            </div>
          )}

          {/* CONTENT BODY */}

          <div className="analyser-editor-body">
            {!selectedDoc ? (
              <div className="analyser-content-empty">
                <FileSearch size={30} />
                <h3>Select a document</h3>
                <p>
                  Choose a PDF to view its extracted content.
                </p>
              </div>
            ) : analysisLoading ? (
              <div className="analyser-content-empty">
                <Sparkles size={30} />
                <h3>Loading document analysis</h3>
                <p>
                  Fetching formatted text, tables and diagrams…
                </p>
              </div>
            ) : analysisError ? (
              <div className="analyser-content-empty">
                <FileSearch size={30} />
                <h3>Could not load extraction results</h3>
                <p>{analysisError}</p>

                <button
                  type="button"
                  className="analyser-retry-button"
                  onClick={handleRefreshResults}
                >
                  <RefreshCw size={15} />
                  Try again
                </button>
              </div>
            ) : !documentMarkdown && contentBlocks.length === 0 ? (
              <div className="analyser-content-empty">
                <Sparkles size={30} />
                <h3>No extracted content found</h3>
                <p>
                  The API returned no document Markdown or
                  normalized text, tables and diagram descriptions.
                </p>
              </div>
            ) : (
              <>
                {/* EDIT SECTIONS */}

                {activeView === "sections" && renderSectionsView()}

                {/* RAW MARKDOWN */}

                {activeView === "markdown" && (
                  <div className="analyser-markdown-tab">
                    {isEditing ? (
                      <textarea
                        className="analyser-markdown-editor"
                        value={draftMarkdown}
                        onChange={(event) =>
                          setDraftMarkdown(event.target.value)
                        }
                        placeholder="Edit the extracted document Markdown..."
                        spellCheck={false}
                      />
                    ) : (
                      <pre className="analyser-raw-markdown">
                        {draftMarkdown || documentMarkdown}
                      </pre>
                    )}
                  </div>
                )}

                {/* PREVIEW: FORMATTED MARKDOWN AND TABLES */}

                {activeView === "preview" && (
                  <div className="analyser-preview-tab">
                    <MarkdownDocument
                      content={draftMarkdown || documentMarkdown}
                    />
                  </div>
                )}
              </>
            )}
          </div>

          {/* FOOTER */}

          <div className="analyser-run-footer">
            <button
              type="button"
              className="analyser-run-button"
              onClick={handleRefreshResults}
              disabled={
                !selectedDocumentId ||
                analysisLoading ||
                isRefreshing
              }
              title="Reload the latest stored extraction results from the API"
            >
              <RefreshCw
                size={16}
                className={isRefreshing ? "is-spinning" : ""}
              />

              {isRefreshing
                ? "Refreshing..."
                : "Refresh results"}
            </button>

            <p>
              This reloads the latest stored results.
              Triggering a new extraction requires a backend rerun endpoint.
            </p>
          </div>
        </section>
      </main>
    </div>
  );
}
