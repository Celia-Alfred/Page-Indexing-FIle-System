
import { useCallback, useEffect, useMemo, useState } from "react";

import {

  ArrowLeft,

  ChevronDown,

  ChevronRight,

  FileText,

  Folder,

  FolderOpen,

  Table2,

  Image as ImageIcon,

  LoaderCircle,

  AlertCircle,

  Code,

  ExternalLink,

} from "lucide-react";



import {

  getFormattedDocument,

  getVisualExtractions,

  getVisualRegionImageUrl,

  getEmbeddedImageUrl,

  getDocumentIndexStructure,

  getIndexMarkdown,

} from "../services/api";


import "./DocumentContentViewer.css";
const API_BASE_URL = (

  import.meta.env.VITE_API_BASE_URL || "http://127.0.0.1:8000"

).replace(/\/+$/, "");


const isObject = (value) =>

  value !== null && typeof value === "object" && !Array.isArray(value);


const asArray = (value) => (Array.isArray(value) ? value : []);


const getValue = (...values) =>

  values.find(

    (value) => value !== undefined && value !== null && value !== ""

  );



const getNumber = (...values) => {

  const value = getValue(...values);

  const number = Number(value);



  return Number.isFinite(number) ? number : null;

};



const getPageNumber = (record) => {

  const number = getNumber(

    record?.page_number,

    record?.page,

    record?.pageNumber,

    record?.start_page

  );



  return number !== null && number > 0 ? number : null;

};



const getRecordTitle = (record, fallback = "Untitled record") =>

  getValue(

    record?.title,

    record?.name,

    record?.heading,

    record?.table_title,

    record?.block_type,

    record?.region_type,

    record?.image_name,

    record?.index_id,

    fallback

  );



const getRecordId = (record) =>

  getValue(record?.index_id, record?.id, record?._id);



const getPageNumbers = (record) => {

  const values = [

    ...asArray(record?.page_numbers),

    ...asArray(record?.pages),

    record?.page_number,

    record?.page,

    record?.start_page,

    record?.end_page,

  ];



  return [

    ...new Set(

      values

        .map(Number)

        .filter((number) => Number.isFinite(number) && number > 0)

    ),

  ].sort((a, b) => a - b);

};



const getPageRange = (record) => {

  const start = getNumber(

    record?.start_page,

    record?.page_start,

    record?.page_number,

    record?.page

  );



  const end = getNumber(

    record?.end_page,

    record?.page_end,

    record?.page_number,

    record?.page

  );



  return {

    start: start !== null && start > 0 ? start : null,

    end: end !== null && end > 0 ? end : null,

  };

};



const getBlockRange = (record) => {

  const start = getNumber(

    record?.start_block,

    record?.block_start,

    record?.start_block_id,

    record?.first_block,

    record?.block_start_index

  );



  const end = getNumber(

    record?.end_block,

    record?.block_end,

    record?.end_block_id,

    record?.last_block,

    record?.block_end_index

  );



  return { start, end };

};



const formatBlockRange = (record) => {

  const { start, end } = getBlockRange(record);



  if (start === null && end === null) return "";



  if (start !== null && end !== null) {

    return `Blocks ${start}–${end}`;

  }



  return start !== null ? `Start block ${start}` : `End block ${end}`;

};



const formatPageRange = (record) => {

  const { start, end } = getPageRange(record);



  if (!start && !end) {

    const pages = getPageNumbers(record);



    if (pages.length === 0) return "";

    if (pages.length === 1) return `Page ${pages[0]}`;



    return `Pages ${pages[0]}–${pages[pages.length - 1]}`;

  }



  if (start && end && start !== end) {

    return `Pages ${start}–${end}`;

  }



  return `Page ${start || end}`;

};







const getCellText = (cell) => {

  if (cell === null || cell === undefined) return "";



  if (typeof cell === "string" || typeof cell === "number") {

    return String(cell);

  }



  if (Array.isArray(cell)) {

    return cell.map(getCellText).join(" ");

  }



  if (isObject(cell)) {

    return String(

      getValue(cell.text, cell.value, cell.content, cell.label, "")

    );

  }



  return String(cell);

};



const getTableHeaders = (table) => {

  const headers = getValue(

    table?.headers,

    table?.columns,

    table?.column_names,

    table?.header

  );



  if (!Array.isArray(headers)) return [];



  return headers.map(getCellText);

};



const getTableRows = (table) => {

  const rows = getValue(

    table?.rows,

    table?.data,

    table?.table_rows,

    table?.body

  );



  if (!Array.isArray(rows)) return [];



  return rows.map((row) => {

    if (Array.isArray(row)) {

      return row.map(getCellText);

    }



    if (isObject(row)) {

      return Object.values(row).map(getCellText);

    }



    return [getCellText(row)];

  });

};




const normalizeTableText = (value) =>

  String(value ?? "")

    .replace(/\s+/g, " ")

    .trim()

    .toLowerCase();



const getTableFingerprint = (table) => {

  const markdown = getValue(

    table?.markdown,

    table?.markdown_content,

    table?.table_markdown,

    table?.markdown_text

  );



  const headers = getTableHeaders(table);

  const rows = getTableRows(table);

  const pages = getTablePages(table);

  const blocks = getBlockRange(table);



  const content = normalizeTableText(

    markdown ||

      JSON.stringify({

        headers,

        rows,

      })

  );




  return JSON.stringify({

    content,

    pages,

    startBlock: blocks.start,

    endBlock: blocks.end,

  });

};



const removeDuplicateTables = (tables) => {

  const seenIds = new Set();

  const seenFingerprints = new Set();



  return tables.filter((table) => {

    if (!isObject(table)) return false;



    const id = getRecordId(table);



    if (id && seenIds.has(String(id))) {

      return false;

    }



    const fingerprint = getTableFingerprint(table);



    if (seenFingerprints.has(fingerprint)) {

      return false;

    }



    if (id) seenIds.add(String(id));

    seenFingerprints.add(fingerprint);



    return true;

  });

};





const getMarkdownText = (data) => {

  if (typeof data === "string") return data;

  if (!isObject(data)) return "";



  return getValue(

    data.markdown,

    data.markdown_content,

    data.content,

    data.text,

    data.data?.markdown,

    data.data?.markdown_content,

    ""

  );

};



const resolveImageUrl = (url) => {

  if (!url || typeof url !== "string") return "";



  if (/^(https?:|data:|blob:)/i.test(url)) {

    return url;

  }



  return `${API_BASE_URL}${url.startsWith("/") ? "" : "/"}${url}`;

};



const getRegionImage = (documentId, region) => {

  const directUrl = getValue(

    region?.image_url,

    region?.image_path,

    region?.url

  );



  if (directUrl) return resolveImageUrl(directUrl);



  const page = getPageNumber(region);

  const regionId = getValue(region?.region_id, region?.id);



  if (!page || !regionId) return "";



  return getVisualRegionImageUrl(documentId, page, regionId);

};



const getEmbeddedImage = (documentId, page, image) => {

  const directUrl = getValue(

    image?.image_url,

    image?.url,

    image?.image_path

  );



  if (directUrl) return resolveImageUrl(directUrl);



  const imageIndex = getValue(image?.image_index, image?.index);



  if (imageIndex === undefined || imageIndex === null || !page) {

    return "";

  }



  return getEmbeddedImageUrl(documentId, page, imageIndex);

};





const getIndexCategories = (indexData) => {

  const indexes = indexData?.indexes || {};



  return {

    text: asArray(indexes.text?.records),

    table: asArray(indexes.table?.records),

    diagram: asArray(indexes.diagram?.records),

  };

};



const getDocumentTree = (data) => {

  if (!isObject(data)) return null;



  const savedTree = data.page_index_tree;



  if (!isObject(savedTree)) return null;



  return (

    savedTree.tree ||

    savedTree.index_tree ||

    savedTree.root ||

    savedTree.structure ||

    savedTree.document_tree ||

    savedTree.index_structure ||

    savedTree

  );

};



const getNodeChildren = (node) =>

  asArray(

    getValue(

      node?.children,

      node?.nodes,

      node?.sections,

      node?.pages

    )

  );



const getNodeType = (node) =>

  String(

    getValue(

      node?.node_type,

      node?.type,

      node?.kind,

      node?.level_type,

      ""

    )

  ).toLowerCase();



const getNodeTitle = (node) =>

  getValue(

    node?.title,

    node?.name,

    node?.heading,

    node?.label,

    node?.filename,

    node?.document_title,

    node?.page_number ? `Page ${node.page_number}` : "",

    "Untitled section"

  );



const getNodeContent = (node) =>

  getValue(

    node?.content,

    node?.text,

    node?.markdown,

    node?.summary,

    node?.description,

    node?.page_content,

    ""

  );



const getNodePages = (node) => formatPageRange(node);



const getNodeStableId = (node, path) =>

  getValue(

    node?.node_id,

    node?.id,

    node?._id,

    node?.page_number ? `page-${node.page_number}` : "",

    `${path}-${getNodeTitle(node)}`

  );



const getNodeLevel = (node) =>

  getValue(node?.level, node?.section_level, node?.heading_level);



const isStructuralNode = (node) => {

  const type = getNodeType(node);

  const children = getNodeChildren(node);



  return (

    children.length > 0 ||

    type.includes("document") ||

    type.includes("root") ||

    type.includes("section") ||

    type.includes("chapter") ||

    type.includes("page") ||

    type.includes("heading")

  );

};





const getTablePages = (table) => {

  const pages = getPageNumbers(table);



  if (pages.length > 0) return pages;



  return [

    ...new Set(

      asArray(table?.segments)

        .map(getPageNumber)

        .filter((page) => page !== null)

    ),

  ];

};



const rangesOverlap = (first, second) => {

  if (

    first.start === null ||

    first.end === null ||

    second.start === null ||

    second.end === null

  ) {

    return false;

  }



  return first.start <= second.end && second.start <= first.end;

};

const tableMatchesNode = (table, node) => {

  const tableBlocks = getBlockRange(table);

  const nodeBlocks = getBlockRange(node);



  const hasTableBlockRange =

    tableBlocks.start !== null &&

    tableBlocks.end !== null;



  const hasNodeBlockRange =

    nodeBlocks.start !== null &&

    nodeBlocks.end !== null;



  // Match by block range when both ranges exist.

  if (hasTableBlockRange && hasNodeBlockRange) {

    return (

      tableBlocks.start >= nodeBlocks.start &&

      tableBlocks.end <= nodeBlocks.end

    );

  }




  const tablePages = getTablePages(table);

  const nodePages = getPageNumbers(node);



  if (!tablePages.length || !nodePages.length) {

    return false;

  }



  return tablePages.some((page) => nodePages.includes(page));

};



const buildTableAssignments = (tree, tables) => {

  const assignments = new Map();



  if (!tree || tables.length === 0) return assignments;



  const nodes = [];



  const walk = (node, path, depth) => {

    if (!isObject(node)) return;



    nodes.push({

      node,

      nodeId: getNodeStableId(node, path),

      depth,

    });



    getNodeChildren(node).forEach((child, index) => {

      walk(child, `${path}-${index}`, depth + 1);

    });

  };



  walk(tree, "document-root", 0);



  tables.forEach((table, tableIndex) => {

    const candidates = nodes.filter(({ node }) =>

      tableMatchesNode(table, node)

    );



    if (candidates.length === 0) {

      assignments.set("unassigned", [

        ...(assignments.get("unassigned") || []),

        {

          ...table,

          __groupTableKey:

            getRecordId(table) || `table-${tableIndex}`,

        },

      ]);

      return;

    }



    const tableBlocks = getBlockRange(table);



    candidates.sort((a, b) => {

      const aRange = getBlockRange(a.node);

      const bRange = getBlockRange(b.node);



      const aHasBlockRange =

        tableBlocks.start !== null &&

        tableBlocks.end !== null &&

        aRange.start !== null &&

        aRange.end !== null;



      const bHasBlockRange =

        tableBlocks.start !== null &&

        tableBlocks.end !== null &&

        bRange.start !== null &&

        bRange.end !== null;



      if (aHasBlockRange !== bHasBlockRange) {

        return aHasBlockRange ? -1 : 1;

      }



      return b.depth - a.depth;

    });



    const target = candidates[0];



    assignments.set(target.nodeId, [

      ...(assignments.get(target.nodeId) || []),

      {

        ...table,

        __groupTableKey:

          getRecordId(table) || `table-${tableIndex}`,

      },

    ]);

  });



  return assignments;

};





function DocumentTreeNode({

  node,

  path,

  depth = 0,

  expandedNodes,

  onToggle,

  onSelect,

  selectedNodeId,

  tableAssignments,

}) {

  if (!isObject(node)) return null;



  const nodeId = getNodeStableId(node, path);

  const rawChildren = getNodeChildren(node);



  const structuralChildren = rawChildren.filter(isStructuralNode);



  const rawContentChildren = rawChildren.filter(

    (child) => !isStructuralNode(child)

  );



  const assignedTables = asArray(tableAssignments.get(nodeId));



  const nodeType = getNodeType(node);

  const title = getNodeTitle(node);

  const pageInfo = getNodePages(node);

  const level = getNodeLevel(node);

  const blockInfo = formatBlockRange(node);



  const isPage =

    nodeType.includes("page") ||

    node?.page_number !== undefined ||

    node?.is_page === true;



  const isDocument =

    nodeType.includes("document") || nodeType.includes("root");



  const contentValue = getNodeContent(node);



  const groupedText =

    typeof contentValue === "string"

      ? contentValue.trim()

      : Array.isArray(contentValue)

        ? contentValue.map(getCellText).join("\n\n").trim()

        : "";



  const childText = rawContentChildren

    .map(getNodeContent)

    .filter((value) => typeof value === "string" && value.trim())

    .join("\n\n")

    .trim();



  const textContent = groupedText || childText;



  const textNode = textContent

    ? {

        node_type: "grouped_text",

        title: "Text Content",

        content: textContent,

        start_block: getValue(

          node?.start_block,

          node?.block_start,

          rawContentChildren[0]?.start_block,

          rawContentChildren[0]?.block_start

        ),

        end_block: getValue(

          node?.end_block,

          node?.block_end,

          rawContentChildren[rawContentChildren.length - 1]?.end_block,

          rawContentChildren[rawContentChildren.length - 1]?.block_end

        ),

        start_page: node?.start_page,

        end_page: node?.end_page,

        __groupedText: true,

      }

    : null;



  const displayChildren = [

    ...structuralChildren.map((child, index) => ({

      node: child,

      path: `${path}-${index}`,

      type: "structural",

    })),

    ...(textNode

      ? [

          {

            node: textNode,

            path: `${path}-text-content`,

            type: "text",

          },

        ]

      : []),

    ...assignedTables.map((table, index) => ({

      node: {

        ...table,

        node_type: "grouped_table",

        title: getRecordTitle(table, `Table ${index + 1}`),

        __groupedTable: true,

      },

      path: `${path}-table-${index}`,

      type: "table",

    })),

  ];



  const hasChildren = displayChildren.length > 0;

  const expanded = expandedNodes[nodeId] ?? depth < 2;

  const selected = selectedNodeId === nodeId;



  const Icon = isDocument

    ? FileText

    : isPage

      ? FileText

      : expanded

        ? FolderOpen

        : Folder;



  const label = isDocument

    ? "Document"

    : isPage

      ? "Page"

      : "Section";



  return (

    <div className="document-tree-node">

      <div

        className={`document-tree-node-row ${selected ? "selected" : ""}`}

        style={{ "--tree-depth": depth }}

      >

        {hasChildren ? (

          <button

            type="button"

            className="document-tree-toggle"

            aria-label={expanded ? "Collapse" : "Expand"}

            aria-expanded={expanded}

            onClick={() => onToggle(nodeId)}

          >

            {expanded ? (

              <ChevronDown size={15} />

            ) : (

              <ChevronRight size={15} />

            )}

          </button>

        ) : (

          <span className="document-tree-toggle-placeholder" />

        )}



        <button

          type="button"

          className="document-tree-node-select"

          onClick={() => onSelect(node, nodeId)}

        >

          <Icon size={16} className="document-tree-node-icon" />



          <span className="document-tree-node-label">

            <span className="document-tree-node-title">{title}</span>



            <span className="document-tree-node-meta">

              <span className="document-tree-type">{label}</span>



              {level !== undefined && <span>Level {level}</span>}

              {pageInfo && <span>{pageInfo}</span>}

              {blockInfo && <span>{blockInfo}</span>}

            </span>

          </span>

        </button>

      </div>



      {hasChildren && expanded && (

        <div className="document-tree-children">

          {displayChildren.map((entry) => {

            const entryId = getNodeStableId(entry.node, entry.path);



            if (entry.type === "text" || entry.type === "table") {

              const isTable = entry.type === "table";



              return (

                <div className="document-tree-node" key={entryId}>

                  <div

                    className={`document-tree-node-row ${

                      selectedNodeId === entryId ? "selected" : ""

                    }`}

                    style={{ "--tree-depth": depth + 1 }}

                  >

                    <span className="document-tree-toggle-placeholder" />



                    <button

                      type="button"

                      className="document-tree-node-select"

                      onClick={() => onSelect(entry.node, entryId)}

                    >

                      {isTable ? (

                        <Table2

                          size={15}

                          className="document-tree-node-icon"

                        />

                      ) : (

                        <FileText

                          size={15}

                          className="document-tree-node-icon"

                        />

                      )}



                      <span className="document-tree-node-label">

                        <span className="document-tree-node-title">

                          {isTable

                            ? getNodeTitle(entry.node)

                            : "Text Content"}

                        </span>



                        <span className="document-tree-node-meta">

                          {isTable ? <span>Table</span> : null}



                          {formatBlockRange(entry.node) && (

                            <span>{formatBlockRange(entry.node)}</span>

                          )}



                          {formatPageRange(entry.node) && (

                            <span>{formatPageRange(entry.node)}</span>

                          )}

                        </span>

                      </span>

                    </button>

                  </div>

                </div>

              );

            }



            return (

              <DocumentTreeNode

                key={entryId}

                node={entry.node}

                path={entry.path}

                depth={depth + 1}

                expandedNodes={expandedNodes}

                onToggle={onToggle}

                onSelect={onSelect}

                selectedNodeId={selectedNodeId}

                tableAssignments={tableAssignments}

              />

            );

          })}

        </div>

      )}

    </div>

  );

}



function formatInlineText(text) {

  if (!text) return text;



  const parts = String(text).split(/(\*\*.*?\*\*|\*.*?\*|`.*?`)/g);



  return parts.map((part, index) => {

    if (part.startsWith("**") && part.endsWith("**")) {

      return <strong key={index}>{part.slice(2, -2)}</strong>;

    }



    if (part.startsWith("*") && part.endsWith("*")) {

      return <em key={index}>{part.slice(1, -1)}</em>;

    }



    if (part.startsWith("`") && part.endsWith("`")) {

      return <code key={index}>{part.slice(1, -1)}</code>;

    }



    return part;

  });

}



function MarkdownFormattedText({ text }) {

  const lines = String(text || "").split("\n");

  const elements = [];

  let index = 0;



  while (index < lines.length) {

    const line = lines[index].trim();



    if (!line) {

      index++;

      continue;

    }



    // Markdown table

    if (line.startsWith("|") && lines[index + 1]?.includes("---")) {

      const headers = line

        .split("|")

        .slice(1, -1)

        .map((cell) => cell.trim());



      index += 2;



      const rows = [];



      while (

        index < lines.length &&

        lines[index].trim().startsWith("|")

      ) {

        rows.push(

          lines[index]

            .split("|")

            .slice(1, -1)

            .map((cell) => cell.trim())

        );



        index++;

      }



      elements.push(

        <div className="content-table-scroll" key={`table-${index}`}>

          <table className="content-data-table">

            <thead>

              <tr>

                {headers.map((header, i) => (

                  <th key={i}>{formatInlineText(header)}</th>

                ))}

              </tr>

            </thead>



            <tbody>

              {rows.map((row, rowIndex) => (

                <tr key={rowIndex}>

                  {row.map((cell, cellIndex) => (

                    <td key={cellIndex}>{formatInlineText(cell)}</td>

                  ))}

                </tr>

              ))}

            </tbody>

          </table>

        </div>

      );



      continue;

    }




    const headingMatch = line.match(/^(#{1,6})\s+(.+)$/);



    if (headingMatch) {

      const level = headingMatch[1].length;



      elements.push(

        <div

          className={`formatted-heading formatted-heading-${level}`}

          key={`heading-${index}`}

        >

          {formatInlineText(headingMatch[2])}

        </div>

      );



      index++;

      continue;

    }


    if (/^[-*]\s+/.test(line)) {

      const items = [];



      while (

        index < lines.length &&

        /^[-*]\s+/.test(lines[index].trim())

      ) {

        items.push(lines[index].trim().replace(/^[-*]\s+/, ""));

        index++;

      }



      elements.push(

        <ul className="formatted-list" key={`list-${index}`}>

          {items.map((item, i) => (

            <li key={i}>{formatInlineText(item)}</li>

          ))}

        </ul>

      );



      continue;

    }



    // Numbered list

    if (/^\d+\.\s+/.test(line)) {

      const items = [];



      while (

        index < lines.length &&

        /^\d+\.\s+/.test(lines[index].trim())

      ) {

        items.push(

          lines[index].trim().replace(/^\d+\.\s+/, "")

        );

        index++;

      }



      elements.push(

        <ol className="formatted-list" key={`ordered-${index}`}>

          {items.map((item, i) => (

            <li key={i}>{formatInlineText(item)}</li>

          ))}

        </ol>

      );



      continue;

    }



    elements.push(

      <p className="formatted-paragraph" key={`paragraph-${index}`}>

        {formatInlineText(line)}

      </p>

    );



    index++;

  }



  return <div className="formatted-markdown">{elements}</div>;

}





function StructuredDataRenderer({ data, depth = 0 }) {

  if (data === null || data === undefined) {

    return <span className="formatted-empty-value">—</span>;

  }



  if (typeof data === "string") {

    const trimmed = data.trim();




    if (

      (trimmed.startsWith("{") && trimmed.endsWith("}")) ||

      (trimmed.startsWith("[") && trimmed.endsWith("]"))

    ) {

      try {

        return (

          <StructuredDataRenderer

            data={JSON.parse(trimmed)}

            depth={depth}

          />

        );

      } catch {


      }

    }



    return <MarkdownFormattedText text={data} />;

  }



  if (typeof data === "number" || typeof data === "boolean") {

    return <span className="formatted-value">{String(data)}</span>;

  }



  if (Array.isArray(data)) {

    if (data.length === 0) {

      return <span className="formatted-empty-value">No data</span>;

    }




    if (data.every((item) => isObject(item))) {

      const columns = [

        ...new Set(data.flatMap((item) => Object.keys(item))),

      ];



      return (

        <div className="content-table-scroll">

          <table className="content-data-table">

            <thead>

              <tr>

                {columns.map((column) => (

                  <th key={column}>{column}</th>

                ))}

              </tr>

            </thead>



            <tbody>

              {data.map((row, rowIndex) => (

                <tr key={rowIndex}>

                  {columns.map((column) => (

                    <td key={column}>

                      <StructuredDataRenderer

                        data={row[column]}

                        depth={depth + 1}

                      />

                    </td>

                  ))}

                </tr>

              ))}

            </tbody>

          </table>

        </div>

      );

    }




    return (

      <div className="formatted-array">

        {data.map((item, index) => (

          <div className="formatted-array-item" key={index}>

            <span className="formatted-array-index">{index + 1}</span>



            <div className="formatted-array-content">

              <StructuredDataRenderer

                data={item}

                depth={depth + 1}

              />

            </div>

          </div>

        ))}

      </div>

    );

  }



  if (isObject(data)) {

    const entries = Object.entries(data).filter(

      ([, value]) =>

        value !== undefined &&

        value !== null &&

        value !== ""

    );



    if (entries.length === 0) {

      return <span className="formatted-empty-value">No content</span>;

    }



    return (

      <div

        className={`formatted-object ${

          depth > 0 ? "formatted-object-nested" : ""

        }`}

      >

        {entries.map(([key, value]) => (

          <div className="formatted-object-field" key={key}>

            <div className="formatted-object-key">

              {key

                .replace(/_/g, " ")

                .replace(/\b\w/g, (char) => char.toUpperCase())}

            </div>



            <div className="formatted-object-value">

              <StructuredDataRenderer

                data={value}

                depth={depth + 1}

              />

            </div>

          </div>

        ))}

      </div>

    );

  }



  return <span>{String(data)}</span>;

}



function MarkdownPreview({ markdown, loading, error }) {

  if (loading) {

    return (

      <div className="index-markdown-state">

        <LoaderCircle className="spin" size={20} />

        Loading content...

      </div>

    );

  }



  if (error) {

    return <div className="index-markdown-error">{error}</div>;

  }



  if (!markdown) {

    return (

      <div className="index-markdown-empty">

        Select a section, text group, table, or index record to view its content.

      </div>

    );

  }



  return (

    <div className="formatted-data-preview">

      <StructuredDataRenderer data={markdown} />

    </div>

  );

}









function TableCard({ table }) {

  const headers = getTableHeaders(table);

  const rows = getTableRows(table);

  const pages = getPageNumbers(table);

  const segments = asArray(table?.segments);

  const blockInfo = formatBlockRange(table);



  const escapeMarkdownCell = (value) =>

    String(value ?? "")

      .replace(/\|/g, "\\|")

      .replace(/\r?\n/g, "<br>");



  // Get the stored Markdown table, if available.

  const getStoredMarkdown = () =>

    getValue(

      table?.markdown,

      table?.markdown_content,

      table?.table_markdown,

      table?.markdown_text

    );




  const parseMarkdownTable = (markdown) => {

    if (typeof markdown !== "string" || !markdown.trim()) {

      return null;

    }



    const lines = markdown

      .split(/\r?\n/)

      .map((line) => line.trim())

      .filter((line) => line.startsWith("|") && line.endsWith("|"));



    if (lines.length < 2) {

      return null;

    }



    const parseCells = (line) =>

      line

        .slice(1, -1)

        .split(/(?<!\\)\|/)

        .map((cell) =>

          cell

            .replace(/\\\|/g, "|")

            .replace(/<br\s*\/?>/gi, "\n")

            .trim()

        );



    const parsedHeaders = parseCells(lines[0]);




    const isSeparatorRow = (line) =>

      parseCells(line).every((cell) =>

        /^:?-{3,}:?$/.test(cell.replace(/\s/g, ""))

      );



    const separatorIndex = lines.findIndex(

      (line, index) => index > 0 && isSeparatorRow(line)

    );



    if (parsedHeaders.length === 0 || separatorIndex === -1) {

      return null;

    }



    const parsedRows = lines

      .slice(separatorIndex + 1)

      .filter((line) => !isSeparatorRow(line))

      .map(parseCells);



    return {

      headers: parsedHeaders,

      rows: parsedRows,

    };

  };




  const storedMarkdown = getStoredMarkdown();

  const parsedMarkdown = parseMarkdownTable(storedMarkdown);



  const displayHeaders =

    parsedMarkdown?.headers?.length > 0

      ? parsedMarkdown.headers

      : headers;



  const displayRows =

    parsedMarkdown?.rows?.length > 0

      ? parsedMarkdown.rows

      : rows;




  const getTableMarkdown = () => {

    if (typeof storedMarkdown === "string" && storedMarkdown.trim()) {

      return storedMarkdown;

    }



    if (headers.length === 0 && rows.length === 0) {

      return "";

    }



    const columnCount = Math.max(

      headers.length,

      ...rows.map((row) => row.length),

      0

    );



    if (columnCount === 0) {

      return "";

    }



    const markdownHeaders =

      headers.length > 0

        ? headers

        : Array.from(

            { length: columnCount },

            (_, index) => `Column ${index + 1}`

          );



    const headerLine = `| ${markdownHeaders

      .map(escapeMarkdownCell)

      .join(" | ")} |`;



    const separatorLine = `| ${markdownHeaders

      .map(() => "---")

      .join(" | ")} |`;



    const rowLines = rows.map(

      (row) =>

        `| ${Array.from({ length: columnCount }, (_, index) =>

          escapeMarkdownCell(row[index] ?? "")

        ).join(" | ")} |`

    );



    return [headerLine, separatorLine, ...rowLines].join("\n");

  };



  const tableMarkdown = getTableMarkdown();



  return (

    <article className="content-table-card">

      {/* Table heading */}

      <div className="content-table-heading">

        <div>

          <h3>{getRecordTitle(table, "Untitled table")}</h3>



          <div className="content-table-metadata">

            {pages.length > 0 && (

              <span>

                {pages.length === 1

                  ? `Page ${pages[0]}`

                  : `Pages ${pages[0]}–${pages[pages.length - 1]}`}

              </span>

            )}



            {blockInfo && <span>{blockInfo}</span>}



            {table?.level !== undefined && (

              <span>Level {table.level}</span>

            )}



            {table?.row_count !== undefined && (

              <span>{table.row_count} rows</span>

            )}



            {table?.column_count !== undefined && (

              <span>{table.column_count} columns</span>

            )}

          </div>

        </div>

      </div>



      {/* Render table using Markdown columns when available */}

      {displayHeaders.length > 0 || displayRows.length > 0 ? (

        <div className="content-table-scroll">

          <table className="content-data-table">

            {displayHeaders.length > 0 && (

              <thead>

                <tr>

                  {displayHeaders.map((header, index) => (

                    <th key={`${header}-${index}`}>

                      {header}

                    </th>

                  ))}

                </tr>

              </thead>

            )}



            <tbody>

              {displayRows.map((row, rowIndex) => (

                <tr key={rowIndex}>

                  {row.map((cell, cellIndex) => (

                    <td key={`${rowIndex}-${cellIndex}`}>

                      {String(cell ?? "")

                        .split("\n")

                        .map((line, lineIndex) => (

                          <span key={lineIndex}>

                            {lineIndex > 0 && <br />}

                            {line}

                          </span>

                        ))}

                    </td>

                  ))}

                </tr>

              ))}

            </tbody>

          </table>

        </div>

      ) : (

        <div className="content-empty">

          Structured table data is not available for this record.

        </div>

      )}



      {/* Markdown source for this specific table */}

      {tableMarkdown && (

        <details className="content-table-markdown">

          <summary>

            <Code size={15} />

            Markdown Source

          </summary>



          <div className="content-table-markdown-content">

            <pre>

              <code>{tableMarkdown}</code>

            </pre>

          </div>

        </details>

      )}



      {/* Table segments */}

      {segments.length > 0 && (

        <div className="content-table-segments">

          <h4>Table segments</h4>



          <div className="content-table-segment-list">

            {segments.map((segment, index) => (

              <div

                className="content-table-segment"

                key={getRecordId(segment) || index}

              >

                <span>Segment {index + 1}</span>



                <span>

                  {getPageNumber(segment)

                    ? `Page ${getPageNumber(segment)}`

                    : "Page unavailable"}

                </span>

              </div>

            ))}

          </div>

        </div>

      )}

    </article>

  );

}


function VisualCard({ item, imageUrl, type = "diagram" }) {

  const page = getPageNumber(item);



  const description = getValue(

    item?.ai_description,

    item?.description,

    item?.summary,

    item?.caption

  );



  const ocrText = getValue(

    item?.ocr_text,

    item?.extracted_text,

    item?.text

  );



  return (

    <article className="content-visual-card">

      {imageUrl ? (

        <a

          className="content-visual-image-link"

          href={imageUrl}

          target="_blank"

          rel="noreferrer"

          title="Open image"

        >

          <img

            className="content-visual-image"

            src={imageUrl}

            alt={getRecordTitle(item, type)}

            loading="lazy"

          />



          <ExternalLink size={15} />

        </a>

      ) : (

        <div className="content-visual-image-placeholder">

          <ImageIcon size={28} />

          <span>Image preview unavailable</span>

        </div>

      )}



      <div className="content-visual-info">

        <div className="content-visual-title-row">

          <h3>

            {getRecordTitle(

              item,

              type === "diagram" ? "Diagram" : "Image"

            )}

          </h3>



          {page && <span className="content-visual-page">Page {page}</span>}

        </div>



        {item?.confidence !== undefined && (

          <span className="content-visual-confidence">

            Confidence: {Math.round(Number(item.confidence) * 100)}%

          </span>

        )}



        {description && (

          <div className="content-visual-description">

            <strong>Description</strong>

            <p>{description}</p>

          </div>

        )}



        {ocrText && (

          <details className="content-visual-ocr">

            <summary>Extracted OCR text</summary>

            <p>{ocrText}</p>

          </details>

        )}



        {item?.width && item?.height && (

          <span className="content-visual-dimensions">

            {item.width} × {item.height}

          </span>

        )}

      </div>

    </article>

  );

}




export default function DocumentContentViewer({ document, onBack }) {

  const documentId = document?.document_id;



  const [formattedData, setFormattedData] = useState(null);

  const [visualData, setVisualData] = useState(null);

  const [indexData, setIndexData] = useState(null);



  const [activeTab, setActiveTab] = useState("index");



  const [expandedNodes, setExpandedNodes] = useState({});

  const [selectedNodeId, setSelectedNodeId] = useState(null);

  const [selectedNode, setSelectedNode] = useState(null);



  const [selectedIndexId, setSelectedIndexId] = useState(null);

  const [selectedMarkdown, setSelectedMarkdown] = useState("");

  const [markdownLoading, setMarkdownLoading] = useState(false);

  const [markdownError, setMarkdownError] = useState("");



  const [loading, setLoading] = useState(true);

  const [error, setError] = useState("");



  useEffect(() => {

    if (!documentId) {

      setError("Document ID is missing.");

      setLoading(false);

      return;

    }



    let cancelled = false;



    const loadDocument = async () => {

      setLoading(true);

      setError("");



      const results = await Promise.allSettled([

        getFormattedDocument(documentId),

        getVisualExtractions(documentId),

        getDocumentIndexStructure(documentId),

      ]);



      if (cancelled) return;



      const [formattedResult, visualResult, indexResult] = results;



      setFormattedData(

        formattedResult.status === "fulfilled"

          ? formattedResult.value

          : null

      );



      setVisualData(

        visualResult.status === "fulfilled"

          ? visualResult.value

          : null

      );



      setIndexData(

        indexResult.status === "fulfilled"

          ? indexResult.value

          : null

      );



      if (

        formattedResult.status === "rejected" &&

        visualResult.status === "rejected" &&

        indexResult.status === "rejected"

      ) {

        setError("Unable to load document content and index information.");

      } else if (indexResult.status === "rejected") {

        setError(

          "Document content loaded, but the index structure could not be loaded."

        );

      }



      setLoading(false);

    };



    loadDocument();



    return () => {

      cancelled = true;

    };

  }, [documentId]);



  const categories = useMemo(

    () => getIndexCategories(indexData),

    [indexData]

  );



  const documentTree = useMemo(

    () => getDocumentTree(indexData),

    [indexData]

  );



  const totalPages = Math.max(

    Number(indexData?.total_pages || 0),

    Number(formattedData?.total_pages || 0),

    ...asArray(visualData?.pages).map((page) =>

      Number(page?.page_number || 0)

    ),

    1

  );



  const logicalTables = useMemo(() => {

  const tables = asArray(visualData?.logical_tables);



  const sourceTables =

    tables.length > 0 ? tables : categories.table;



  return removeDuplicateTables(sourceTables);

}, [visualData, categories.table]);



  const tableAssignments = useMemo(

    () => buildTableAssignments(documentTree, logicalTables),

    [documentTree, logicalTables]

  );



  const diagramItems = useMemo(() => {

    const results = [];



    asArray(visualData?.pages).forEach((pageData) => {

      const pageNumber = Number(pageData?.page_number || 0);



      asArray(pageData?.regions).forEach((region) => {

        const regionType = String(

          region?.region_type || region?.type || ""

        ).toLowerCase();



        if (

          regionType.includes("table") ||

          region?.index_type === "table"

        ) {

          return;

        }



        results.push({

          ...region,

          page_number: region?.page_number || pageNumber,

          record_type: "visual_region",

        });

      });



      asArray(pageData?.embedded_images).forEach((image) => {

        results.push({

          ...image,

          page_number: image?.page_number || pageNumber,

          record_type: "embedded_image",

        });

      });

    });



    return results.length > 0 ? results : categories.diagram;

  }, [visualData, categories.diagram]);



  const toggleNode = useCallback((nodeId) => {

    setExpandedNodes((current) => ({

      ...current,

      [nodeId]: !(current[nodeId] ?? true),

    }));

  }, []);



  const selectTreeNode = useCallback((node, nodeId) => {

    const targetPage = getPageNumber(node) || getPageNumbers(node)[0] || null;

    if (documentId && targetPage) {
      const pdfUrl = `${API_BASE_URL}/documents/${encodeURIComponent(documentId)}/pdf#page=${targetPage}`;
      window.open(pdfUrl, "_blank", "noopener,noreferrer");
    }

    setSelectedNode(node);

    setSelectedNodeId(nodeId);

    setSelectedIndexId(null);



    if (node?.__groupedTable) {

      setSelectedMarkdown("");

    } else {

      setSelectedMarkdown(getNodeContent(node));

    }



    setMarkdownError("");

    setMarkdownLoading(false);

  }, [documentId]);



  const selectIndexRecord = useCallback(

    async (record, category) => {

      const indexId = getRecordId(record);



      setSelectedNode(null);

      setSelectedNodeId(null);

      setSelectedIndexId(indexId || null);

      setSelectedMarkdown("");

      setMarkdownError("");



      if (!indexId) {

        setMarkdownError("This record does not have a stored index ID.");

        return;

      }



      setMarkdownLoading(true);



      try {

        const result = await getIndexMarkdown(

          documentId,

          category,

          indexId

        );



        setSelectedMarkdown(getMarkdownText(result));

      } catch (err) {

        setMarkdownError(

          err?.message || "Unable to load stored content for this record."

        );

      } finally {

        setMarkdownLoading(false);

      }

    },

    [documentId]

  );



  const getDiagramImageUrl = (item) => {

    if (

      item?.record_type === "embedded_image" ||

      item?.image_index !== undefined

    ) {

      return getEmbeddedImage(documentId, getPageNumber(item), item);

    }



    return getRegionImage(documentId, item);

  };



  if (loading) {

    return (

      <div className="document-content-viewer">

        <div className="content-viewer-state">

          <LoaderCircle className="spin" size={28} />

          <span>Loading document workspace...</span>

        </div>

      </div>

    );

  }



  return (

    <div className="document-content-viewer">

      <header className="content-viewer-header">

        <button

          type="button"

          className="content-back-button"

          onClick={onBack}

        >

          <ArrowLeft size={18} />

          Back

        </button>



        <div className="content-viewer-heading">

          <div className="content-viewer-title-icon">

            <FileText size={20} />

          </div>



          <div>

            <h1>

              {indexData?.document_title ||

                document?.filename ||

                "Document Viewer"}

            </h1>



            <p>

              {totalPages} {totalPages === 1 ? "page" : "pages"}

              {indexData?.total_index_records !== undefined

                ? ` · ${indexData.total_index_records} index records`

                : ""}

            </p>

          </div>

        </div>

      </header>



      <nav className="content-viewer-tabs">

        <button

          type="button"

          className={activeTab === "index" ? "active" : ""}

          onClick={() => setActiveTab("index")}

        >

          <FileText size={17} />

          Index Tree

        </button>



        <button

          type="button"

          className={activeTab === "tables" ? "active" : ""}

          onClick={() => setActiveTab("tables")}

        >

          <Table2 size={17} />

          Tables

          <span className="content-tab-count">{logicalTables.length}</span>

        </button>



        <button

          type="button"

          className={activeTab === "diagrams" ? "active" : ""}

          onClick={() => setActiveTab("diagrams")}

        >

          <ImageIcon size={17} />

          Diagrams & Images

          <span className="content-tab-count">{diagramItems.length}</span>

        </button>

      </nav>



      {error && (

        <div className="content-viewer-error">

          <AlertCircle size={17} />

          {error}

        </div>

      )}



      {activeTab === "index" && (

        <div className="content-index-workspace">

          <section className="content-index-panel content-index-panel-full">

            <div className="content-panel-header">

              <div>

                <h2>Document Index Structure</h2>

                <span>

                  {indexData?.total_index_records || 0} stored records

                </span>

              </div>



              <Code size={18} />

            </div>



            <div className="content-index-tree">

              {documentTree ? (

                <>

                  <DocumentTreeNode

                    node={documentTree}

                    path="document-root"

                    depth={0}

                    expandedNodes={expandedNodes}

                    onToggle={toggleNode}

                    onSelect={selectTreeNode}

                    selectedNodeId={selectedNodeId}

                    tableAssignments={tableAssignments}

                  />



                  {asArray(tableAssignments.get("unassigned")).length > 0 && (

                    <section className="index-tree-group">

                      <h3 className="index-tree-group-heading">

                        <Table2 size={17} />

                        Unassigned Tables

                      </h3>



                      {asArray(tableAssignments.get("unassigned")).map(

                        (table, index) => {

                          const tableNode = {

                            ...table,

                            node_type: "grouped_table",

                            title: getRecordTitle(table, `Table ${index + 1}`),

                            __groupedTable: true,

                          };



                          const tableId = getNodeStableId(

                            tableNode,

                            `unassigned-table-${index}`

                          );



                          return (

                            <button

                              type="button"

                              className={`index-tree-record ${

                                selectedNodeId === tableId ? "selected" : ""

                              }`}

                              key={tableId}

                              onClick={() => selectTreeNode(tableNode, tableId)}

                            >

                              <span className="index-tree-record-title">

                                {getNodeTitle(tableNode)}

                              </span>



                              <span className="index-tree-record-meta">

                                {formatPageRange(tableNode)}

                                {formatBlockRange(tableNode)

                                  ? ` · ${formatBlockRange(tableNode)}`

                                  : ""}

                              </span>

                            </button>

                          );

                        }

                      )}

                    </section>

                  )}

                </>

              ) : (

                <>

                  <p className="index-tree-empty">

                    The hierarchical document tree is not available.

                  </p>



                  <p className="index-tree-empty">

                    Existing categorized index records are shown below.

                  </p>



                  {[

                    {

                      title: "Text Index",

                      category: "text",

                      icon: FileText,

                      records: categories.text,

                    },

                    {

                      title: "Table Index",

                      category: "table",

                      icon: Table2,

                      records: categories.table,

                    },

                    {

                      title: "Diagram / Image Index",

                      category: "diagram",

                      icon: ImageIcon,

                      records: categories.diagram,

                    },

                  ].map((group) => (

                    <section className="index-tree-group" key={group.category}>

                      <h3 className="index-tree-group-heading">

                        <group.icon size={17} />

                        {group.title}

                      </h3>



                      {group.records.map((record, index) => {

                        const id =

                          getRecordId(record) || `${group.category}-${index}`;



                        return (

                          <button

                            type="button"

                            className={`index-tree-record ${

                              selectedIndexId === id ? "selected" : ""

                            }`}

                            key={id}

                            onClick={() =>

                              selectIndexRecord(record, group.category)

                            }

                          >

                            <span className="index-tree-record-title">

                              {getRecordTitle(record)}

                            </span>



                            <span className="index-tree-record-meta">

                              {getPageNumber(record)

                                ? `Page ${getPageNumber(record)}`

                                : "Page not specified"}

                            </span>

                          </button>

                        );

                      })}

                    </section>

                  ))}

                </>

              )}

            </div>





          </section>

        </div>

      )}



      {activeTab === "tables" && (

        <section className="content-section">

          <div className="content-section-heading">

            <div>

              <h2>Extracted Tables</h2>

              <p>Structured tables and their page-level segments.</p>

            </div>



            <span className="content-section-count">

              {logicalTables.length}

            </span>

          </div>



          {logicalTables.length === 0 ? (

            <div className="content-empty-state">

              <Table2 size={30} />

              <h3>No tables found</h3>

              <p>No logical tables were extracted from this document.</p>

            </div>

          ) : (

            <div className="content-table-list">

              {logicalTables.map((table, index) => (

                <TableCard

                  key={getRecordId(table) || table.table_id || index}

                  table={table}

                />

              ))}

            </div>

          )}

        </section>

      )}



      {activeTab === "diagrams" && (

        <section className="content-section">

          <div className="content-section-heading">

            <div>

              <h2>Diagrams & Images</h2>

              <p>

                Visual regions, embedded images, descriptions and OCR text.

              </p>

            </div>



            <span className="content-section-count">

              {diagramItems.length}

            </span>

          </div>



          {diagramItems.length === 0 ? (

            <div className="content-empty-state">

              <ImageIcon size={30} />

              <h3>No diagrams or images found</h3>

              <p>No visual content was extracted from this document.</p>

            </div>

          ) : (

            <div className="content-visual-grid">

              {diagramItems.map((item, index) => (

                <VisualCard

                  key={

                    getRecordId(item) ||

                    item.region_id ||

                    item.image_id ||

                    index

                  }

                  item={item}

                  imageUrl={getDiagramImageUrl(item)}

                  type={

                    item?.record_type === "embedded_image"

                      ? "image"

                      : "diagram"

                  }

                />

              ))}

            </div>

          )}

        </section>

      )}

    </div>

  );

}
