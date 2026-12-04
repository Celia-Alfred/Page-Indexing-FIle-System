
import { useState } from "react";

import {
  Database,
  FileText,
  MessageSquare,
  ScanSearch,
  ChevronLeft,
  ChevronRight,
} from "lucide-react";

export default function Sidebar({
  activePage = "documents",
  setActivePage = () => {},
  documents = [],
  selectedDocument = null,
  openChat = () => {},
}) {
  const [isCollapsed, setIsCollapsed] = useState(false);

  const safeDocuments = Array.isArray(documents)
    ? documents
    : [];

  const getDocumentId = (doc) =>
    doc.document_id || doc.id || doc._id?.$oid || doc._id;

  const getDocumentName = (doc) =>
    doc.filename ||
    doc.file_name ||
    doc.name ||
    "Untitled document";

  const handleOpenChat = (doc) => {
    const documentId = getDocumentId(doc);

    if (typeof openChat === "function") {
      openChat(documentId);
    }

    if (typeof setActivePage === "function") {
      setActivePage("chat");
    }
  };

  const handleOpenAnalyser = () => {
    if (typeof setActivePage === "function") {
      setActivePage("analyser");
    }
  };

  const toggleSidebar = () => {
    setIsCollapsed((prev) => !prev);
  };

  return (
    <aside
      className={`sidebar ${
        isCollapsed ? "sidebar-collapsed" : ""
      }`}
      style={{
        width: isCollapsed ? "76px" : "260px",
        minWidth: isCollapsed ? "76px" : "260px",
        flex: `0 0 ${isCollapsed ? "76px" : "260px"}`,
        transition:
          "width 250ms ease, min-width 250ms ease, flex-basis 250ms ease",
        overflow: "hidden",
        position: "relative",
      }}
    >
      {/* BRAND */}

      <div
        className="brand"
        style={{
          display: "flex",
          alignItems: "center",
          justifyContent: isCollapsed
            ? "center"
            : "space-between",
          gap: "10px",
        }}
      >
        <div
          className="brand-content"
          style={{
            display: "flex",
            alignItems: "center",
            gap: "10px",
            minWidth: 0,
          }}
        >
          <div className="brand-icon">
            <Database size={22} />
          </div>

          {!isCollapsed && (
            <div>
              <h1>PageIndex</h1>
              <span>Document intelligence</span>
            </div>
          )}
        </div>

        {/* COLLAPSE / EXPAND BUTTON */}

        <button
          type="button"
          className="sidebar-toggle"
          onClick={toggleSidebar}
          title={
            isCollapsed
              ? "Expand sidebar"
              : "Collapse sidebar"
          }
          aria-label={
            isCollapsed
              ? "Expand sidebar"
              : "Collapse sidebar"
          }
          aria-expanded={!isCollapsed}
          style={{
            display: "flex",
            alignItems: "center",
            justifyContent: "center",
            flexShrink: 0,
            width: "28px",
            height: "28px",
            border: "none",
            borderRadius: "6px",
            background: "transparent",
            cursor: "pointer",
          }}
        >
          {isCollapsed ? (
            <ChevronRight size={19} />
          ) : (
            <ChevronLeft size={19} />
          )}
        </button>
      </div>

      {/* WORKSPACE LABEL */}

      {!isCollapsed && (
        <div className="sidebar-label">
          WORKSPACE
        </div>
      )}

      {/* MY DOCUMENTS */}

      <button
        className={`nav-item ${
          activePage === "documents" ? "active" : ""
        }`}
        type="button"
        onClick={() => setActivePage("documents")}
        title={isCollapsed ? "My documents" : undefined}
        aria-label="My documents"
        style={{
          justifyContent: isCollapsed
            ? "center"
            : "flex-start",
        }}
      >
        <FileText size={18} />

        {!isCollapsed && (
          <>
            <span>My documents</span>

            <span className="nav-count">
              {safeDocuments.length}
            </span>
          </>
        )}
      </button>

      {/* ASK DOCUMENTS */}

      <button
        className={`nav-item ${
          activePage === "chat" ? "active" : ""
        }`}
        type="button"
        onClick={() => setActivePage("chat")}
        title={isCollapsed ? "Ask documents" : undefined}
        aria-label="Ask documents"
        style={{
          justifyContent: isCollapsed
            ? "center"
            : "flex-start",
        }}
      >
        <MessageSquare size={18} />

        {!isCollapsed && (
          <span>Ask documents</span>
        )}
      </button>

      {/* DOCUMENT ANALYSER */}

      <button
        className={`nav-item ${
          activePage === "analyser" ? "active" : ""
        }`}
        type="button"
        onClick={handleOpenAnalyser}
        title={
          isCollapsed
            ? "Document Analyser"
            : undefined
        }
        aria-label="Document Analyser"
        style={{
          justifyContent: isCollapsed
            ? "center"
            : "flex-start",
        }}
      >
        <ScanSearch size={18} />

        {!isCollapsed && (
          <span>Document Analyser</span>
        )}
      </button>

      {/* DIVIDER */}

      <div className="sidebar-divider" />

      {/* DOCUMENT LIBRARY */}

      {!isCollapsed && (
        <div className="sidebar-label">
          YOUR LIBRARY
        </div>
      )}

      <div className="sidebar-documents">
        {safeDocuments.length === 0 ? (
          !isCollapsed && (
            <p className="empty-library">
              Your uploaded PDFs will appear here.
            </p>
          )
        ) : (
          safeDocuments.map((doc, index) => {
            const documentId = getDocumentId(doc);

            const documentName =
              getDocumentName(doc);

            return (
              <button
                type="button"
                key={
                  documentId ||
                  `${documentName}-${index}`
                }
                className={`library-item ${
                  String(selectedDocument) ===
                  String(documentId)
                    ? "selected"
                    : ""
                }`}
                onClick={() => handleOpenChat(doc)}
                title={documentName}
                aria-label={documentName}
                style={{
                  justifyContent: isCollapsed
                    ? "center"
                    : "flex-start",
                }}
              >
                <FileText size={17} />

                {!isCollapsed && (
                  <span>{documentName}</span>
                )}
              </button>
            );
          })
        )}
      </div>

      {/* FOOTER */}

      <div
        className="sidebar-footer"
        title={
          isCollapsed
            ? "Vectorless retrieval"
            : undefined
        }
        style={{
          justifyContent: isCollapsed
            ? "center"
            : "flex-start",
        }}
      >
        <span className="status-dot" />

        {!isCollapsed && (
          <span>Vectorless retrieval</span>
        )}
      </div>
    </aside>
  );
}
