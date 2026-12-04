
import { useState } from "react";

import Sidebar from "./components/Sidebar";
import DocumentsPage from "./components/DocumentsPage";
import ChatPage from "./components/ChatPage";
import DocumentPreviewModal from "./components/DocumentPreviewModal";
import DocumentContentViewer from "./components/DocumentContentViewer";
import DocumentAnalyserPage from "./components/DocumentAnalyserPage";

import "./App.css";

function App() {
  const [activePage, setActivePage] = useState("documents");

  const [documents, setDocuments] = useState([]);

  const [selectedDocument, setSelectedDocument] = useState(null);

  const [previewDocument, setPreviewDocument] = useState(null);

  const [contentDocument, setContentDocument] = useState(null);

  const [messages, setMessages] = useState([]);

 
  const [isSidebarCollapsed, setIsSidebarCollapsed] = useState(false);

  const handleSidebarToggle = () => {
    setIsSidebarCollapsed((prev) => !prev);
  };



  const getDocumentId = (doc) => {
    if (!doc) return null;

    if (typeof doc === "string") {
      return doc;
    }

    const id =
      doc.document_id ||
      doc.id ||
      doc._id;

    return typeof id === "string"
      ? id
      : id?.$oid || null;
  };

  const selectedDocumentId = getDocumentId(selectedDocument);

  const selectedDoc =
    documents.find(
      (doc) =>
        String(getDocumentId(doc)) ===
        String(selectedDocumentId)
    ) || null;

 

  const handleSetActivePage = (page) => {
    setContentDocument(null);
    setPreviewDocument(null);
    setActivePage(page);
  };

  const handleOpenChat = (documentId) => {
    const normalizedId = getDocumentId(documentId);

    setContentDocument(null);
    setPreviewDocument(null);

    if (normalizedId) {
      setSelectedDocument(String(normalizedId));
    } else {
      setSelectedDocument(null);
    }

    setActivePage("chat");
  };

  

  const handlePreviewDocument = (document) => {
    if (!document) return;

    const documentId = getDocumentId(document);

    if (!documentId) {
      console.error(
        "Cannot preview document: document ID is missing."
      );
      return;
    }

    setContentDocument(null);

    setPreviewDocument({
      document_id: String(documentId),
      filename:
        document.filename ||
        document.file_name ||
        document.name ||
        "Untitled document",
    });
  };

 

  const handleViewContent = (document) => {
    if (!document) return;

    const documentId = getDocumentId(document);

    if (!documentId) {
      console.error(
        "Cannot view document content: document ID is missing."
      );
      return;
    }

    const normalizedId = String(documentId);

    setPreviewDocument(null);
    setSelectedDocument(normalizedId);

    setContentDocument({
      document_id: normalizedId,
      filename:
        document.filename ||
        document.file_name ||
        document.name ||
        "Untitled document",
    });
  };



  const handleCloseContent = () => {
    setContentDocument(null);
  };

  const handleClosePreview = () => {
    setPreviewDocument(null);
  };



  const getPageTitle = () => {
    if (contentDocument) {
      return "Document Indexing Inspector";
    }

    switch (activePage) {
      case "documents":
        return "Documents";

      case "chat":
        return "AI Chat";

      case "analyser":
        return "Document Analyser";

      default:
        return "PageIndex Workspace";
    }
  };



  return (
    <div
      className={`app-shell ${
        isSidebarCollapsed ? "sidebar-is-collapsed" : ""
      }`}
    >
      {/* SIDEBAR */}

      <Sidebar
        activePage={activePage}
        setActivePage={handleSetActivePage}
        documents={documents}
        selectedDocument={selectedDocumentId}
        openChat={handleOpenChat}
        isCollapsed={isSidebarCollapsed}
        onToggleCollapse={handleSidebarToggle}
      />

      {/* MAIN CONTENT */}

      <main
        className={`main-content ${
          isSidebarCollapsed
            ? "main-content-expanded"
            : ""
        }`}
      >
        {/* TOPBAR */}

        <header className="topbar">
          <div>
            <p className="breadcrumb">
              Workspace / PageIndex
            </p>

            <h2>{getPageTitle()}</h2>
          </div>

          <div className="system-status">
            <span className="status-dot" />
            PageIndex Workspace
          </div>
        </header>

        {/* DOCUMENT CONTENT VIEWER */}

        {contentDocument ? (
          <DocumentContentViewer
            document={contentDocument}
            onBack={handleCloseContent}
          />
        ) : activePage === "documents" ? (
          <DocumentsPage
            documents={documents}
            setDocuments={setDocuments}
            setActivePage={handleSetActivePage}
            setSelectedDocument={setSelectedDocument}
            setPreviewDocument={handlePreviewDocument}
            onViewContent={handleViewContent}
          />
        ) : activePage === "analyser" ? (
          <DocumentAnalyserPage
            documents={documents}
            setDocuments={setDocuments}
            selectedDocument={selectedDocumentId}
            setSelectedDocument={setSelectedDocument}
            onPreviewDocument={handlePreviewDocument}
          />
        ) : (
          <ChatPage
            documents={documents}
            selectedDocument={selectedDocumentId}
            selectedDoc={selectedDoc}
            setSelectedDocument={setSelectedDocument}
            messages={messages}
            setMessages={setMessages}
            setActivePage={handleSetActivePage}
          />
        )}

        {/* FOOTER */}

        <footer className="app-footer">
          PageIndex · Intelligent Document Indexing
        </footer>
      </main>

      {/* ORIGINAL PDF PREVIEW MODAL */}

      {previewDocument && (
        <DocumentPreviewModal
          document={previewDocument}
          onClose={handleClosePreview}
        />
      )}
    </div>
  );
}

export default App;
