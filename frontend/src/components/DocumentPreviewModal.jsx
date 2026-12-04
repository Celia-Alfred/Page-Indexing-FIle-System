
import { useEffect, useMemo, useState } from "react";
import {
  X,
  FileText,
  LoaderCircle,
  AlertCircle,
  ExternalLink,
} from "lucide-react";

import { getDocumentPdfUrl } from "../services/api";
import "./DocumentPreviewModal.css";

function DocumentPreviewModal({ document, onClose }) {
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  const documentId = document?.document_id || document?.id;

  const pdfUrl = useMemo(() => {
    if (!documentId) return "";

    try {
      return getDocumentPdfUrl(documentId);
    } catch (err) {
      return "";
    }
  }, [documentId]);

  useEffect(() => {
    setLoading(true);
    setError("");

    if (!documentId || !pdfUrl) {
      setError("Document PDF URL could not be created.");
      setLoading(false);
    }
  }, [documentId, pdfUrl]);

  useEffect(() => {
    function handleEscape(event) {
      if (event.key === "Escape") {
        onClose();
      }
    }

    window.addEventListener("keydown", handleEscape);

    return () => {
      window.removeEventListener("keydown", handleEscape);
    };
  }, [onClose]);

  const handlePdfLoad = () => {
    setLoading(false);
    setError("");
  };

  const handlePdfError = () => {
    setLoading(false);
    setError("Unable to load the original PDF. Please check the backend or try again.");
  };

  return (
    <div
      className="document-preview-overlay"
      onClick={onClose}
    >
      <div
        className="document-preview-modal"
        role="dialog"
        aria-modal="true"
        aria-label="Original PDF preview"
        onClick={(event) => event.stopPropagation()}
      >
        <header className="preview-header">
          <div className="preview-header-left">
            <div className="preview-file-icon">
              <FileText size={21} />
            </div>

            <div className="preview-title-container">
              <h2>
                {document?.filename ||
                  document?.file_name ||
                  "Original PDF"}
              </h2>

              <p>Original uploaded document</p>
            </div>
          </div>

          <div className="preview-header-actions">
            {pdfUrl && (
              <a
                href={pdfUrl}
                target="_blank"
                rel="noopener noreferrer"
                className="preview-open-button"
                title="Open PDF in a new tab"
              >
                <ExternalLink size={17} />
                <span>Open in new tab</span>
              </a>
            )}

            <button
              type="button"
              className="preview-close-button"
              onClick={onClose}
              aria-label="Close preview"
            >
              <X size={21} />
            </button>
          </div>
        </header>

        <div className="preview-pdf-container">
          {loading && !error && (
            <div className="preview-pdf-loading">
              <LoaderCircle
                className="preview-spinner"
                size={36}
              />
              <h3>Loading original PDF</h3>
              <p>Please wait while your document opens.</p>
            </div>
          )}

          {error ? (
            <div className="preview-pdf-error">
              <AlertCircle size={38} />
              <h3>Unable to open PDF</h3>
              <p>{error}</p>

              {pdfUrl && (
                <a
                  href={pdfUrl}
                  target="_blank"
                  rel="noopener noreferrer"
                  className="preview-retry-button"
                >
                  Open PDF separately
                </a>
              )}
            </div>
          ) : (
            <iframe
              key={pdfUrl}
              src={pdfUrl}
              title="Original PDF viewer"
              className="original-pdf-frame"
              onLoad={handlePdfLoad}
              onError={handlePdfError}
            />
          )}
        </div>
      </div>
    </div>
  );
}

export default DocumentPreviewModal;
