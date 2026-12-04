
const API_BASE_URL = (
  import.meta.env.VITE_API_BASE_URL || "http://127.0.0.1:8000"
).replace(/\/+$/, "");

// =========================================================
// RESPONSE HANDLER
// =========================================================

async function handleResponse(response) {
  const contentType = response.headers.get("content-type") || "";

  let result = {};

  if (contentType.includes("application/json")) {
    result = await response.json().catch(() => ({}));
  } else {
    const text = await response.text().catch(() => "");
    result = text ? { detail: text } : {};
  }

  if (!response.ok) {
    const errorMessage =
      result?.detail ||
      result?.message ||
      `Request failed (${response.status}).`;

    throw new Error(
      typeof errorMessage === "string"
        ? errorMessage
        : JSON.stringify(errorMessage)
    );
  }

  return result;
}

// =========================================================
// URL HELPERS
// =========================================================

function getDocumentEndpoint(documentId, endpoint = "") {
  if (!documentId) {
    throw new Error("Document ID is required.");
  }

  const encodedDocumentId = encodeURIComponent(
    String(documentId)
  );

  const normalizedEndpoint = endpoint
    ? endpoint.replace(/^\/+/, "")
    : "";

  return (
    `${API_BASE_URL}/documents/${encodedDocumentId}` +
    (normalizedEndpoint ? `/${normalizedEndpoint}` : "")
  );
}

// =========================================================
// UPLOAD DOCUMENT
// =========================================================

export async function uploadDocument(file) {
  if (!file) {
    throw new Error("Please select a document to upload.");
  }

  const formData = new FormData();
  formData.append("file", file);

  const response = await fetch(
    `${API_BASE_URL}/documents/upload`,
    {
      method: "POST",
      body: formData,
    }
  );

  return handleResponse(response);
}

// =========================================================
// DOCUMENT QUERY
// =========================================================

export async function queryDocument({
  question,
  documentId,
  topK = 3,
}) {
  if (!question?.trim()) {
    throw new Error("Please enter a question.");
  }

  const response = await fetch(
    `${API_BASE_URL}/documents/query`,
    {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify({
        question: question.trim(),
        document_id: documentId || null,
        top_k: topK,
      }),
    }
  );

  return handleResponse(response);
}

// =========================================================
// INDEX STRUCTURE
// =========================================================

export async function getDocumentIndexStructure(documentId) {
  const response = await fetch(
    getDocumentEndpoint(documentId, "index-structure")
  );

  return handleResponse(response);
}

export async function getIndexMarkdown(
  documentId,
  category,
  indexId
) {
  if (!category || !indexId) {
    throw new Error(
      "Index category and record ID are required."
    );
  }

  const encodedCategory = encodeURIComponent(category);
  const encodedIndexId = encodeURIComponent(indexId);

  const response = await fetch(
    getDocumentEndpoint(
      documentId,
      `index-structure/${encodedCategory}/${encodedIndexId}/markdown`
    )
  );

  return handleResponse(response);
}

// =========================================================
// FORMATTED DOCUMENT
// =========================================================

export async function getFormattedDocument(documentId) {
  const response = await fetch(
    getDocumentEndpoint(documentId, "formatted")
  );

  return handleResponse(response);
}

// =========================================================
// VISUAL EXTRACTIONS
// =========================================================

export async function getVisualExtractions(documentId) {
  const response = await fetch(
    getDocumentEndpoint(documentId, "visual-extractions")
  );

  return handleResponse(response);
}

// =========================================================
// CROPPED VISUAL REGION IMAGE
//
// Backend endpoint:
// GET /documents/{document_id}/visual-extractions/images/
//     {page_number}/{region_id}
//
// Returns the actual cropped PNG image.
// =========================================================

export function getVisualRegionImageUrl(
  documentId,
  pageNumber,
  regionId
) {
  if (
    !documentId ||
    pageNumber === undefined ||
    pageNumber === null ||
    !regionId
  ) {
    throw new Error(
      "Document ID, page number and region ID are required."
    );
  }

  const encodedPage = encodeURIComponent(
    String(pageNumber)
  );

  const encodedRegion = encodeURIComponent(
    String(regionId)
  );

  return (
    `${getDocumentEndpoint(
      documentId,
      "visual-extractions/images"
    )}/${encodedPage}/${encodedRegion}`
  );
}

// =========================================================
// EMBEDDED PDF IMAGE
//
// Backend endpoint:
// GET /documents/{document_id}/visual-extractions/
//     embedded-images/{page_number}/{image_index}
// =========================================================

export function getEmbeddedImageUrl(
  documentId,
  pageNumber,
  imageIndex
) {
  if (
    !documentId ||
    pageNumber === undefined ||
    pageNumber === null ||
    imageIndex === undefined ||
    imageIndex === null
  ) {
    throw new Error(
      "Document ID, page number and image index are required."
    );
  }

  const encodedPage = encodeURIComponent(
    String(pageNumber)
  );

  const encodedIndex = encodeURIComponent(
    String(imageIndex)
  );

  return (
    `${getDocumentEndpoint(
      documentId,
      "visual-extractions/embedded-images"
    )}/${encodedPage}/${encodedIndex}`
  );
}

// =========================================================
// PDF PREVIEW
// =========================================================

export function getDocumentPdfUrl(documentId) {
  return getDocumentEndpoint(documentId, "pdf");
}

// =========================================================
// LOAD DOCUMENT ANALYSER DATA
// =========================================================

export async function getDocumentAnalyserData(documentId) {
  if (!documentId) {
    throw new Error("Document ID is required.");
  }

  const [
    formattedDocument,
    visualExtractions,
  ] = await Promise.all([
    getFormattedDocument(documentId),
    getVisualExtractions(documentId),
  ]);

  return {
    formattedDocument,
    visualExtractions,
  };
}
