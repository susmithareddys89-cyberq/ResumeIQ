"""PDF text extraction using pdfplumber."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path

import pdfplumber

from backend.text_preprocessor import preprocess_text


class PDFExtractionError(Exception):
    """Raised when a PDF is invalid, corrupted, or has no extractable text."""


def extract_text_from_pdf(source: bytes | BytesIO | str | Path) -> str:
    """Extract and normalize text from every page of a PDF.

    Args:
        source: Raw PDF bytes, a file-like object, or a path to a PDF file.

    Returns:
        Cleaned, normalized text from all pages.

    Raises:
        PDFExtractionError: If the PDF cannot be opened or has no selectable text.
    """
    if isinstance(source, (bytes, bytearray)):
        stream: object = BytesIO(source)
    else:
        stream = source

    try:
        with pdfplumber.open(stream) as pdf:
            if not pdf.pages:
                raise PDFExtractionError("This PDF has no pages.")
            raw_text = "\n".join((page.extract_text() or "") for page in pdf.pages)
    except PDFExtractionError:
        raise
    except Exception as exc:
        raise PDFExtractionError(
            "Invalid or corrupted PDF file. Please upload a valid, unencrypted PDF."
        ) from exc

    cleaned = preprocess_text(raw_text)
    if not cleaned:
        raise PDFExtractionError(
            "No selectable text found in this PDF. It appears to be a scanned "
            "image or screenshot; please upload a text-based PDF."
        )
    return cleaned


def validate_pdf_upload(filename: str, content_type: str | None) -> None:
    """Validate that an uploaded file is named and typed as a PDF."""
    if not filename.lower().endswith(".pdf"):
        raise PDFExtractionError("Only PDF files are accepted (.pdf).")
    if content_type and content_type not in ("application/pdf", "application/octet-stream"):
        raise PDFExtractionError(f"Unsupported file type: {content_type}. Please upload a PDF.")
