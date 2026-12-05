import os
import re

import docx
import pdfplumber

TEXT_EXTENSIONS = {".txt", ".md", ".csv", ".json"}
BINARY_SIGNATURES = (
    b"\xd0\xcf\x11\xe0",  # Legacy .doc OLE
    b"\x89PNG",           # PNG image
    b"\xff\xd8\xff",      # JPEG image
    b"GIF8",              # GIF image
    b"BM",                # BMP image
    b"PK\x03\x04",        # ZIP / Office container
)


def clean_extracted_text(text: str) -> str:
    """Normalize control chars and excessive blank lines while preserving section line breaks."""
    if not text:
        return ""

    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    normalized = normalized.replace("\x00", "")
    # Remove non-printable ASCII control characters except tab and newline
    normalized = re.sub(r"[\x01-\x08\x0b\x0c\x0e-\x1f\x7f]", "", normalized)

    cleaned_lines = []
    for line in normalized.split("\n"):
        collapsed = re.sub(r"[ \t]+", " ", line).strip()
        cleaned_lines.append(collapsed)

    joined = "\n".join(cleaned_lines)
    joined = re.sub(r"\n{3,}", "\n\n", joined)
    return joined.strip()


def _read_raw_bytes(uploaded_file) -> bytes:
    if isinstance(uploaded_file, (str, os.PathLike)):
        with open(uploaded_file, "rb") as f:
            return f.read()
    data = uploaded_file.read()
    if isinstance(data, str):
        return data.encode("utf-8")
    return data


def _decode_text_bytes(raw_bytes: bytes) -> str:
    try:
        return raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError:
        return raw_bytes.decode("latin-1", errors="replace")


def _extract_pdf(uploaded_file) -> str:
    text_parts = []
    try:
        with pdfplumber.open(uploaded_file) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    text_parts.append(page_text)
    except Exception as exc:
        raise ValueError(f"Failed to read PDF resume: {exc}") from exc

    cleaned = clean_extracted_text("\n".join(text_parts))
    if not cleaned:
        raise ValueError(
            "This PDF appears to be image-based or empty. Please upload a text-based PDF, DOCX, TXT, or paste your resume text directly."
        )
    return cleaned


def _extract_docx(uploaded_file) -> str:
    try:
        document = docx.Document(uploaded_file)
    except Exception as exc:
        raise ValueError(f"Failed to read DOCX resume: {exc}") from exc

    parts = []
    for para in document.paragraphs:
        para_text = para.text.strip()
        if para_text:
            parts.append(para_text)

    for table in document.tables:
        for row in table.rows:
            row_cells = []
            prev_text = None
            for cell in row.cells:
                cell_text = clean_extracted_text(cell.text)
                if cell_text and cell_text != prev_text:
                    row_cells.append(cell_text)
                prev_text = cell_text
            if row_cells:
                parts.append(" | ".join(row_cells))

    cleaned = clean_extracted_text("\n".join(parts))
    if not cleaned:
        raise ValueError(
            "This DOCX file appears to be empty. Please upload a populated file or paste your resume text directly."
        )
    return cleaned


def _extract_plain_text(uploaded_file) -> str:
    try:
        raw_bytes = _read_raw_bytes(uploaded_file)
    except Exception as exc:
        raise ValueError(f"Failed to read text file: {exc}") from exc

    cleaned = clean_extracted_text(_decode_text_bytes(raw_bytes))
    if not cleaned:
        raise ValueError(
            "The uploaded text file is empty. Please upload a populated file or paste your resume text directly."
        )
    return cleaned


def _extract_fallback_or_reject(uploaded_file, ext: str) -> str:
    supported_msg = (
        f"Unsupported file format '{ext or 'unknown'}'. Supported formats: .pdf, .docx, .txt, .md "
        "(plus .csv/.json). Please convert the file or use the Paste Text option."
    )
    try:
        raw_bytes = _read_raw_bytes(uploaded_file)
    except Exception as exc:
        raise ValueError(supported_msg) from exc

    if not raw_bytes or any(raw_bytes.startswith(sig) for sig in BINARY_SIGNATURES):
        raise ValueError(supported_msg)

    # Reject RTF binary/markup or non-UTF8 files cleanly
    if ext == ".rtf" or raw_bytes.lstrip().startswith(b"{\\rtf"):
        raise ValueError(supported_msg)

    try:
        decoded = raw_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(supported_msg) from exc

    # Reject binary blobs disguised with unknown extension
    non_printable = sum(1 for ch in decoded[:1000] if ord(ch) < 32 and ch not in "\n\r\t")
    if non_printable > 0:
        raise ValueError(supported_msg)

    cleaned = clean_extracted_text(decoded)
    if not cleaned:
        raise ValueError(supported_msg)
    return cleaned


def extract_resume_text(uploaded_file) -> str:
    """Extract and clean text from PDF, DOCX, TXT, MD, CSV, or JSON resumes."""
    if uploaded_file is None:
        raise ValueError("No resume file provided.")

    if isinstance(uploaded_file, (str, os.PathLike)):
        filename = os.fspath(uploaded_file)
    else:
        filename = getattr(uploaded_file, "name", "") or ""

    ext = os.path.splitext(filename.lower())[1]

    try:
        if hasattr(uploaded_file, "seek"):
            uploaded_file.seek(0)

        if ext == ".pdf":
            return _extract_pdf(uploaded_file)
        if ext == ".docx":
            return _extract_docx(uploaded_file)
        if ext in TEXT_EXTENSIONS:
            return _extract_plain_text(uploaded_file)
        return _extract_fallback_or_reject(uploaded_file, ext)
    finally:
        if hasattr(uploaded_file, "seek"):
            try:
                uploaded_file.seek(0)
            except Exception:
                pass
