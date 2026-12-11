"""Defensive PDF text extraction for uploaded resumes."""
from io import BytesIO
from pypdf import PdfReader

MAX_PDF_BYTES = 5 * 1024 * 1024
MAX_PDF_PAGES = 25
MAX_EXTRACTED_CHARS = 100_000


def _normalize_extracted_text(text):
    if not text:
        return ""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [line.strip() for line in text.split("\n")]
    normalized_lines = []
    previous_empty = False
    for line in lines:
        if not line:
            if not previous_empty:
                normalized_lines.append("")
            previous_empty = True
        else:
            previous_empty = False
            normalized_lines.append(line)
    return "\n".join(normalized_lines).strip()


def validate_pdf_bytes(pdf_bytes, max_bytes=MAX_PDF_BYTES):
    """Validate upload bytes before parsing; returns immutable bytes."""
    if not isinstance(pdf_bytes, (bytes, bytearray)) or not pdf_bytes:
        raise ValueError("The uploaded file is empty or invalid.")
    if len(pdf_bytes) > max_bytes:
        raise ValueError("Resume PDF exceeds the 5 MB upload limit.")
    if not bytes(pdf_bytes).startswith(b"%PDF-"):
        raise ValueError("The uploaded file is not a valid PDF document.")
    return bytes(pdf_bytes)


def extract_text_from_pdf(pdf_file):
    """Extract text with size, encryption, page-count and output limits."""
    if pdf_file is None:
        raise ValueError("No PDF file was provided.")

    if isinstance(pdf_file, (bytes, bytearray)):
        pdf_bytes = validate_pdf_bytes(pdf_file)
    elif hasattr(pdf_file, "getvalue"):
        pdf_bytes = validate_pdf_bytes(pdf_file.getvalue())
    else:
        try:
            current_position = pdf_file.tell()
            pdf_file.seek(0)
            pdf_bytes = validate_pdf_bytes(pdf_file.read())
            pdf_file.seek(current_position)
        except ValueError:
            raise
        except Exception as error:
            raise ValueError("Unable to read the uploaded PDF file.") from error

    try:
        reader = PdfReader(BytesIO(pdf_bytes), strict=True)
        if reader.is_encrypted:
            raise ValueError("Password-protected PDFs are not supported. Upload an unlocked PDF.")
        page_count = len(reader.pages)
    except ValueError:
        raise
    except Exception as error:
        raise ValueError("The PDF is corrupted, malformed or unsupported.") from error

    if page_count < 1:
        raise ValueError("The uploaded PDF does not contain any pages.")
    if page_count > MAX_PDF_PAGES:
        raise ValueError(f"Resume PDF exceeds the {MAX_PDF_PAGES}-page limit.")

    page_texts = []
    total_chars = 0
    for page in reader.pages:
        try:
            page_text = page.extract_text() or ""
        except Exception as error:
            raise ValueError("Text extraction failed for one of the PDF pages.") from error
        total_chars += len(page_text)
        if total_chars > MAX_EXTRACTED_CHARS:
            raise ValueError("Extracted resume text exceeds the 100,000-character limit.")
        if page_text.strip():
            page_texts.append(page_text)

    extracted_text = _normalize_extracted_text("\n\n".join(page_texts))
    if not extracted_text:
        raise ValueError(
            "No readable text could be extracted. Scanned/image-only PDFs are not supported yet."
        )
    return extracted_text
