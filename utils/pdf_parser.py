# ============================================================
# PDF RESUME TEXT EXTRACTOR
# ============================================================

from pypdf import PdfReader


def _normalize_extracted_text(text):
    """Normalize extracted PDF text while preserving useful structure."""
    if not text:
        return ""

    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [line.strip() for line in text.split("\n")]

    normalized_lines = []
    previous_empty = False

    for line in lines:
        if not line:
            if previous_empty:
                continue
            previous_empty = True
            normalized_lines.append("")
        else:
            previous_empty = False
            normalized_lines.append(line)

    return "\n".join(normalized_lines).strip()


def extract_text_from_pdf(pdf_file):
    """Extract cleaned text from an uploaded PDF file."""
    if pdf_file is None:
        raise ValueError("No PDF file was provided.")

    try:
        reader = PdfReader(pdf_file)
    except Exception as error:
        raise ValueError(
            f"Unable to read the uploaded PDF. The file may be corrupted or invalid: {error}"
        ) from error

    if not reader.pages:
        raise ValueError("The uploaded PDF does not contain any pages.")

    page_texts = []
    for page_number, page in enumerate(reader.pages, start=1):
        try:
            text = page.extract_text()
        except Exception as error:
            print(f"Warning: Could not extract text from PDF page {page_number}: {error}")
            continue

        if text and text.strip():
            page_texts.append(text)

    extracted_text = _normalize_extracted_text("\n\n".join(page_texts))

    if not extracted_text:
        raise ValueError(
            "No readable text could be extracted from the uploaded PDF. "
            "The PDF may be scanned/image-based or contain unsupported text."
        )

    return extracted_text