# pdf_loader.py


import fitz  # PyMuPDF

def extract_text_from_pdf(path: str) -> str:
    """
    Fast PDF text extraction using PyMuPDF.
    Returns a single string with page texts joined with double newlines.
    """
    text_parts = []
    doc = fitz.open(path)
    try:
        for page in doc:
            page_text = page.get_text() or ""
            # Small cleanup
            text_parts.append(page_text.strip())
    finally:
        doc.close()
    return "\n\n".join(text_parts)
