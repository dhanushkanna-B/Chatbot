import os
from PyPDF2 import PdfReader
from pdf2image import convert_from_path
import pytesseract


def extract_text_from_pdf(pdf_path):
    text = ""

    # First, try extracting with PyPDF2 (text-based)
    reader = PdfReader(pdf_path)
    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            text += page_text

    # If text is empty, try OCR
    if not text.strip():
        print("No text found with PyPDF2. Using OCR...")
        images = convert_from_path(pdf_path)
        for i, image in enumerate(images):
            text += pytesseract.image_to_string(image)

    return text
