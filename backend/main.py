from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
import shutil
import os

from backend.pdf_utils import extract_text_from_pdf
from backend.embedder import PDFEmbedder
from backend.qa_chain import generate_answer

app = FastAPI()
embedder = PDFEmbedder()
uploaded_pdf_path = "uploaded.pdf"

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.post("/upload_pdf")
async def upload_pdf(file: UploadFile = File(...)):
    with open(uploaded_pdf_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    text = extract_text_from_pdf(uploaded_pdf_path)
    chunks = embedder.chunk_text(text)
    embedder.embed_chunks(chunks)

    return {"message": "PDF uploaded and processed successfully."}


@app.post("/ask")
async def ask_question(question: str = Form(...)):
    try:
        relevant_chunks = embedder.search(question)
        answer = generate_answer(question, relevant_chunks)
        return {"answer": answer}
    except Exception as e:
        return {"answer": f"❌ Error occurred: {str(e)}"}
