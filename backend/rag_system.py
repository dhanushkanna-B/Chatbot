import os
import tempfile
from langchain_community.document_loaders import PyPDFLoader, Docx2txtLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

class RAGSystem:
    def __init__(self):
        self.embeddings = HuggingFaceEmbeddings(model_name='all-MiniLM-L6-v2')
        self.vector_store = None

    def process_document(self, file_content: bytes, filename: str):
        """
        Process the uploaded file depending on its extension, chunk it,
        and store it in the FAISS vector database.
        """
        suffix = os.path.splitext(filename)[1].lower()
        
        # Save uploaded file to a temporary file for loaders
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp_file:
            tmp_file.write(file_content)
            tmp_path = tmp_file.name

        try:
            # Select loader based on extension
            if suffix == ".pdf":
                loader = PyPDFLoader(tmp_path)
                documents = loader.load()
                # If PyPDFLoader failed to extract text, fallback to OCR
                if not documents or all(not doc.page_content.strip() for doc in documents):
                    print("No text found with PyPDFLoader. Using OCR...")
                    from pdf2image import convert_from_path
                    import pytesseract
                    from langchain_core.documents import Document
                    
                    images = convert_from_path(tmp_path)
                    documents = []
                    for i, image in enumerate(images):
                        text = pytesseract.image_to_string(image)
                        if text.strip():
                            documents.append(Document(page_content=text, metadata={"source": tmp_path, "page": i}))
            elif suffix == ".docx":
                loader = Docx2txtLoader(tmp_path)
                documents = loader.load()
            elif suffix == ".txt":
                loader = TextLoader(tmp_path, encoding='utf-8')
                documents = loader.load()
            else:
                raise ValueError(f"Unsupported file extension: {suffix}")

            # Split text into chunks
            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=1000,
                chunk_overlap=200,
                length_function=len
            )
            chunks = text_splitter.split_documents(documents)

            # Store in FAISS
            if self.vector_store is None:
                self.vector_store = FAISS.from_documents(chunks, self.embeddings)
            else:
                self.vector_store.add_documents(chunks)
                
            return f"✅ Successfully processed and indexed {len(chunks)} chunks from `{filename}`."
        finally:
            os.remove(tmp_path)
            
    def get_retriever(self, k=4):
        if self.vector_store is None:
            return None
        return self.vector_store.as_retriever(search_kwargs={"k": k})
