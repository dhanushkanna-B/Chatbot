import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

model = SentenceTransformer('all-MiniLM-L6-v2')


class PDFEmbedder:
    def __init__(self):
        self.index = faiss.IndexFlatL2(384)
        self.text_chunks = []

    def chunk_text(self, text, chunk_size=500):
        words = text.split()
        chunks = [' '.join(words[i:i+chunk_size])
                  for i in range(0, len(words), chunk_size)]
        return chunks

    def embed_chunks(self, chunks):
        embeddings = model.encode(chunks)
        self.index.add(np.array(embeddings).astype("float32"))
        self.text_chunks = chunks

    def search(self, query, top_k=5):
        if not self.text_chunks or not self.index.is_trained or self.index.ntotal == 0:
            return ["⚠️ No PDF data available. Please upload and process a PDF first."]

        query_vec = model.encode([query]).astype("float32")
        distances, indices = self.index.search(query_vec, top_k)

        valid_indices = [i for i in indices[0] if i < len(self.text_chunks)]
        return [self.text_chunks[i] for i in valid_indices]
