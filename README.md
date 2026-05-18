# 🤖 AI Document Assistant

A full-stack, AI-powered Document Assistant built with **FastAPI**, **Streamlit**, and **LangChain**. This application allows users to upload multiple documents (PDF, DOCX, TXT), process them using Retrieval-Augmented Generation (RAG), and interactively chat with an LLM (powered by Groq) to extract information, summarize, or ask questions about the uploaded content.

---

## 🏗️ Architecture & Tech Stack

This project uses a modern client-server architecture:

1. **Frontend**: [Streamlit](https://streamlit.io/)
   - Provides a responsive, sleek, dark-themed UI.
   - Users can upload files, configure API keys/models, and chat with the AI.
   - Communicates with the backend exclusively via REST API (`requests`).

2. **Backend**: [FastAPI](https://fastapi.tiangolo.com/)
   - Handles API requests (`/upload_document`, `/chat`, `/clear_memory`).
   - Manages stateful user sessions (maintaining separate chat histories for different browser sessions using a `session_id`).

3. **AI / RAG Pipeline**: [LangChain](https://www.langchain.com/)
   - **Vector Store**: FAISS (in-memory similarity search).
   - **Embeddings**: HuggingFace (`all-MiniLM-L6-v2`) via `langchain-huggingface`.
   - **LLM**: Groq API (High-speed Llama 3 models) via `langchain-groq`.
   - **Memory**: `ConversationSummaryBufferMemory` retains recent chat turns and summarizes older messages to maintain context without hitting token limits.

---

## ⚙️ How It Works (The Workflow)

1. **Document Upload**:
   - The user uploads a document (PDF, TXT, DOCX) via the Streamlit frontend.
   - The file is sent to the FastAPI `/upload_document` endpoint.
   - **LangChain** loads the document (using PyPDFLoader, TextLoader, or Docx2txtLoader). *Note: PyPDFLoader is backed by PyTesseract OCR if the PDF is an image-based scan.*
   - The text is chunked using `RecursiveCharacterTextSplitter`.
   - The chunks are converted into mathematical vectors (embeddings) and stored in a **FAISS Vector Database**.

2. **Chatting & Retrieval**:
   - The user types a question in the UI.
   - The question, along with the user's unique `session_id`, is sent to the `/chat` endpoint.
   - **History-Aware Retriever**: LangChain looks at the user's *chat history* and reformulates the question to be a standalone query.
   - The standalone query is used to search the FAISS database for the most relevant text chunks (Context).
   - The retrieved Context + Chat History + Original Question are fed into the **Groq LLM**.
   - The LLM generates a precise answer, which is sent back to the Streamlit UI.
   - The conversation is saved to the session's Memory.

---

## 🚀 Getting Started

### 1. Prerequisites
- Python 3.9+
- A [Groq API Key](https://console.groq.com/)

### 2. Installation
Clone the repository and install the required dependencies inside a virtual environment:

```bash
# Create and activate virtual environment (Windows)
python -m venv venv
.\venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 3. Environment Variables (Optional)
You can optionally create a `.env` file in the root directory to store your Groq API key so you don't have to enter it in the UI manually every time:
```
GROQ_API_KEY=your_groq_api_key_here
```

### 4. Running the Application
Because this is a decoupled architecture, you must run both the backend and frontend simultaneously.

**Terminal 1: Start the Backend (FastAPI)**
```bash
uvicorn backend.main:app --reload
```
*The backend will run on `http://127.0.0.1:8000`*

**Terminal 2: Start the Frontend (Streamlit)**
```bash
streamlit run frontend/app.py
```
*The frontend UI will automatically open in your browser.*

---

## ✨ Features
- **Bring Your Own Key (BYOK)**: Enter your Groq API key directly in the UI.
- **Multiple File Types**: Supports `.pdf`, `.docx`, and `.txt`.
- **OCR Support**: Automatically falls back to Tesseract OCR if a PDF is an image scan.
- **Conversation Memory**: Remembers what you talked about earlier in the chat.
- **Stateless API with Stateful Sessions**: Fully scalable FastAPI backend using Session IDs.
