from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional

from backend.rag_system import RAGSystem
from backend.qa_chain import get_llm, create_memory, create_conversational_chain

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global RAG System (shared across sessions)
rag_system = RAGSystem()

# In-memory dictionary for active sessions
sessions = {}

class ChatRequest(BaseModel):
    session_id: str
    question: str
    api_key: Optional[str] = None
    model_name: str = "llama-3.3-70b-versatile"

class ChatResponse(BaseModel):
    answer: str

@app.post("/upload_document")
async def upload_document(file: UploadFile = File(...)):
    try:
        content = await file.read()
        msg = rag_system.process_document(content, file.filename)
        # Reset chains because vector store updated
        for session_data in sessions.values():
            session_data["chain"] = None
        return {"message": msg}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    session_id = request.session_id
    
    if session_id not in sessions:
        sessions[session_id] = {"memory": None, "chain": None, "llm_name": None}
        
    session_data = sessions[session_id]
    
    # Initialize LLM & Memory if needed, or if model changed
    if session_data["memory"] is None or session_data["llm_name"] != request.model_name:
        llm = get_llm(api_key=request.api_key, model_name=request.model_name)
        if not llm:
            raise HTTPException(status_code=400, detail="Failed to initialize LLM. Check your API key.")
        session_data["memory"] = create_memory(llm)
        session_data["llm_name"] = request.model_name
        session_data["chain"] = None # force chain recreate

    # Initialize chain if needed
    if session_data["chain"] is None:
        retriever = rag_system.get_retriever()
        if not retriever:
            raise HTTPException(status_code=400, detail="Please upload a document first.")
        llm = get_llm(api_key=request.api_key, model_name=request.model_name)
        session_data["chain"] = create_conversational_chain(retriever, llm)
        
    try:
        history = session_data["memory"].load_memory_variables({})["chat_history"]
        result = session_data["chain"].invoke({
            "input": request.question,
            "chat_history": history
        })
        answer = result["answer"]
        
        session_data["memory"].save_context(
            {"input": request.question},
            {"output": answer}
        )
        return {"answer": answer}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/clear_memory")
async def clear_memory(session_id: str = Form(...)):
    if session_id in sessions and sessions[session_id]["memory"]:
        sessions[session_id]["memory"].clear()
    return {"message": "Memory cleared."}
