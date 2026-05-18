import streamlit as st
import requests
import uuid

st.set_page_config(page_title="AI Document Assistant", page_icon="🤖", layout="wide")

# --- CUSTOM CSS ---
st.markdown("""
<style>
    .stChatFloatingInputContainer {
        padding-bottom: 20px;
    }
    .main {
        background-color: #0E1117;
    }
    h1, h2, h3 {
        color: #F0F2F6;
    }
</style>
""", unsafe_allow_html=True)

# --- BACKEND CONFIG ---
BACKEND_URL = "http://localhost:8000"

# --- SESSION STATE INITIALIZATION ---
if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())

if "messages" not in st.session_state:
    st.session_state.messages = []

# --- SIDEBAR CONFIGURATION ---
with st.sidebar:
    st.header("⚙️ Configuration")
    
    # LLM Configuration
    api_key = st.text_input("Groq API Key (Optional)", type="password", help="Leave blank if using .env file")
    model_name = st.selectbox("Model", ["llama-3.3-70b-versatile", "llama-3.1-8b-instant", "mixtral-8x7b-32768", "gemma2-9b-it"], index=0)
            
    st.divider()
    
    # Document Upload
    st.header("📄 Knowledge Base")
    uploaded_files = st.file_uploader("Upload Documents", type=["pdf", "txt", "docx"], accept_multiple_files=True)
    
    if st.button("Process Documents"):
        if uploaded_files:
            with st.spinner("Processing documents..."):
                for uploaded_file in uploaded_files:
                    files = {"file": (uploaded_file.name, uploaded_file.getvalue(), "application/octet-stream")}
                    try:
                        response = requests.post(f"{BACKEND_URL}/upload_document", files=files)
                        if response.status_code == 200:
                            st.success(response.json().get("message", "Processed successfully."))
                        else:
                            st.error(f"Failed to process {uploaded_file.name}: {response.text}")
                    except requests.exceptions.ConnectionError:
                        st.error("❌ Failed to connect to backend. Is the FastAPI server running?")
                        break
        else:
            st.warning("⚠️ Please upload at least one document.")
            
    st.divider()
    
    if st.button("🗑️ Clear Chat History"):
        st.session_state.messages = []
        try:
            requests.post(f"{BACKEND_URL}/clear_memory", data={"session_id": st.session_state.session_id})
        except requests.exceptions.ConnectionError:
            pass
        st.rerun()


# --- MAIN CHAT INTERFACE ---
st.title("🤖 AI Document Assistant")
st.markdown("Upload documents and ask questions. The AI uses advanced RAG and conversation memory to maintain context.")

# Display chat messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Chat input
if prompt := st.chat_input("Ask a question about your documents..."):
    # Append user message to UI state
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Process via FastAPI
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                payload = {
                    "session_id": st.session_state.session_id,
                    "question": prompt,
                    "api_key": api_key if api_key else None,
                    "model_name": model_name
                }
                
                response = requests.post(f"{BACKEND_URL}/chat", json=payload)
                
                if response.status_code == 200:
                    answer = response.json().get("answer", "")
                    st.markdown(answer)
                    st.session_state.messages.append({"role": "assistant", "content": answer})
                else:
                    error_detail = response.json().get("detail", response.text)
                    st.error(f"⚠️ {error_detail}")
                    st.session_state.messages.append({"role": "assistant", "content": "An error occurred."})
                    
            except requests.exceptions.ConnectionError:
                st.error("❌ Failed to connect to the backend API. Please ensure `uvicorn backend.main:app` is running.")
                st.session_state.messages.append({"role": "assistant", "content": "Connection error."})
