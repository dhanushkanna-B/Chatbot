import streamlit as st
import requests

# ---------------- UI CONFIG -------------------
st.set_page_config(page_title="PDF Chatbot 🤖", page_icon="📄")
st.title("🤖 PDF CHAT BOT")
st.markdown("Upload a PDF and ask questions about its content.")

# ---------------- BACKEND CONFIG ----------------
BACKEND_URL = "http://localhost:8000"  # Change this if deployed

# ---------------- PDF UPLOAD --------------------
uploaded_file = st.file_uploader("Upload your PDF", type=["pdf"])

if uploaded_file is not None:
    with st.spinner("Uploading and processing PDF..."):
        files = {"file": (uploaded_file.name,
                          uploaded_file, "application/pdf")}
        response = requests.post(f"{BACKEND_URL}/upload_pdf", files=files)

    if response.status_code == 200:
        st.success("✅ PDF uploaded and processed successfully!")
    else:
        st.error(f"❌ Upload failed: {response.text}")

# ---------------- CHAT INTERFACE ----------------
if uploaded_file:
    st.markdown("### 💬 Ask a question")
    question = st.text_input("Enter your question here:")

    if st.button("Ask"):
        if question.strip() == "":
            st.warning("Please enter a valid question.")
        else:
            with st.spinner("Thinking..."):
                data = {"question": question}
                response = requests.post(f"{BACKEND_URL}/ask", data=data)

            if response.status_code == 200:
                st.markdown("#### 🧠 Answer:")
                st.write(response.json()["answer"])
            else:
                st.error(f"Error: {response.text}")
