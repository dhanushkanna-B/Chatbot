import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain.memory import ConversationSummaryBufferMemory
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chains.history_aware_retriever import create_history_aware_retriever
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

# Load environment variables
load_dotenv()


def get_llm(api_key=None, model_name="llama-3.3-70b-versatile"):
    """
    Initializes the LLM using Groq. You can manually configure the API key
    or pass it via environment variables.
    """
    key = api_key or os.getenv("GROQ_API_KEY")
    if not key:
        return None
        
    return ChatGroq(
        temperature=0.2,
        groq_api_key=key,
        model_name=model_name,
        max_tokens=512
    )

def create_memory(llm):
    """
    Initializes a conversation memory that keeps track of the conversation
    and summarizes older messages to manage token limits. This mimics
    the 'last k=3 and summarize' behavior by summarizing tokens that exceed the limit.
    """
    return ConversationSummaryBufferMemory(
        llm=llm,
        max_token_limit=1000,
        memory_key="chat_history",
        return_messages=True
    )

def create_conversational_chain(retriever, llm):
    """
    Creates a Conversational RAG Chain using LCEL.
    """
    # 1. History aware retriever: reformulates the question based on chat history
    contextualize_q_system_prompt = (
        "Given a chat history and the latest user question "
        "which might reference context in the chat history, "
        "formulate a standalone question which can be understood "
        "without the chat history. Do NOT answer the question, "
        "just reformulate it if needed and otherwise return it as is."
    )
    contextualize_q_prompt = ChatPromptTemplate.from_messages([
        ("system", contextualize_q_system_prompt),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ])
    
    history_aware_retriever = create_history_aware_retriever(
        llm, retriever, contextualize_q_prompt
    )
    
    # 2. QA Prompt: answers the reformulated question using context
    qa_system_prompt = (
        "You are an intelligent, helpful assistant. "
        "The user has uploaded a document, and its extracted text is provided below in the 'Context' section. "
        "You MUST treat this 'Context' as the exact contents of the user's document. "
        "NEVER claim that you cannot read documents, PDFs, or files, because the text has already been extracted and provided to you here. "
        "Use the following pieces of retrieved context to answer the question. "
        "If the answer is not in the context, you can use your general knowledge, "
        "but prioritize the context. Keep your answers concise and accurate.\n\n"
        "Context:\n{context}"
    )
    qa_prompt = ChatPromptTemplate.from_messages([
        ("system", qa_system_prompt),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ])
    
    question_answer_chain = create_stuff_documents_chain(llm, qa_prompt)
    
    # 3. Combine into final RAG chain
    rag_chain = create_retrieval_chain(history_aware_retriever, question_answer_chain)
    
    return rag_chain
