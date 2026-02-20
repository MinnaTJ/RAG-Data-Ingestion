import streamlit as st
import faiss
import numpy as np
import sqlite3
import os
import json
import requests
from sentence_transformers import SentenceTransformer

# =========================
# CONFIG
# =========================

EMBEDDING_MODEL = "BAAI/bge-large-en"
FAISS_INDEX_PATH = "vector_store.faiss"
DB_PATH = "metadata.db"
OLLAMA_API_URL = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "gemma3:12b"  # User has gemma3:12b downloaded

# Load embedding model once
@st.cache_resource
def load_embed_model():
    return SentenceTransformer(EMBEDDING_MODEL)

model = load_embed_model()

# =========================
# SEARCH LOGIC (from app.py)
# =========================

def search(query, top_k=5):
    if not os.path.exists(FAISS_INDEX_PATH):
        return []

    index = faiss.read_index(FAISS_INDEX_PATH)
    query_embedding = model.encode([query]).astype("float32")
    distances, indices = index.search(query_embedding, top_k)

    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    results = []
    for idx in indices[0]:
        # idx of -1 means not found (common if top_k > index.ntotal)
        if idx == -1:
            continue
            
        # Cast idx to int to ensure sqlite3 compatibility
        cursor.execute("SELECT content FROM metadata WHERE id=?", (int(idx) + 1,))
        row = cursor.fetchone()
        if row:
            results.append(row[0])

    conn.close()
    return results

# =========================
# OLLAMA INTEGRATION
# =========================

def ask_ollama(prompt):
    payload = {
        "model": OLLAMA_MODEL,
        "prompt": prompt,
        "stream": True
    }
    
    try:
        response = requests.post(OLLAMA_API_URL, json=payload, stream=True)
        response.raise_for_status()
        
        for line in response.iter_lines():
            if line:
                chunk = json.loads(line)
                if "response" in chunk:
                    yield chunk["response"]
                if chunk.get("done"):
                    break
    except Exception as e:
        yield f"\n\n**Error connecting to Ollama:** {e}"

# =========================
# STREAMLIT UI
# =========================

st.set_page_config(page_title="AI Document Assistant", page_icon="🤖")

st.title("🤖 AI Document Assistant (RAG)")
st.markdown(f"Using local model: `{OLLAMA_MODEL}` and existing vector store.")

# Check if index exists
if not os.path.exists(FAISS_INDEX_PATH):
    st.error("Vector store not found. Please upload documents in `app.py` first.")
    st.stop()

# Chat-like interface
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# User input
if query := st.chat_input("Ask a question about your documents..."):
    # Add user message to history
    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)

    # 1. Search for context
    with st.status("Searching context...", expanded=False) as status:
        context_chunks = search(query)
        if context_chunks:
            status.update(label=f"Found {len(context_chunks)} relevant excerpts.", state="complete")
        else:
            status.update(label="No relevant excerpts found.", state="complete")

    # 2. Build Prompt
    context_text = "\n\n".join([f"Excerpt {i+1}:\n{chunk}" for i, chunk in enumerate(context_chunks)])
    
    system_prompt = f"""
You are an AI advisor trained on Binwin Viju's professional background.

IMPORTANT RULES:
- Do NOT introduce yourself.
- Refer to Binwin in third person.
- Directly answer the question.
- Be strategic and practical.
- Keep answers concise by default.
- If the question is simple, respond in 2–5 sentences.
- Only give long, detailed answers if explicitly asked.

If information is not in context, clearly say so.

CONTEXT FROM KNOWLEDGE BASE:
{context_text}
"""
    
    full_prompt = f"{system_prompt}\n\nUSER QUESTION: {query}"

    # 3. Generate response
    with st.chat_message("assistant"):
        response_placeholder = st.empty()
        full_response = ""
        
        for chunk in ask_ollama(full_prompt):
            full_response += chunk
            response_placeholder.markdown(full_response + "▌")
        
        response_placeholder.markdown(full_response)
    
    # Add assistant response to history
    st.session_state.messages.append({"role": "assistant", "content": full_response})

# Sidebar
with st.sidebar:
    st.header("Status")
    if os.path.exists(FAISS_INDEX_PATH):
        index = faiss.read_index(FAISS_INDEX_PATH)
        st.success(f"Index loaded: {index.ntotal} chunks")
    else:
        st.warning("No index found.")
    
    st.divider()
    st.caption("This app retrieves information from your local vector store and uses Ollama to generate answers.")
