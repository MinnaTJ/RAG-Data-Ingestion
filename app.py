import streamlit as st
import pandas as pd
import faiss
import numpy as np
import sqlite3
import os
import tempfile
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from langchain.text_splitter import RecursiveCharacterTextSplitter

# =========================
# CONFIG
# =========================

EMBEDDING_MODEL = "BAAI/bge-large-en"  # local model
CHUNK_SIZE = 800
CHUNK_OVERLAP = 150
FAISS_INDEX_PATH = "vector_store.faiss"
DB_PATH = "metadata.db"

model = SentenceTransformer(EMBEDDING_MODEL)

# =========================
# DB SETUP
# =========================

def init_db():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS metadata (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            source TEXT,
            content TEXT,
            extra TEXT
        )
    """)
    conn.commit()
    conn.close()

init_db()

# =========================
# CHUNKING FUNCTIONS
# =========================

def chunk_csv(file_path):
    df = pd.read_csv(file_path)
    chunks = []

    for idx, row in df.iterrows():
        text = " | ".join([f"{col}: {row[col]}" for col in df.columns])
        metadata = {"source": file_path, "row_index": idx, "type": "csv"}
        chunks.append((text, metadata))

    return chunks


def chunk_excel(file_path):
    chunks = []
    xls = pd.ExcelFile(file_path)

    for sheet_name in xls.sheet_names:
        df = pd.read_excel(file_path, sheet_name=sheet_name)

        for idx, row in df.iterrows():
            text = " | ".join([f"{col}: {row[col]}" for col in df.columns])
            metadata = {
                "source": file_path,
                "sheet": sheet_name,
                "row_index": idx,
                "type": "excel"
            }
            chunks.append((text, metadata))

    return chunks


def chunk_pdf(file_path):
    reader = PdfReader(file_path)
    full_text = ""

    for page_num, page in enumerate(reader.pages):
        page_text = page.extract_text()
        if page_text:
            full_text += f"\n\n[Page {page_num}]\n" + page_text

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP
    )

    texts = splitter.split_text(full_text)

    chunks = []
    for i, text in enumerate(texts):
        metadata = {"source": file_path, "chunk_id": i, "type": "pdf"}
        chunks.append((text, metadata))

    return chunks


def process_file(file_path):
    ext = file_path.lower().split(".")[-1]

    if ext == "csv":
        return chunk_csv(file_path)
    elif ext in ["xlsx", "xls"]:
        return chunk_excel(file_path)
    elif ext == "pdf":
        return chunk_pdf(file_path)
    else:
        raise ValueError("Unsupported file type")


# =========================
# FAISS HANDLING
# =========================

def load_or_create_index(dimension):
    if os.path.exists(FAISS_INDEX_PATH):
        return faiss.read_index(FAISS_INDEX_PATH)
    else:
        return faiss.IndexFlatL2(dimension)


def store_chunks(chunks):
    texts = [c[0] for c in chunks]
    metadatas = [c[1] for c in chunks]

    embeddings = model.encode(texts)
    embeddings = np.array(embeddings).astype("float32")

    dimension = embeddings.shape[1]
    index = load_or_create_index(dimension)
    index.add(embeddings)
    faiss.write_index(index, FAISS_INDEX_PATH)

    # Store metadata in SQLite
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    for text, metadata in chunks:
        cursor.execute(
            "INSERT INTO metadata (source, content, extra) VALUES (?, ?, ?)",
            (metadata.get("source"), text, str(metadata))
        )

    conn.commit()
    conn.close()


# =========================
# SEARCH
# =========================

def search(query, top_k=5):
    if not os.path.exists(FAISS_INDEX_PATH):
        st.warning("No data indexed yet.")
        return

    index = faiss.read_index(FAISS_INDEX_PATH)
    query_embedding = model.encode([query]).astype("float32")
    distances, indices = index.search(query_embedding, top_k)

    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    results = []
    for idx in indices[0]:
        # Cast idx to int to ensure sqlite3 compatibility (avoids numpy.int64 issues)
        cursor.execute("SELECT content, extra FROM metadata WHERE id=?", (int(idx) + 1,))
        row = cursor.fetchone()
        if row:
            results.append(row)

    conn.close()
    return results


# =========================
# STREAMLIT UI
# =========================

# Sidebar for management
with st.sidebar:
    st.header("Settings")
    if st.button("🗑️ Clear Vector Store"):
        if os.path.exists(FAISS_INDEX_PATH):
            os.remove(FAISS_INDEX_PATH)
        if os.path.exists(DB_PATH):
            os.remove(DB_PATH)
        init_db()
        st.success("Vector store cleared!")
        st.rerun()

st.title("📚 Structured Document Vector Store")

uploaded_file = st.file_uploader(
    "Upload CSV, Excel, or PDF",
    type=["csv", "xlsx", "xls", "pdf"]
)

if uploaded_file:
    # Use session state to avoid re-processing on every UI interaction
    file_key = f"processed_{uploaded_file.name}"
    
    if file_key not in st.session_state:
        ext = os.path.splitext(uploaded_file.name)[1]
        with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
            tmp.write(uploaded_file.read())
            temp_path = tmp.name

        st.info("Processing file...")
        try:
            chunks = process_file(temp_path)
            store_chunks(chunks)
            st.session_state[file_key] = len(chunks)
            st.success(f"{len(chunks)} chunks stored in FAISS.")
        except Exception as e:
            st.error(f"Error processing file: {e}")
        finally:
            if os.path.exists(temp_path):
                os.remove(temp_path)
    else:
        st.info(f"File '{uploaded_file.name}' already processed ({st.session_state[file_key]} chunks).")

# Search UI
st.header("🔍 Semantic Search")

query = st.text_input("Enter search query")

if st.button("Search") and query:
    results = search(query)

    if results:
        for i, (content, meta) in enumerate(results):
            st.markdown(f"### Result {i+1}")
            st.write(content)
            st.caption(meta)