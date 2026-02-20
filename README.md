# 📚 Build Your Own Local RAG: A Step-by-Step Guide

Welcome! This project is designed to help students understand the fundamentals of **Retrieval-Augmented Generation (RAG)** by building a fully local system that can "talk" to your documents.

## 🌟 Overview
RAG is a technique that gives an AI model the ability to retrieve relevant information from a specific dataset (like your PDF or Excel files) before generating an answer. Think of it as giving the AI an "open-book exam."

---

## 🏗️ The RAG Pipeline (Step-by-Step)

This project is split into two main parts: **Ingestion** (`app.py`) and **Generation** (`rag_app.py`).

### Step 1: Data Ingestion (Parsing)
Computers can't "read" files like we do. We first need to extract the raw text from different formats:
- **PDFs**: Using `pypdf` to extract text page-by-page.
- **Excel/CSV**: Using `pandas` to convert rows and columns into descriptive text strings.

### Step 2: Text Chunking
Large documents are too big for AI models to process at once. We break the text into smaller pieces called **chunks**.
- We use a `RecursiveCharacterTextSplitter` to ensure chunks are small (e.g., 800 characters) but overlap slightly so we don't lose context between pieces.

### Step 3: Vector Embeddings (The "Brain" Step)
AI doesn't understand words; it understands numbers. We use a model called `bge-large-en` to convert each text chunk into a **Vector** (a long list of numbers).
- **Key Concept**: Similar sentences will have "mathematically close" vectors.

### Step 4: Storage (Vector Store & Metadata)
Now that we have vectors, we need to save them:
- **FAISS**: A specialized "Vector Database" that allows us to search through millions of vectors in milliseconds.
- **SQLite**: A standard database used to store the original text content so we can display it later.

### Step 5: Semantic Search (Retrieval)
When you ask a question:
1. We convert your **question** into a vector.
2. We ask FAISS to find the top 5 vectors in our database that are most similar to your question vector.
3. This "retrieves" the most relevant chunks of text from your documents.

### Step 6: Augmented Generation (The "RAG" part)
Finally, we send two things to our local LLM (**Ollama/Gemma 3**):
1. **The Retrieved Context**: "Here are some snippets from the documents..."
2. **The User Question**: "Based on those snippets, answer this..."

The LLM then generates a factual answer based *only* on the provided context!

---

## 🚀 How to Run

### 1. Prerequisites
- Install [Ollama](https://ollama.com/) and download the model:
  ```bash
  ollama run gemma3:12b
  ```

### 2. Setup Environment
```bash
pip install streamlit faiss-cpu sentence-transformers pandas pypdf requests langchain-text-splitters openpyxl
```

### 3. Step 1: Index Your Documents
Run the ingestion app:
```bash
streamlit run app.py
```
- Upload your PDFs, CSVs, or Excel files. 
- This will create `vector_store.faiss` and `metadata.db`.

### 4. Step 2: Chat with Your Data
Run the RAG app:
```bash
streamlit run rag_app.py
```
- Ask questions about the files you just uploaded!

---

## 🛠️ Key Technologies
- **Streamlit**: For the web interface.
- **FAISS**: High-performance vector search.
- **Sentence-Transformers**: To generate embeddings locally.
- **Ollama**: To run the Large Language Model (LLM) on your own machine.
- **SQLite**: To handle metadata storage.

---
**Happy Learning!** 🚀
