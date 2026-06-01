# Simple RAG Project

This repository contains three different implementations of a Retrieval-Augmented Generation (RAG) system. These examples demonstrate how a RAG pipeline can be built entirely from scratch, utilizing the LangChain framework, or deployed as a fully interactive Streamlit web application.

## Prerequisites

1. Ensure you have **Python 3.8+** installed.
2. Create and activate a virtual environment (recommended):
   ```bash
   python -m venv .venv
   
   # Windows:
   .venv\Scripts\activate
   
   # macOS/Linux:
   source .venv/bin/activate
   ```
3. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```
   *Note: To run `pure_rag.py`, make sure you also install the sentence transformers package if it wasn't included:*
   ```bash
   pip install sentence-transformers
   ```

## Environment Setup

All three scripts require environment variables to connect to your language model. Create a `.env` file in the root of your project directory and configure the following keys:

```ini
# .env file
API_KEY=your_openai_or_custom_llm_api_key
OPENAI_ENDPOINT=https://api.openai.com/v1 # or your custom base URL
MODEL_NAME=gpt-3.5-turbo # or whichever model you prefer

# Optional: To avoid unauthenticated request warnings when downloading HuggingFace models
HF_TOKEN=your_huggingface_access_token
```

---

## Running the Examples

You can run each of these files separately to explore the different approaches.

### 1. Pure Python RAG (`pure_rag.py`)

This script demonstrates how to build a RAG pipeline completely from scratch without using frameworks like LangChain. It handles text chunking, local embeddings (via `sentence-transformers`), manual vector similarity search (using dot product), and context memory management.

**How to run:**
```bash
python pure_rag.py
```

**What to expect:** 
It will execute a quick simulated chat in your terminal. You'll see the AI answering questions based on a hardcoded, predefined knowledge base about LangChain.

### 2. LangChain RAG (`langchain_rag.py`)

This script uses the **LangChain** framework to accomplish the exact same task as `pure_rag.py`. It showcases how LangChain's abstractions significantly simplify document chunking, FAISS vector store integration, prompt generation, and conversational memory management.

**How to run:**
```bash
python langchain_rag.py
```

**What to expect:** 
Similar to the pure Python version, it runs a simulated chat in your terminal to answer questions using LangChain's retrieval chains.

### 3. Streamlit Web App (`app.py`)

This file provides a fully interactive web interface for a RAG system using **Streamlit**. Instead of a hardcoded knowledge base, it allows you to dynamically upload PDFs. It utilizes **ChromaDB** as a persistent local vector database and **PyPDF2** to extract text from the uploads. Notably, this application does not use LangChain.

**How to run:**
```bash
streamlit run app.py
```

**What to expect:** 
- A web browser window will automatically open (typically at `http://localhost:8501`).
- The UI allows you to upload a PDF document.
- After the document is processed and stored in ChromaDB, you can type questions into the text input box.
- The AI will provide answers based strictly on the content of the uploaded PDF.
- A button is also provided to clear the persistent vector database if you want to start fresh.
