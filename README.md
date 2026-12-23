# RAG-Based Intelligent Document Assistant

An AI-powered document question-answering application built using Retrieval-Augmented Generation (RAG). Upload PDF documents, ask questions, and receive context-based answers with source page references.

## Features

- Upload multiple PDF documents.
- Extract text from PDF pages.
- Split documents into smaller text chunks.
- Generate local text embeddings using Hugging Face Transformers and PyTorch.
- Store and search embeddings using ChromaDB.
- Retrieve relevant document sections using semantic similarity.
- Generate answers using the Groq API.
- Display source document names and page references.

## Tech Stack

- Python
- Streamlit
- LangChain
- Hugging Face Transformers
- PyTorch
- ChromaDB
- Groq API
- PyPDF

## How It Works

1. Upload PDF documents.
2. Extract text from the documents.
3. Split the extracted text into chunks.
4. Convert chunks into numerical embeddings.
5. Store embeddings in ChromaDB.
6. Retrieve relevant chunks when a question is asked.
7. Send the retrieved context to the Groq language model.
8. Display the generated answer and source references.

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/KhanHashir11/rag-document-assistant.git
cd rag-document-assistant
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file in the root directory:

```env
GROQ_API_KEY=your_groq_api_key
GROQ_MODEL=openai/gpt-oss-20b
```

Get your API key from the Groq developer console.

### 5. Run the application

```bash
python -m streamlit run app.py
```

## Project Structure

```text
rag-document-assistant/
├── src/
│   ├── document_loader.py
│   ├── text_splitter.py
│   ├── embeddings.py
│   ├── vector_store.py
│   └── rag_pipeline.py
├── data/
│   └── uploaded_pdfs/
├── app.py
├── requirements.txt
├── .env.example
└── README.md
```

## Current Limitations

- Currently designed for text-based PDFs; scanned PDFs require OCR.
- Vector data is stored in memory and must be processed again after restarting the application.
- Retrieval currently uses the four most similar chunks.
- Groq API usage is subject to account limits.

## Future Improvements

- Persistent vector storage.
- Chat history and conversational memory.
- Document management and deletion.
- Improved retrieval accuracy and relevance filtering.
- Support for additional document formats.
- Deployment as a web application.

## Author

**Hashir Khan**

BSCS Specialized in Artificial Intelligence Graduate

GitHub: https://github.com/KhanHashir11