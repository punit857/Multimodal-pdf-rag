# Multimodal PDF RAG

A multimodal Retrieval-Augmented Generation pipeline using CLIP embeddings for both text and images from PDFs, stored in a FAISS vector store, and queried with GPT-4o-mini.

## Features
- Extracts text and images from PDFs
- Generates CLIP embeddings for both modalities
- Stores in FAISS for semantic search
- Uses GPT-4o-mini for multimodal question answering

## Setup
```bash
git clone https://github.com/yourusername/multimodal-pdf-rag.git
cd multimodal-pdf-rag
python -m venv env2
source env2/bin/activate  # or .\env2\Scripts\activate on Windows
pip install -r requirements.txt
