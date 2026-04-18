## Overview

This project demonstrates a simple RAG pipeline using local LLMs (Ollama) and ChromaDB.

## Tech Stack
- Ollama (Local LLM inference)
- ChromaDB (Vector database)
- Python
- LangChain (for orchestration)
## Download and install Ollama from the official website:
👉 https://ollama.com/download
## Download the Llama3 model locally:
ollama pull llama3
## Install required packages:
py -m pip install -r requirements.txt
## This step processes your documents and stores embeddings.
py src/ingest.py
## Ask questions against your indexed data:
py src/query.py

<img width="473" height="88" alt="image" src="https://github.com/user-attachments/assets/c4aa0f91-1dcb-48f2-bdbd-8b57f3d9eb05" />

## Features
- Load and chunk documents
- Generate embeddings using local LLM
- Store embeddings in ChromaDB
- Perform semantic search over documents
- Retrieve context for LLM-based responses

## Flow
1. Load documents
2. Split into chunks
3. Generate embeddings
4. Store in vector DB
5. Query using similarity search
6. Generate response using LLM

## Outcome
Helps in understanding how RAG systems work with local models and vector databases for enterprise use cases.
