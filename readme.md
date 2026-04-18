## Overview

This project demonstrates a simple RAG pipeline using local LLMs (Ollama) and ChromaDB.

## Tech Stack
- Ollama (Local LLM inference)
- ChromaDB (Vector database)
- Python
- LangChain (for orchestration)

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