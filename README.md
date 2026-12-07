
# Mini Semantic Search Engine using FAISS

## Project Overview

This project implements a mini semantic search engine using Python, Sentence Transformers, FAISS, and NumPy.

It converts knowledge base sentences into numerical embeddings and performs similarity searches to retrieve the most relevant information for user queries.

## Technologies Used

- Python
- Sentence Transformers
- all-MiniLM-L6-v2
- FAISS
- NumPy

## Project Structure

```text
faiss-semantic-search/
│
├── data/
│   └── knowledge_base.py
│
├── src/
│   └── semantic_search.py
│
├── theory/
│   └── reflection_answers.md
│
├── requirements.txt
├── README.md
└── .gitignore
```

## Features

1. Knowledge base creation with 12 sentences.
2. Embedding generation using all-MiniLM-L6-v2.
3. Vector normalization.
4. FAISS IndexFlatL2 implementation.
5. Top 3 semantic search results.
6. Interactive command-line interface.

## Installation

Clone the repository:

```bash
git clone YOUR_REPOSITORY_URL
cd faiss-semantic-search
```

Create virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Run the Application

```bash
python -m src.semantic_search
```

Enter your questions when prompted.

Type `exit` to close the application.

## Embedding Details

- Model: all-MiniLM-L6-v2
- Number of knowledge base sentences: 12
- Embedding dimensions: 384
- FAISS index: IndexFlatL2
- Search results: Top 3

## Learning Outcomes

- Understanding sentence embeddings.
- Understanding vector normalization.
- Implementing FAISS vector indexing.
- Performing semantic similarity search.
- Understanding the fundamentals of vector retrieval in RAG systems.

## Author

Malreddy Sujaya
