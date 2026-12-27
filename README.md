# Insurance Policy Knowledge Assistant

An end-to-end Retrieval-Augmented Generation (RAG) application designed to help insurance professionals retrieve context-grounded answers from policy documents and underwriting guidelines.

## Business Problem

Insurance professionals frequently need to search multiple documents to understand policy coverage, exclusions, endorsements and underwriting requirements. Manual document search can be time-consuming and may result in inconsistent interpretations.

## Proposed Solution

A RAG-powered knowledge assistant that retrieves relevant document passages and generates grounded answers with source citations.

## Technology Stack

- Python 3.11
- Anaconda / Conda
- LangChain
- Sentence Transformers
- FAISS
- Groq
- FastAPI
- Uvicorn
- Streamlit
- Pytest

## Planned Features

- PDF document ingestion and preprocessing
- Text chunking and metadata enrichment
- Local embedding generation
- Vector similarity search
- Context-grounded answer generation
- Source citations
- REST API integration
- Interactive Streamlit interface
- Retrieval and response evaluation

## Environment Setup

Clone this repository and navigate to the project directory.

Create and activate the Conda environment:

```bash
conda env create -f environment.yml
conda activate insurance-rag
```

Copy `.env.example` to `.env` and configure the required environment variables.

## Development Workflow

This project follows a feature-branch-based development workflow using Git and GitHub. Individual components are implemented, tested and merged through pull requests.

## Project Status

Under development.

## Disclaimer

This project is an educational proof of concept using publicly available or synthetic insurance documents. It does not provide professional insurance advice or automated coverage decisions.

## License

MIT