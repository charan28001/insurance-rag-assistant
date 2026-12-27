
import json
from pathlib import Path

import faiss

from src.document_loader import load_documents
from src.chunking import create_chunks, EMBEDDING_MODEL
from src.embeddings import (
    load_embedding_model,
    generate_embeddings
)


INDEX_DIR = Path("vector_store")


def build_vector_index(
    data_dir: str = "data/raw",
    index_dir: Path = INDEX_DIR
):
    """Create and persist the FAISS vector index."""

    documents = load_documents(data_dir)

    chunks = create_chunks(documents)

    texts = [
        chunk.page_content
        for chunk in chunks
    ]

    model = load_embedding_model()

    embeddings = generate_embeddings(
        texts,
        model
    )

    dimension = embeddings.shape[1]

    # Create an exact inner product index.
    index = faiss.IndexFlatIP(dimension)

    # Store the embedding vectors.
    index.add(embeddings)

    index_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    # Save the vector index.
    faiss.write_index(
        index,
        str(index_dir / "index.faiss")
    )

    # Preserve the mapping between vectors and documents.
    records = [
        {
            "page_content": chunk.page_content,
            "metadata": chunk.metadata
        }
        for chunk in chunks
    ]

    payload = {
        "embedding_model": EMBEDDING_MODEL,
        "dimension": dimension,
        "normalized": True,
        "similarity_metric": "inner_product",
        "documents": records
    }

    with open(
        index_dir / "documents.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(payload, file, indent=2)

    print(f"Total chunks: {len(chunks)}")
    print(f"Embedding shape: {embeddings.shape}")
    print(f"FAISS index type: {type(index).__name__}")
    print(f"Vectors indexed: {index.ntotal}")
    print(f"Embedding dimension: {index.d}")
    print(f"Index saved to: {index_dir}")

    return index, records


def load_vector_index(
    index_dir: Path = INDEX_DIR
):
    """Load an existing trusted local vector index."""

    with open(
        index_dir / "documents.json",
        "r",
        encoding="utf-8"
    ) as file:
        payload = json.load(file)

    if payload["embedding_model"] != EMBEDDING_MODEL:
        raise ValueError("Embedding model mismatch.")

    if (
        not payload["normalized"]
        or payload["similarity_metric"] != "inner_product"
    ):
        raise ValueError("Incompatible index configuration.")

    index = faiss.read_index(
        str(index_dir / "index.faiss")
    )

    documents = payload["documents"]

    if index.ntotal != len(documents):
        raise ValueError("Index and documents mismatch.")

    if index.d != payload["dimension"]:
        raise ValueError("Embedding dimension mismatch.")

    if index.metric_type != faiss.METRIC_INNER_PRODUCT:
        raise ValueError("Similarity metric mismatch.")

    return index, documents


if __name__ == "__main__":

    build_vector_index()

    index, documents = load_vector_index()

    print("\nIndex reloaded successfully.")
    print(f"Loaded vectors: {index.ntotal}")
    print(f"Loaded documents: {len(documents)}")
