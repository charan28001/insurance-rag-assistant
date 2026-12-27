
import numpy as np

from sentence_transformers import SentenceTransformer

from src.chunking import EMBEDDING_MODEL


def load_embedding_model() -> SentenceTransformer:
    """Load the local sentence embedding model."""

    model = SentenceTransformer(
        EMBEDDING_MODEL,
        device="cpu"
    )

    return model


def generate_embeddings(
    texts: list[str],
    model: SentenceTransformer
) -> np.ndarray:
    """Generate normalized text embeddings."""

    if not texts:
        raise ValueError("No text provided for embedding.")

    embeddings = model.encode(
        texts,
        batch_size=32,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False
    )

    return np.ascontiguousarray(
        embeddings,
        dtype=np.float32
    )


if __name__ == "__main__":

    model = load_embedding_model()

    texts = [
        "What is covered under motor insurance?",
        "Vehicle damage caused by accidental collision",
        "What is the capital of India?"
    ]

    embeddings = generate_embeddings(texts, model)

    print("Embedding shape:", embeddings.shape)

    print("Vector norms:", np.linalg.norm(
        embeddings, axis=1
    ))

    print("Similarity matrix:")
    print(embeddings @ embeddings.T)
