
import re

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from transformers import AutoTokenizer

from src.document_loader import load_documents


EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

CHUNK_SIZE = 180
CHUNK_OVERLAP = 25

CLAUSE_PATTERN = re.compile(
    r"^([A-Z]\d+\.\d+)\s+(.+)$",
    re.MULTILINE
)


def clean_text(text: str) -> str:
    """Remove known PDF footer noise."""

    cleaned_lines = []

    for line in text.splitlines():

        line = line.strip()

        if not line:
            continue

        if line.startswith((
            "Training only.",
            "All values, conditions and timelines",
        )):
            continue

        if re.fullmatch(r"\d+\s*/\s*\d+", line):
            continue

        cleaned_lines.append(line)

    return "\n".join(cleaned_lines)


def extract_clauses(text: str) -> list[dict]:
    """Extract complete insurance clauses."""

    matches = list(CLAUSE_PATTERN.finditer(text))

    if not matches:
        raise ValueError("No insurance clauses found.")

    clauses = []

    for i, match in enumerate(matches):

        start = match.end()

        end = (
            matches[i + 1].start()
            if i + 1 < len(matches)
            else len(text)
        )

        content = text[start:end]

        content = " ".join(content.split())

        if content:
            clauses.append({
                "clause_id": match.group(1),
                "heading": match.group(2),
                "content": content
            })

    return clauses


def create_chunks(
    documents: list[Document]
) -> list[Document]:

    tokenizer = AutoTokenizer.from_pretrained(
        EMBEDDING_MODEL
    )

    def count_tokens(text: str) -> int:
        return len(
            tokenizer.encode(
                text,
                add_special_tokens=False
            )
        )

    chunks = []

    for doc in documents:

        cleaned_text = clean_text(doc.page_content)

        clauses = extract_clauses(cleaned_text)

        for clause in clauses:

            heading = (
                f"{clause['clause_id']} "
                f"{clause['heading']}"
            )

            # Reserve space for the heading.
            body_budget = (
                CHUNK_SIZE - count_tokens(heading) - 5
            )

            if body_budget <= CHUNK_OVERLAP:
                raise ValueError("Insufficient chunk budget.")

            splitter = RecursiveCharacterTextSplitter(
                chunk_size=body_budget,
                chunk_overlap=CHUNK_OVERLAP,
                length_function=count_tokens,
                separators=["\n\n", "\n", ". ", " ", ""]
            )

            segments = splitter.split_text(
                clause["content"]
            )

            for i, segment in enumerate(segments):

                chunk_text = f"{heading}\n{segment}"

                metadata = {
                    "document_name":
                        doc.metadata["document_name"],

                    "page_number":
                        doc.metadata["page_number"],

                    "source":
                        doc.metadata["source"],

                    "clause_id":
                        clause["clause_id"],

                    "section":
                        clause["heading"],

                    "chunk_id": (
                        f"{doc.metadata['document_name']}"
                        f":{doc.metadata['page_number']}"
                        f":{clause['clause_id']}:{i}"
                    ),

                    "token_count":
                        count_tokens(chunk_text),

                    "corpus_version": "1.0"
                }

                if metadata["token_count"] > CHUNK_SIZE:
                    raise ValueError("Chunk exceeds token limit.")

                chunks.append(
                    Document(
                        page_content=chunk_text,
                        metadata=metadata
                    )
                )

    return chunks


if __name__ == "__main__":

    documents = load_documents("data/raw")

    chunks = create_chunks(documents)

    token_counts = [
        chunk.metadata["token_count"]
        for chunk in chunks
    ]

    print(f"\nTotal pages: {len(documents)}")
    print(f"Total chunks: {len(chunks)}")

    print(f"Minimum tokens: {min(token_counts)}")
    print(f"Maximum tokens: {max(token_counts)}")

    print(
        f"Average tokens: "
        f"{sum(token_counts) / len(token_counts):.2f}"
    )

    print("\nSample chunk:")
    print(chunks[0].page_content)

    print("\nChunk metadata:")
    print(chunks[0].metadata)
