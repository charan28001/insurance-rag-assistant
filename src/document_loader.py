
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document


def load_documents(data_dir: str) -> list[Document]:
    """Load PDF documents and enrich page-level metadata."""

    directory = Path(data_dir)

    if not directory.is_dir():
        raise FileNotFoundError(
            f"Data directory not found: {directory}"
        )

    pdf_files = sorted(directory.glob("*.pdf"))

    if not pdf_files:
        raise ValueError("No PDF files found in the directory.")

    documents = []

    for pdf_file in pdf_files:
        loader = PyPDFLoader(str(pdf_file), mode="page")
        pages = loader.load()

        for page in pages:

            if not page.page_content.strip():
                continue

            page.metadata["document_name"] = pdf_file.name
            page.metadata["page_number"] = (
                page.metadata["page"] + 1
            )

            documents.append(page)

        print(f"Loaded {pdf_file.name}: {len(pages)} pages")

    if not documents:
        raise ValueError("No extractable text found in the PDFs.")

    return documents


if __name__ == "__main__":

    documents = load_documents("data/raw")

    print(f"\nTotal non-empty pages: {len(documents)}")

    print("\nSample content:")
    print(documents[0].page_content[:1000])

    print("\nSample metadata:")
    print(documents[0].metadata)
