
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document


# Chunking configuration
CHUNK_SIZE = 800
CHUNK_OVERLAP = 150


def split_documents(
    documents: list[Document],
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP
) -> list[Document]:
    """
    Split documents into smaller chunks.

    Metadata from the original documents is preserved.
    """

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")

    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError(
            "chunk_overlap must be >= 0 and smaller than chunk_size."
        )

    # Initialize the text splitter
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", " ", ""],
        add_start_index=True
    )

    # Split documents into chunks
    chunks = text_splitter.split_documents(documents)

    # Add a unique chunk index within each document
    counters = {}

    for chunk in chunks:
        document_id = chunk.metadata["document_id"]

        chunk_index = counters.get(document_id, 0)

        chunk.metadata["chunk_index"] = chunk_index

        counters[document_id] = chunk_index + 1

    print(f"Created {len(chunks)} chunks.")

    return chunks
