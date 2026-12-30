
import sys
from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_PATH = PROJECT_ROOT / "src"

if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from ingestion.document_loader import load_documents
from ingestion.chunker import split_documents
from embedding_model import EmbeddingGenerator


OUTPUT_PATH = PROJECT_ROOT / "data" / "embeddings.jsonl"
CORPUS_PATH = PROJECT_ROOT / "corpus" / "documents"


def main():

    # 1. Load documents using Part 1
    print("\nLoading documents...")

    documents = load_documents(str(CORPUS_PATH))

    if not documents:
        raise ValueError("No documents were loaded.")

    # 2. Split documents into chunks using Part 1
    print("\nSplitting documents into chunks...")

    chunks = split_documents(documents,chunk_size=400,
    chunk_overlap=75)

    if not chunks:
        raise ValueError("No chunks were generated.")

    # 3. Assign unique IDs while preserving metadata
    for chunk in chunks:
        document_id = chunk.metadata["document_id"]
        chunk_index = chunk.metadata["chunk_index"]

        chunk.metadata["chunk_id"] = (
            f"{document_id}_chunk_{chunk_index}"
        )

    print(f"\nTotal chunks: {len(chunks)}")

    # 4. Initialize embedding model
    print("\nLoading embedding model...")

    generator = EmbeddingGenerator(batch_size=32)

    # 5. Generate embeddings
    embedded_chunks = generator.generate_embeddings(
        chunks,
        check_tokens=True
    )

    # 6. Validate embeddings
    generator.validate_embeddings(
        chunks,
        embedded_chunks
    )

    # 7. Save embeddings
    generator.save_embeddings(
        embedded_chunks,
        str(OUTPUT_PATH)
    )

    print("\nPart 3 completed successfully.")
    print(f"Documents: {len(documents)}")
    print(f"Chunks: {len(chunks)}")
    print(f"Embeddings: {len(embedded_chunks)}")
    print(f"Output: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
