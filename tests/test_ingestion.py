
from src.ingestion.document_loader import load_documents
from src.ingestion.chunker import split_documents


# Step 1: Load documents
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CORPUS_PATH = PROJECT_ROOT / "Corpus"

documents = load_documents(str(CORPUS_PATH))

print("\nNumber of documents:", len(documents))


# Step 2: Split documents into chunks
chunks = split_documents(
    documents,
    chunk_size=800,
    chunk_overlap=150
)

print("Number of chunks:", len(chunks))


# Step 3: Display the first chunks
for chunk in chunks[:3]:

    print("\n-----------------------------")
    print("Document:", chunk.metadata["filename"])
    print("Chunk index:", chunk.metadata["chunk_index"])
    print("Start index:", chunk.metadata["start_index"])
    print("Content:")
    print(chunk.page_content)
