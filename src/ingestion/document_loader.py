
from pathlib import Path
import re

from langchain_core.documents import Document


def clean_text(text: str) -> str:
    """
    Clean Markdown text without removing its structure.
    """

    # Remove UTF-8 BOM if present
    text = text.replace("\ufeff", "")

    # Normalize line endings
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # Remove trailing spaces from each line
    lines = [line.rstrip() for line in text.split("\n")]
    text = "\n".join(lines)

    # Replace multiple empty lines with a maximum of two
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def load_documents(corpus_path: str) -> list[Document]:
    """
    Load all Markdown documents from the corpus directory.

    Returns a list of LangChain Document objects.
    """

    corpus_dir = Path(corpus_path)

    if not corpus_dir.exists():
        raise FileNotFoundError(
            f"Corpus directory not found: {corpus_path}"
        )

    documents = []

    # Search for all Markdown files, including subdirectories
    markdown_files = sorted(corpus_dir.rglob("*.md"))

    for file_path in markdown_files:

        # Read the Markdown file
        try:
            text = file_path.read_text(encoding="utf-8-sig")
        except UnicodeDecodeError:
            text = file_path.read_text(encoding="utf-16")

        # Clean its content
        text = clean_text(text)

        # Skip empty documents
        if not text:
            continue

        # Create metadata
        metadata = {
            "source": str(file_path),
            "filename": file_path.name,
            "document_id": file_path.stem
        }

        # Create a LangChain Document
        document = Document(
            page_content=text,
            metadata=metadata
        )

        documents.append(document)

    print(f"Loaded {len(documents)} Markdown documents.")

    return documents
