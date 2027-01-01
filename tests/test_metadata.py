from pathlib import Path

from src.ingestion.chunker import split_documents
from src.ingestion.document_loader import load_documents
from src.ingestion.metadata_manager import (
    enrich_chunks, find_sections, load_metadata,
)

ROOT = Path(__file__).resolve().parents[1]
CSV_PATH = ROOT / "corpus" / "metadata.csv"
DOCS_PATH = ROOT / "corpus" / "documents"


def test_load_metadata():
    table = load_metadata(CSV_PATH)
    assert len(table) == 10
    assert table["02_inscriptions.md"]["document_id"] == "DOC-002"


def test_heading_without_body_is_ignored():
    text = "## A\n\ncontenu\n\n## B\n\nsuite"
    cut = text.index("## B") + len("## B")
    assert find_sections(text, 0, cut) == ["A"]


def test_every_chunk_is_enriched():
    documents = load_documents(str(DOCS_PATH))
    chunks = split_documents(documents, chunk_size=400, chunk_overlap=75)
    enriched = enrich_chunks(chunks, documents, CSV_PATH)

    assert len(enriched) == len(chunks)
    for chunk in enriched:
        assert chunk.metadata["document_id"].startswith("DOC-")
        assert chunk.metadata["section"]
        assert all(isinstance(v, (str, int)) for v in chunk.metadata.values())
