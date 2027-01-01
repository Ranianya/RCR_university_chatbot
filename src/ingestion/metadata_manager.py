"""
Étape 2 : association des métadonnées de metadata.csv à chaque chunk.
"""

import csv
import re
from pathlib import Path

from langchain_core.documents import Document


# Colonnes obligatoires de metadata.csv
REQUIRED_COLUMNS = (
    "document_id", "titre", "type", "date_publication",
    "version", "source_url", "fichier",
)

# Titres Markdown de niveau 2 : "## Article 1 — ..."
SECTION_PATTERN = re.compile(r"^##[ \t]+(.+?)[ \t]*$", re.MULTILINE)


def load_metadata(csv_path) -> dict[str, dict[str, str]]:
    """
    Lit metadata.csv et retourne un dictionnaire indexé par nom de fichier :
    {"02_inscriptions.md": {"document_id": "DOC-002", ...}, ...}
    """
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Fichier introuvable : {csv_path}")

    with csv_path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)

        missing = set(REQUIRED_COLUMNS) - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Colonnes manquantes : {sorted(missing)}")

        table = {}
        for line_number, row in enumerate(reader, start=2):
            values = {c: (row[c] or "").strip() for c in REQUIRED_COLUMNS}

            empty = [c for c, value in values.items() if not value]
            if empty:
                raise ValueError(f"Ligne {line_number} : champs vides {empty}")

            # "documents/02_inscriptions.md" -> "02_inscriptions.md"
            filename = Path(values["fichier"]).name
            if filename in table:
                raise ValueError(f"Fichier en double : {filename}")

            table[filename] = values

    return table


def find_sections(document_text: str, start: int, length: int) -> list[str]:
    """
    Retourne les titres des sections dont le chunk contient du texte.
    Un titre seul en fin de chunk (sans contenu) n'est pas compté.
    """
    end = start + length
    headings = list(SECTION_PATTERN.finditer(document_text))
    sections = []

    for i, heading in enumerate(headings):
        body_start = heading.end()
        body_end = (headings[i + 1].start() if i + 1 < len(headings)
                    else len(document_text))

        # Partie du corps de la section présente dans le chunk
        overlap = document_text[max(start, body_start):max(0, min(end, body_end))]
        if overlap.strip():
            sections.append(heading.group(1))

    return sections


def enrich_chunks(
    chunks: list[Document],
    documents: list[Document],
    csv_path,
) -> list[Document]:
    """
    Retourne de nouveaux chunks avec les métadonnées de leur document.
    Les valeurs sont des chaînes ou des entiers (compatible ChromaDB).
    """
    table = load_metadata(csv_path)
    texts = {d.metadata["filename"]: d.page_content for d in documents}

    unknown = sorted(set(texts) - set(table))
    if unknown:
        raise ValueError(f"Documents absents de metadata.csv : {unknown}")

    unused = sorted(set(table) - set(texts))
    if unused:
        raise ValueError(f"Fichiers du CSV non chargés : {unused}")

    enriched = []
    for chunk in chunks:
        filename = chunk.metadata["filename"]
        start = chunk.metadata["start_index"]
        if start < 0:
            raise ValueError(f"Position inconnue pour un chunk de {filename}")

        sections = find_sections(texts[filename], start, len(chunk.page_content))

        metadata = {
            **chunk.metadata,
            **table[filename],   # remplace document_id par DOC-00X
            "section": " | ".join(sections) or "En-tête",
        }
        # Chemin relatif au lieu du chemin local d'un PC
        metadata["source"] = table[filename]["fichier"]

        enriched.append(
            Document(page_content=chunk.page_content, metadata=metadata)
        )

    return enriched
