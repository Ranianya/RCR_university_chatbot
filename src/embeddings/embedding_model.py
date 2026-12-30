
from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any, Optional

import numpy as np
from sentence_transformers import SentenceTransformer


DEFAULT_MODEL = (
    "sentence-transformers/"
    "paraphrase-multilingual-MiniLM-L12-v2"
)


class EmbeddingGenerator:
    """
    Generates normalized embeddings for document chunks
    and user queries using Sentence Transformers.
    """

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        device: Optional[str] = None,
        batch_size: int = 32,
    ):
        self.model_name = model_name
        self.batch_size = batch_size

        if device:
            self.model = SentenceTransformer(
                model_name,
                device=device
            )
        else:
            self.model = SentenceTransformer(model_name)

        self.embedding_dimension = (
            self.model.get_sentence_embedding_dimension()
        )
        self.max_seq_length = self.model.max_seq_length

        print(f"Model loaded: {self.model_name}")
        print(f"Embedding dimension: {self.embedding_dimension}")
        print(f"Maximum sequence length: {self.max_seq_length}")

    # 1. Extract text, ID and metadata from a chunk

    @staticmethod
    def _prepare_chunk(chunk: Any, index: int) -> dict:

        if isinstance(chunk, str):
            text = chunk
            chunk_id = f"chunk_{index}"
            metadata = {}

        elif isinstance(chunk, dict):
            text = chunk.get("text")

            if text is None:
                text = chunk.get("page_content")

            if text is None:
                raise ValueError(
                    f"Chunk {index} has no text or page_content."
                )

            chunk_id = chunk.get("id", f"chunk_{index}")
            metadata = chunk.get("metadata") or {}

        elif hasattr(chunk, "page_content"):
            text = chunk.page_content
            metadata = getattr(chunk, "metadata", {}) or {}

            chunk_id = metadata.get(
                "chunk_id",
                metadata.get("id", f"chunk_{index}")
            )

        else:
            raise TypeError(
                f"Unsupported chunk type at index {index}: "
                f"{type(chunk)}"
            )

        if not isinstance(text, str) or not text.strip():
            raise ValueError(
                f"Chunk {index} contains empty or invalid text."
            )

        if not isinstance(metadata, dict):
            raise TypeError(
                f"Metadata of chunk {index} must be a dictionary."
            )

        if not isinstance(chunk_id, str) or not chunk_id.strip():
            raise ValueError(
                f"Chunk {index} has an invalid ID."
            )

        return {
            "id": chunk_id,
            "text": text.strip(),
            "metadata": metadata.copy()
        }

    # 2. Check token lengths

    def check_token_lengths(self, texts: list[str]) -> dict:

        tokenizer = self.model.tokenizer
        lengths = []

        for text in texts:
            tokens = tokenizer(
                text,
                add_special_tokens=True,
                truncation=False
            )["input_ids"]

            lengths.append(len(tokens))

        exceeding = sum(
            length > self.max_seq_length
            for length in lengths
        )

        report = {
            "number_of_chunks": len(texts),
            "maximum_token_length": max(lengths, default=0),
            "model_max_sequence_length": self.max_seq_length,
            "chunks_exceeding_limit": exceeding
        }

        print("\nToken length report")
        print("-------------------")

        for key, value in report.items():
            print(f"{key}: {value}")

        if exceeding:
            warnings.warn(
                f"{exceeding} chunk(s) exceed the model's "
                f"maximum sequence length of {self.max_seq_length}. "
                "Some tokens may be truncated."
            )

        return report

    # 3. Generate document embeddings

    def generate_embeddings(
        self,
        chunks: list,
        batch_size: Optional[int] = None,
        check_tokens: bool = True
    ) -> list[dict]:

        if not chunks:
            raise ValueError("No chunks provided.")

        prepared_chunks = [
            self._prepare_chunk(chunk, index)
            for index, chunk in enumerate(chunks)
        ]

        ids = [chunk["id"] for chunk in prepared_chunks]

        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate chunk IDs detected.")

        texts = [chunk["text"] for chunk in prepared_chunks]

        if check_tokens:
            self.check_token_lengths(texts)

        print(f"\nGenerating embeddings for {len(texts)} chunks...")

        vectors = self.model.encode(
            texts,
            batch_size=batch_size or self.batch_size,
            show_progress_bar=True,
            convert_to_numpy=True,
            normalize_embeddings=True
        )

        vectors = np.asarray(vectors, dtype=np.float32)

        if vectors.ndim == 1:
            vectors = vectors.reshape(1, -1)

        if vectors.shape != (
            len(prepared_chunks),
            self.embedding_dimension
        ):
            raise ValueError("Generated embeddings have an invalid shape.")

        results = []

        for chunk, vector in zip(prepared_chunks, vectors):
            results.append({
                "id": chunk["id"],
                "text": chunk["text"],
                "metadata": chunk["metadata"],
                "embedding": vector.tolist()
            })

        print(f"Generated {len(results)} embeddings.")

        return results

    # 4. Generate a user question embedding

    def embed_query(self, question: str) -> list[float]:

        if not isinstance(question, str) or not question.strip():
            raise ValueError(
                "Question must be a non-empty string."
            )

        vector = self.model.encode(
            question.strip(),
            convert_to_numpy=True,
            normalize_embeddings=True
        )

        vector = np.asarray(vector, dtype=np.float32)

        if vector.ndim == 2 and vector.shape[0] == 1:
            vector = vector[0]

        if vector.ndim != 1 or len(vector) != self.embedding_dimension:
            raise ValueError("Invalid query embedding shape.")

        return vector.tolist()

    # 5. Validate generated embeddings

    def validate_embeddings(
        self,
        chunks: list,
        results: list[dict]
    ) -> bool:

        if len(chunks) != len(results):
            raise ValueError(
                "Number of embeddings does not match "
                "the number of input chunks."
            )

        ids = []

        for index, item in enumerate(results):

            if not item.get("id"):
                raise ValueError(f"Missing ID at index {index}.")

            ids.append(item["id"])

            vector = np.asarray(
                item.get("embedding"),
                dtype=np.float32
            )

            if vector.shape != (self.embedding_dimension,):
                raise ValueError(
                    f"Incorrect vector dimension for {item['id']}."
                )

            if not np.isfinite(vector).all():
                raise ValueError(
                    f"Invalid numerical values in {item['id']}."
                )

            if not np.isclose(
                np.linalg.norm(vector),
                1.0,
                atol=1e-4
            ):
                raise ValueError(
                    f"Vector is not normalized: {item['id']}."
                )

            if not isinstance(item.get("text"), str):
                raise ValueError(f"Missing text for {item['id']}.")

            if not isinstance(item.get("metadata"), dict):
                raise ValueError(f"Invalid metadata for {item['id']}.")

        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate embedding IDs detected.")

        print("\nEmbedding validation successful.")
        print(f"Validated embeddings: {len(results)}")
        print(f"Vector dimension: {self.embedding_dimension}")

        return True

    # 6. Save embeddings as JSONL

    @staticmethod
    def save_embeddings(
        results: list[dict],
        output_path: str = "data/embeddings.jsonl"
    ) -> None:

        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)

        with path.open("w", encoding="utf-8") as file:
            for item in results:
                file.write(
                    json.dumps(item, ensure_ascii=False) + "\n"
                )

        print(f"Embeddings saved to: {path}")

    # 7. Load previously generated embeddings

    @staticmethod
    def load_embeddings(
        input_path: str = "data/embeddings.jsonl"
    ) -> list[dict]:

        path = Path(input_path)

        if not path.exists():
            raise FileNotFoundError(
                f"Embedding file not found: {path}"
            )

        results = []

        with path.open("r", encoding="utf-8") as file:
            for line in file:
                if line.strip():
                    results.append(json.loads(line))

        print(f"Loaded {len(results)} embeddings.")

        return results
