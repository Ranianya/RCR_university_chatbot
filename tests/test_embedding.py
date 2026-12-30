
import numpy as np
import pytest

from src.embeddings.embedding_model import EmbeddingGenerator


class FakeModel:

    max_seq_length = 128

    def get_sentence_embedding_dimension(self):
        return 384

    def encode(
        self,
        texts,
        batch_size=None,
        show_progress_bar=False,
        convert_to_numpy=True,
        normalize_embeddings=True
    ):

        if isinstance(texts, str):
            texts = [texts]

        vectors = np.ones(
            (len(texts), 384),
            dtype=np.float32
        )

        if normalize_embeddings:
            vectors = vectors / np.linalg.norm(
                vectors,
                axis=1,
                keepdims=True
            )

        return vectors


@pytest.fixture
def generator():

    instance = EmbeddingGenerator.__new__(
        EmbeddingGenerator
    )

    instance.model = FakeModel()
    instance.model_name = "fake-model"
    instance.batch_size = 32
    instance.embedding_dimension = 384
    instance.max_seq_length = 128

    return instance


def test_generate_embeddings(generator):

    chunks = [
        {
            "id": "chunk_1",
            "text": "University registration"
        },
        {
            "id": "chunk_2",
            "text": "University scholarships"
        }
    ]

    results = generator.generate_embeddings(
        chunks,
        check_tokens=False
    )

    assert len(results) == 2
    assert len(results[0]["embedding"]) == 384
    assert results[0]["id"] == "chunk_1"


def test_metadata_preservation(generator):

    chunks = [
        {
            "id": "chunk_1",
            "text": "Registration information",
            "metadata": {
                "source": "02_inscriptions.md"
            }
        }
    ]

    results = generator.generate_embeddings(
        chunks,
        check_tokens=False
    )

    assert results[0]["metadata"]["source"] == (
        "02_inscriptions.md"
    )


def test_empty_input(generator):

    with pytest.raises(ValueError):
        generator.generate_embeddings([])


def test_empty_text(generator):

    chunks = [
        {
            "id": "chunk_1",
            "text": "   "
        }
    ]

    with pytest.raises(ValueError):
        generator.generate_embeddings(
            chunks,
            check_tokens=False
        )


def test_duplicate_ids(generator):

    chunks = [
        {"id": "same", "text": "First chunk"},
        {"id": "same", "text": "Second chunk"}
    ]

    with pytest.raises(ValueError):
        generator.generate_embeddings(
            chunks,
            check_tokens=False
        )


def test_query_embedding(generator):

    vector = generator.embed_query(
        "How can I register?"
    )

    assert len(vector) == 384
    assert np.isclose(np.linalg.norm(vector), 1.0)


def test_invalid_query(generator):

    with pytest.raises(ValueError):
        generator.embed_query("")


def test_validation(generator):

    chunks = [
        {
            "id": "chunk_1",
            "text": "Registration"
        }
    ]

    results = generator.generate_embeddings(
        chunks,
        check_tokens=False
    )

    assert generator.validate_embeddings(
        chunks,
        results
    )
