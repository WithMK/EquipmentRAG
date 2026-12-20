"""Keep provider requests bounded while preserving prepare-before-publish."""
from array import array
from itertools import batched
from math import isfinite
from numbers import Real

from app.embedding.embedding_service import EmbeddingError


def embed_batches(provider, texts, size):
    vectors = []
    for batch in batched(texts, size):
        rows = provider.embed_documents(list(batch))
        if len(rows) != len(batch):
            raise EmbeddingError("Unexpected embedding batch length")
        for row in rows:
            if not len(row) or any(isinstance(n, bool) or not isinstance(n, Real) or not isfinite(n)
                                   for n in row):
                raise EmbeddingError("Invalid embedding values")
            if vectors and len(row) != len(vectors[0]):
                raise EmbeddingError("Inconsistent embedding dimensions")
            # Retain numeric values without a Python float object per coordinate.
            vectors.append(array("d", row))
    return vectors
