"""Reuse an encoder result only within one synchronous retrieval."""
from contextlib import contextmanager
from contextvars import ContextVar


_vectors = ContextVar("retrieval_query_vectors", default=None)


@contextmanager
def query_scope():
    # Each retrieval (including a nested call) owns its own small set of vectors.
    vectors = {}
    token = _vectors.set(vectors)
    try:
        yield
    finally:
        vectors.clear()
        _vectors.reset(token)


def query_vector(encoder, query: str) -> list[float]:
    vectors = _vectors.get()
    if vectors is None:
        return encoder.embed_query(query)
    # Providers may be unhashable. Hold the actual object so its id cannot be reused.
    key = id(encoder), query
    if key not in vectors:
        vectors[key] = encoder, tuple(encoder.embed_query(query))
    # A vector-store adapter may normalize its input in place.
    return list(vectors[key][1])
