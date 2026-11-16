"""Local code index: AST-aware chunking, SQLite FTS5 and hybrid retrieval."""

from .chunker import Chunk, chunk_file
from .embedder import Embedder, HashingEmbedder, OpenAIEmbedder, make_embedder
from .indexer import CodeIndex, IndexStats
from .retriever import SearchHit, hybrid_search, render_hits
from .store import CodeStore
from .temporal import (
    TemporalContext,
    parse_as_of,
    parse_temporal_context,
    resolve_context,
    temporal_compatibility,
    temporal_weight,
)

__all__ = [
    "Chunk",
    "CodeIndex",
    "CodeStore",
    "Embedder",
    "HashingEmbedder",
    "IndexStats",
    "OpenAIEmbedder",
    "SearchHit",
    "TemporalContext",
    "chunk_file",
    "hybrid_search",
    "make_embedder",
    "parse_as_of",
    "parse_temporal_context",
    "render_hits",
    "resolve_context",
    "temporal_compatibility",
    "temporal_weight",
]
