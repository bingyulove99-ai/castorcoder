"""Hybrid lexical/vector retrieval with TimelyRAG-style temporal reranking.

Stage one fuses BM25 and vector rankings with reciprocal rank fusion.  Stage
two, used whenever the query names a time (or the caller passes ``as_of``),
reranks the candidate pool with

    score = (1 - alpha) * semantic + alpha * temporal

and can pull archived revisions that were valid at the requested date.  A
candidate whose content first appeared after the query time is dropped, which
is the insertion-time causality constraint from TimelyRAG.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..ranking import rrf_fuse
from .chunker import Chunk
from .store import CodeStore
from .temporal import (
    combine_scores,
    format_interval,
    resolve_context,
    temporal_compatibility,
    temporal_weight,
)

_CAUSALITY_SLACK = 1.0


@dataclass(frozen=True)
class SearchHit:
    chunk: Chunk
    score: float
    sources: tuple[str, ...]
    semantic_score: float | None = None
    temporal_score: float | None = None

    @property
    def location(self) -> str:
        return f"{self.chunk.path}:{self.chunk.start_line}-{self.chunk.end_line}"


def hybrid_search(
    store: CodeStore,
    query: str,
    *,
    k: int = 8,
    candidates: int = 50,
    path_prefix: str | None = None,
    mode: str = "hybrid",
    exclude_prefixes: tuple[str, ...] | list[str] = (),
    as_of: str | float | int | None = None,
    temporal: bool | None = None,
    now: float | None = None,
) -> list[SearchHit]:
    """Fuse BM25 and vector rankings, then return the best ``k`` chunks.

    ``mode`` accepts ``hybrid``, ``bm25``, ``vector`` and ``temporal``.  The
    last one is ``hybrid`` with temporal reranking forced on; plain modes keep
    their historical behaviour unless the query itself names a time.
    """

    text = query.strip()
    if not text:
        return []

    context = resolve_context(text, as_of=as_of, now=now)
    base_mode = "hybrid" if mode == "temporal" else mode
    if temporal is False:
        forced = False
        use_temporal = False
    else:
        forced = mode == "temporal" if temporal is None else bool(temporal)
        use_temporal = context.explicit or forced
    target = context.query_time if use_temporal else None
    search_text = context.cleaned_text if (use_temporal and context.explicit) else text
    search_text = (search_text or text).strip()

    lexical: list[str] = []
    vector_ranking: list[str] = []
    lexical_history: list[str] = []
    vector_history: list[str] = []
    query_vector: list[float] | None = None

    if base_mode != "vector":
        lexical = store.search_lexical(search_text, limit=candidates)
    if base_mode != "bm25":
        query_vector = store.embedder.embed([search_text])[0]
        vector_ranking = store.search_vectors(query_vector, limit=candidates)

    if target is not None:
        if base_mode != "vector":
            lexical_history = store.search_versions_lexical(
                search_text, as_of=target, limit=candidates
            )
        if base_mode != "bm25" and query_vector:
            vector_history = store.search_versions_vectors(
                query_vector, as_of=target, limit=candidates
            )

    lexical_all = lexical + lexical_history
    vector_all = vector_ranking + vector_history

    if base_mode == "bm25":
        scores = {
            identifier: float(len(lexical_all) - rank)
            for rank, identifier in enumerate(lexical_all)
        }
    elif base_mode == "vector":
        scores = {
            identifier: float(len(vector_all) - rank)
            for rank, identifier in enumerate(vector_all)
        }
    else:
        scores = rrf_fuse(
            [lexical_all, vector_all],
            weights=[1.0, getattr(store.embedder, "semantic_weight", 1.0)],
        )
    if not scores:
        return []

    ordered = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    ordered = ordered[: max(k, candidates)]
    by_id = store.get_chunk_map([identifier for identifier, _ in ordered])

    hits: list[SearchHit] = []
    if target is None:
        for identifier, score in ordered:
            chunk = by_id.get(identifier)
            if chunk is None or not _accepts(chunk, path_prefix, exclude_prefixes):
                continue
            hits.append(
                SearchHit(
                    chunk=chunk,
                    score=score,
                    sources=_sources(identifier, lexical_all, vector_all),
                )
            )
            if len(hits) >= k:
                break
        return hits

    alpha = temporal_weight(context)
    max_semantic = max(scores.values()) or 1.0
    reranked: list[tuple[float, float, float, str, Chunk]] = []
    for identifier, score in ordered:
        chunk = by_id.get(identifier)
        if chunk is None or not _accepts(chunk, path_prefix, exclude_prefixes):
            continue
        if (
            chunk.valid_from is not None
            and chunk.valid_from > target + _CAUSALITY_SLACK
        ):
            # The content did not exist yet at the requested time.
            continue
        semantic = float(score) / max_semantic
        temporal_score = temporal_compatibility(
            target, chunk.valid_from, chunk.valid_to, context.granularity
        )
        final = combine_scores(semantic, temporal_score, alpha)
        reranked.append((final, semantic, temporal_score, identifier, chunk))

    reranked.sort(key=lambda item: (item[0], item[1], item[3]), reverse=True)
    for final, semantic, temporal_score, identifier, chunk in reranked[:k]:
        hits.append(
            SearchHit(
                chunk=chunk,
                score=final,
                sources=_sources(identifier, lexical_all, vector_all),
                semantic_score=semantic,
                temporal_score=temporal_score,
            )
        )
    return hits


def _sources(
    identifier: str,
    lexical: list[str],
    vector: list[str],
) -> tuple[str, ...]:
    sources = []
    if identifier in lexical:
        sources.append("bm25")
    if identifier in vector:
        sources.append("vector")
    return tuple(sources)


def _accepts(
    chunk: Chunk,
    path_prefix: str | None,
    exclude_prefixes: tuple[str, ...] | list[str],
) -> bool:
    if path_prefix and not chunk.path.startswith(path_prefix):
        return False
    if exclude_prefixes:
        return not any(
            chunk.path.startswith(prefix) for prefix in exclude_prefixes
        )
    return True


def render_hits(hits: list[SearchHit], *, max_chars: int = 6_000) -> str:
    if not hits:
        return "No matching code found. Try a broader query or build the index with /index."

    parts: list[str] = []
    used = 0
    for index, hit in enumerate(hits, start=1):
        symbol = f" ({hit.chunk.symbol})" if hit.chunk.symbol else ""
        header = (
            f"[{index}] {hit.location}{symbol} "
            f"score={hit.score:.4f} sources={','.join(hit.sources)}"
        )
        if hit.chunk.historical:
            header += (
                f" historical={format_interval(hit.chunk.valid_from, hit.chunk.valid_to)}"
            )
        if hit.temporal_score is not None:
            header += f" temporal={hit.temporal_score:.2f}"
        budget = max_chars - used - len(header) - 8
        if budget <= 0:
            parts.append("... (result budget exhausted)")
            break
        body = hit.chunk.content
        if len(body) > budget:
            body = body[:budget] + "\n... (chunk truncated)"
        block = f"{header}\n{body}"
        parts.append(block)
        used += len(block) + 2
    return "\n\n".join(parts)
