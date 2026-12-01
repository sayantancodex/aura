import json
import math
import time
from typing import Optional

from aura.llm.language_model import cosine_similarity


def query_terms(text: str) -> set[str]:
    """Extract normalized content terms (length > 2) for lexical overlap scoring."""
    return {
        w.lower().strip(".,!?;:'\"()[]{}")
        for w in text.split()
        if len(w.strip(".,!?;:'\"()[]{}")) > 2
    }


def lexical_overlap(terms: set[str], target_text: str) -> float:
    """Normalized fraction of query terms present in target_text."""
    if not terms:
        return 0.0
    lowered = target_text.lower()
    hits = sum(1 for term in terms if term in lowered)
    return hits / len(terms)


def parse_embedding(raw: Optional[str]) -> Optional[list[float]]:
    """Safely deserialize a JSON-encoded embedding vector."""
    if not raw:
        return None
    try:
        vec = json.loads(raw)
        if isinstance(vec, list) and vec:
            return [float(x) for x in vec]
    except (json.JSONDecodeError, TypeError, ValueError):
        return None
    return None


def semantic_score(
    query_vec: Optional[list[float]],
    item_vec_raw: Optional[str],
    terms: set[str],
    target_text: str,
) -> float:
    """Blend vector cosine similarity and lexical overlap into [0, 1]."""
    lex = lexical_overlap(terms, target_text)
    item_vec = parse_embedding(item_vec_raw)
    if query_vec and item_vec and len(query_vec) == len(item_vec):
        cos = max(0.0, cosine_similarity(query_vec, item_vec))
        return min(1.0, 0.7 * cos + 0.3 * lex)
    return lex


def recency_decay(ts: float, half_life_hours: float = 48.0) -> float:
    """Exponential recency weight in (0, 1]."""
    age_hours = max(0.0, (time.time() - ts) / 3600.0)
    return math.exp(-age_hours / max(1.0, half_life_hours))

