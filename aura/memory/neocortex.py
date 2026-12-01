import json
import time
from typing import Any, Optional

from aura.config import DB_PATH
from aura.llm.language_model import cosine_similarity
from aura.memory.scoring import parse_embedding, query_terms, semantic_score
from aura.storage.db import BrainDatabase


class Neocortex:
    """Long-term semantic memory storing distilled facts, preferences, and lessons."""

    def __init__(self, db: Optional[BrainDatabase] = None, path: str = DB_PATH):
        self.db = db or BrainDatabase(path)

    def upsert_fact(
        self,
        category: str,
        subject: str,
        fact: str,
        confidence: float = 0.65,
        source_episode_id: Optional[int] = None,
        embedding: Optional[list[float]] = None,
    ) -> int:
        """Store a semantic fact or reinforce an existing near-duplicate fact."""
        cleaned_fact = fact.strip()
        if not cleaned_fact:
            return -1

        existing = self.db.fetchall(
            "SELECT id, fact, confidence, embedding, reinforcement_count FROM semantic_facts WHERE category = ?",
            (category,),
        )
        for row in existing:
            same_text = row["fact"].strip().lower() == cleaned_fact.lower()
            vec = parse_embedding(row["embedding"])
            sim = (
                cosine_similarity(embedding, vec)
                if (embedding and vec and len(embedding) == len(vec))
                else 0.0
            )
            if same_text or sim >= 0.90:
                new_conf = min(0.99, max(float(row["confidence"]), confidence) + 0.05)
                self.db.execute(
                    """
                    UPDATE semantic_facts
                    SET confidence = ?, reinforcement_count = reinforcement_count + 1, ts = ?
                    WHERE id = ?
                    """,
                    (new_conf, time.time(), row["id"]),
                )
                return int(row["id"])

        emb_json = json.dumps(embedding) if embedding else None
        return self.db.execute(
            """
            INSERT INTO semantic_facts(
                ts, category, subject, fact, confidence, source_episode_id, embedding, reinforcement_count
            ) VALUES (?, ?, ?, ?, ?, ?, ?, 1)
            """,
            (
                time.time(),
                category,
                subject.strip() or "general",
                cleaned_fact,
                max(0.1, min(0.99, float(confidence))),
                source_episode_id,
                emb_json,
            ),
        )

    def retrieve(
        self,
        query: str,
        limit: int = 4,
        query_embedding: Optional[list[float]] = None,
    ) -> list[dict[str, Any]]:
        terms = query_terms(query)
        rows = self.db.fetchall(
            """
            SELECT id, ts, category, subject, fact, confidence, reinforcement_count, embedding
            FROM semantic_facts
            ORDER BY confidence DESC, ts DESC
            LIMIT 300
            """
        )
        scored: list[tuple[float, Any]] = []
        for row in rows:
            target = f"{row['category']} {row['subject']} {row['fact']}"
            sim = semantic_score(query_embedding, row["embedding"], terms, target)
            if sim < 0.08:
                continue
            conf = float(row["confidence"])
            reinforce = min(0.10, int(row["reinforcement_count"]) * 0.02)
            scored.append((sim * 0.70 + conf * 0.25 + reinforce, row))

        scored.sort(key=lambda item: item[0], reverse=True)
        return [
            {
                "id": row["id"],
                "category": row["category"],
                "subject": row["subject"],
                "fact": row["fact"],
                "confidence": round(float(row["confidence"]), 3),
                "reinforcement_count": row["reinforcement_count"],
                "score": round(score, 4),
            }
            for score, row in scored[:limit]
        ]

    def list_facts(self, limit: int = 12) -> list[dict[str, Any]]:
        rows = self.db.fetchall(
            """
            SELECT id, category, subject, fact, confidence, reinforcement_count
            FROM semantic_facts
            ORDER BY confidence DESC, reinforcement_count DESC, ts DESC
            LIMIT ?
            """,
            (limit,),
        )
        return [dict(r) for r in rows]

