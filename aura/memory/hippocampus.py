import json
import time
from typing import Any, Optional

from aura.config import DB_PATH
from aura.memory.scoring import query_terms, recency_decay, semantic_score
from aura.storage.db import BrainDatabase


class Hippocampus:
    """Episodic memory with semantic embeddings, mood-congruence, and reconsolidation."""

    def __init__(self, db: Optional[BrainDatabase] = None, path: str = DB_PATH):
        self.db = db or BrainDatabase(path)

    def store(
        self,
        user_text: str,
        assistant_text: str,
        appraisal: dict[str, Any],
        importance: float,
        embedding: Optional[list[float]] = None,
    ) -> int:
        affect = appraisal.get("affect") or {}
        valence = float(affect.get("valence", appraisal.get("outcome_appraisal", 0.0)))
        arousal = float(affect.get("arousal", 0.1))
        emb_json = json.dumps(embedding) if embedding else None
        return self.db.execute(
            """
            INSERT INTO episodes(
                ts, user_text, assistant_text, appraisal, importance,
                valence, arousal, embedding, recall_count, last_recalled_ts, consolidated
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0, NULL, 0)
            """,
            (
                time.time(),
                user_text,
                assistant_text,
                json.dumps(appraisal),
                float(importance),
                valence,
                arousal,
                emb_json,
            ),
        )

    def retrieve(
        self,
        query: str,
        limit: int = 5,
        query_embedding: Optional[list[float]] = None,
        affect: Optional[dict[str, float]] = None,
    ) -> list[dict[str, Any]]:
        terms = query_terms(query)
        rows = self.db.fetchall(
            """
            SELECT id, ts, user_text, assistant_text, appraisal, importance,
                   valence, arousal, embedding, recall_count
            FROM episodes
            ORDER BY ts DESC
            LIMIT 500
            """
        )
        cur_valence = float((affect or {}).get("valence", 0.0))
        cur_caution = float((affect or {}).get("caution", 0.0))

        scored: list[tuple[float, Any]] = []
        for row in rows:
            combined_text = f"{row['user_text']} {row['assistant_text']}"
            sim = semantic_score(query_embedding, row["embedding"], terms, combined_text)
            if sim < 0.08:
                continue

            recency = recency_decay(float(row["ts"]), half_life_hours=72.0)
            imp = float(row["importance"])
            ep_valence = float(row["valence"])
            ep_arousal = float(row["arousal"])

            # Mood-congruent recall: negative/cautious states bias toward warning episodes;
            # positive states favor constructive memories.
            mood_align = 0.0
            if cur_caution > 0.3 and ep_valence < 0:
                mood_align += 0.12 * cur_caution
            elif cur_valence != 0.0 and (cur_valence * ep_valence) > 0:
                mood_align += 0.08 * min(abs(cur_valence), abs(ep_valence))

            reconsolidation_bonus = min(0.12, int(row["recall_count"]) * 0.02)
            score = (
                sim * 0.55
                + imp * 0.20
                + recency * 0.15
                + ep_arousal * 0.05
                + mood_align
                + reconsolidation_bonus
            )
            scored.append((score, row))

        scored.sort(key=lambda item: item[0], reverse=True)
        winners = scored[:limit]

        # Reconsolidation: recalling an episode strengthens its recall counter.
        now = time.time()
        for _, row in winners:
            self.db.execute(
                "UPDATE episodes SET recall_count = recall_count + 1, last_recalled_ts = ? WHERE id = ?",
                (now, row["id"]),
            )

        return [
            {
                "id": row["id"],
                "ts": row["ts"],
                "user": row["user_text"],
                "assistant": row["assistant_text"],
                "appraisal": json.loads(row["appraisal"]),
                "importance": row["importance"],
                "valence": row["valence"],
                "arousal": row["arousal"],
                "recall_count": int(row["recall_count"]) + 1,
                "score": round(score, 4),
            }
            for score, row in winners
        ]

    def recent(self, limit: int = 8) -> list[dict[str, Any]]:
        rows = self.db.fetchall(
            """
            SELECT id, ts, user_text, assistant_text, importance, valence, arousal, consolidated
            FROM episodes
            ORDER BY ts DESC
            LIMIT ?
            """,
            (limit,),
        )
        return [dict(r) for r in rows]

    def unconsolidated(self, limit: int = 12) -> list[dict[str, Any]]:
        rows = self.db.fetchall(
            """
            SELECT id, ts, user_text, assistant_text, appraisal, importance, valence, arousal
            FROM episodes
            WHERE consolidated = 0
            ORDER BY importance DESC, ts ASC
            LIMIT ?
            """,
            (limit,),
        )
        return [dict(r) for r in rows]

    def mark_consolidated(self, episode_ids: list[int]) -> None:
        if not episode_ids:
            return
        placeholders = ",".join("?" for _ in episode_ids)
        self.db.execute(
            f"UPDATE episodes SET consolidated = 1 WHERE id IN ({placeholders})",
            tuple(episode_ids),
        )
