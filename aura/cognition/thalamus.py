from typing import Any

from aura.config import MAX_WORKSPACE_ITEMS, SALIENCE_THRESHOLD


class Thalamus:
    """Attention and salience gate filtering signals competing for the Global Workspace."""

    def gate(
        self,
        memories: list[dict[str, Any]],
        facts: list[dict[str, Any]],
        background_thoughts: list[dict[str, Any]],
        appraisal: dict[str, Any],
        drives: dict[str, float],
        salience_threshold: float = SALIENCE_THRESHOLD,
        max_items: int = MAX_WORKSPACE_ITEMS,
    ) -> dict[str, Any]:
        candidates: list[dict[str, Any]] = []
        importance = float(appraisal.get("importance", 0.0))

        for mem in memories:
            sal = min(1.0, float(mem.get("score", 0.3)) + abs(float(mem.get("valence", 0.0))) * 0.1)
            candidates.append(
                {
                    "source": "hippocampus",
                    "salience": round(sal, 4),
                    "id": mem.get("id"),
                    "user": mem.get("user", ""),
                    "assistant": mem.get("assistant", ""),
                    "valence": mem.get("valence", 0.0),
                }
            )

        for fact in facts:
            sal = min(1.0, float(fact.get("score", 0.35)) + float(fact.get("confidence", 0.5)) * 0.1)
            candidates.append(
                {
                    "source": "neocortex",
                    "salience": round(sal, 4),
                    "category": fact.get("category"),
                    "subject": fact.get("subject"),
                    "fact": fact.get("fact"),
                    "confidence": fact.get("confidence"),
                }
            )

        for thought in background_thoughts:
            sal = min(1.0, float(thought.get("salience", 0.4)) + importance * 0.1)
            candidates.append(
                {
                    "source": "default_mode_network",
                    "salience": round(sal, 4),
                    "kind": thought.get("kind", "association"),
                    "content": thought.get("content", ""),
                }
            )

        # Surface homeostatic drive urges only when they become behaviorally pressing.
        if drives.get("energy", 1.0) < 0.35:
            candidates.append(
                {
                    "source": "homeostasis",
                    "salience": round(0.75 - drives["energy"], 4),
                    "signal": "low_energy",
                    "note": "Cognitive energy is low; favor concise, focused answers.",
                }
            )
        if drives.get("cognitive_load", 0.0) > 0.65:
            candidates.append(
                {
                    "source": "homeostasis",
                    "salience": round(float(drives["cognitive_load"]), 4),
                    "signal": "high_cognitive_load",
                    "note": "Cognitive load is elevated; verify steps carefully.",
                }
            )
        if drives.get("curiosity", 0.0) > 0.72:
            candidates.append(
                {
                    "source": "homeostasis",
                    "salience": round(float(drives["curiosity"]) * 0.75, 4),
                    "signal": "high_curiosity",
                    "note": "High curiosity; explore underlying concepts when helpful.",
                }
            )

        candidates.sort(key=lambda item: item["salience"], reverse=True)
        admitted = [c for c in candidates if c["salience"] >= salience_threshold][:max_items]
        suppressed = len(candidates) - len(admitted)

        return {
            "salience_threshold": round(salience_threshold, 4),
            "admitted": admitted,
            "suppressed_count": suppressed,
        }

